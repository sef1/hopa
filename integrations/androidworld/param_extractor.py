"""Generic text-only generative parameter-extractor for Android form/text tasks.

Replaces per-app regex gaps in `goal_rules.py` without vision prefill: runs a
single text-only LLM call (`images_b64=[]`) to extract structured `{slot: value}`
strings from the goal (and optionally visible `EditText` labels), caches them per
episode, and feeds them into `goal_rules.value_for_field`, `form_guard`, and the
`aw_policy_p3` COMMIT guard.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_SYSTEM_EXTRACT = (
    "Extract ALL literal text inputs from the user goal for an Android app form. "
    "Return ONLY a compact flat JSON object mapping short snake_case slot names "
    "(e.g. filename, body, recipient, message, first_name, last_name, phone, email, "
    "title, description) to the exact substring values to type. "
    "Never include empty strings or values not present in the goal."
)

_SYSTEM_MAP_FIELDS = (
    "Match visible Android input field labels to the exact literal values to type "
    "from the user goal. Reply with ONLY a compact flat JSON object mapping the "
    "matching field label strings verbatim to their exact values. Omit fields with "
    "no matching value."
)

# Generic semantic synonyms connecting LLM slot names and Android field labels
# (`text`, `hint_text`, `content_description`, `resource_id` segments).
_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("first", "given", "fname"),
    ("last", "family", "surname", "lname"),
    ("name", "filename", "file", "folder", "title", "subject", "label", "heading"),
    ("body", "content", "text", "message", "msg", "editor", "highlighting", "description", "desc", "details", "comment"),
    ("phone", "number", "mobile", "tel", "recipient", "contact"),
    ("email", "mail"),
    ("location", "address", "place"),
    ("search", "query", "find"),
    ("amount", "price", "cost"),
)


def _norm_tokens(text: str) -> List[str]:
    return [t for t in _NON_ALNUM_RE.split((text or "").lower()) if t]


def _clean_rid_tokens(label: str) -> List[str]:
    """Extract normalized tokens from a field label, trimming `pkg:id/` noise."""
    parts = []
    for raw in (label or "").split():
        if ":id/" in raw:
            parts.append(raw.split(":id/", 1)[1])
        else:
            parts.append(raw)
    return _norm_tokens(" ".join(parts))


def _expand_tokens(tokens: Iterable[str]) -> set:
    expanded = set(tokens)
    for tok in list(expanded):
        for group in _SYNONYM_GROUPS:
            if tok in group:
                expanded.update(group)
    return expanded


def _slot_score(label_low: str, ltoks_raw: List[str], ltoks: set, k: str) -> int:
    """0..N match score between a field label and a slot key (0 = no match).

    Shared by `match_label_to_slots` (unused slots) and `_matches_used_slot` (used
    slots) so the two never drift. Encodes exact-key dominance, exact-token weighting,
    and the first-vs-last-name disambiguation."""
    if k.strip().lower() == label_low and label_low:
        return 1_000
    ktoks_raw = _clean_rid_tokens(k)
    ktoks = _expand_tokens(ktoks_raw)
    exact_overlap = len(set(ltoks_raw) & set(ktoks_raw))
    syn_overlap = len(ltoks & ktoks)
    score = exact_overlap * 4 + syn_overlap
    if ("first" in ktoks or "given" in ktoks) and ("last" in ltoks or "family" in ltoks or "surname" in ltoks):
        score = 0
    if ("last" in ktoks or "family" in ktoks or "surname" in ktoks) and ("first" in ltoks or "given" in ltoks):
        score = 0
    return score


def _matches_used_slot(label: str, slots: Dict[str, str], used: Iterable[str]) -> bool:
    """True when the field label matches a slot whose value is already typed.

    This is the precise "the field is satisfied" signal: a filled filename field
    (`my_note … new_file_dialog__name`) matches the used `filename` slot, so it must
    not be handed the still-pending body. Unlike a bare "does it contain a synonym
    word" check, a generic field (or one with an incidental word like `to` in a hint)
    only blocks the fallback when it actually resolves to an already-consumed slot."""
    label_low = (label or "").strip().lower()
    ltoks_raw = _clean_rid_tokens(label)
    ltoks = _expand_tokens(ltoks_raw)
    for k, v in slots.items():
        if is_value_used(v, used) and _slot_score(label_low, ltoks_raw, ltoks, k) > 0:
            return True
    return False


def _find_json_object_span(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    quote_ch = ""
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote_ch:
                in_str = False
            continue
        if ch in ('"', "'"):
            in_str = True
            quote_ch = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return text[start:]


def _single_to_double_quotes(src: str) -> str:
    """Repair single-quoted JSON keys/strings without corrupting apostrophes inside double quotes."""
    out: List[str] = []
    in_double = False
    in_single = False
    esc = False
    for ch in src:
        if esc:
            out.append(ch)
            esc = False
            continue
        if ch == "\\":
            out.append(ch)
            esc = True
            continue
        if in_double:
            if ch == '"':
                in_double = False
            out.append(ch)
        elif in_single:
            if ch == "'":
                in_single = False
                out.append('"')
            elif ch == '"':
                out.append('\\"')
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_double = True
                out.append(ch)
            elif ch == "'":
                in_single = True
                out.append('"')
            else:
                out.append(ch)
    return "".join(out)


_PY_LITERAL_RE = re.compile(r":\s*\b(None|True|False)\b")
_PY_LIT_MAP = {"None": "null", "True": "true", "False": "false"}


def _salvage_truncated_json(span: str) -> str:
    """Close a JSON object that truncated at max_tokens after one or more complete pairs."""
    if span.rstrip().endswith("}"):
        return span
    # Try truncating back to the end of the last complete string/number entry.
    for m in reversed(list(re.finditer(r'("[^"\\]*(?:\\.[^"\\]*)*"|\d+(?:\.\d+)?)\s*(?:,|$)', span))):
        prefix = span[: m.end(1)].rstrip()
        if prefix and not prefix.endswith(":"):
            return prefix.rstrip(",") + "}"
    return span


def parse_json_object(raw_text: str) -> Dict[str, str]:
    """Parse a flat JSON `{slot: string_value}` object from raw LLM output."""
    cleaned = _THINK_RE.sub("", raw_text or "").strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    span = _find_json_object_span(cleaned)
    if not span:
        return {}
    repaired = _TRAILING_COMMA_RE.sub(r"\1", _single_to_double_quotes(span))
    repaired_py = _PY_LITERAL_RE.sub(lambda m: f": {_PY_LIT_MAP[m.group(1)]}", repaired)
    salvaged = _salvage_truncated_json(repaired_py)
    candidates = [
        span,
        _TRAILING_COMMA_RE.sub(r"\1", span),
        repaired,
        repaired_py,
        salvaged,
    ]
    parsed: Any = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                break
        except Exception:
            parsed = None
    if not isinstance(parsed, dict):
        return {}
    out: Dict[str, str] = {}
    for k, v in parsed.items():
        if not isinstance(k, str):
            continue
        key = k.strip()
        if not key or v is None:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            val = str(v)
        elif isinstance(v, str):
            val = v.strip()
        else:
            continue
        if not val or val.lower() in ("none", "null", "n/a", "<none>"):
            continue
        out[key] = val
    return out


def is_value_used(value: str, used: Iterable[str]) -> bool:
    """True when `value` (or all of its word tokens) is already present in `used`."""
    val_norm = " ".join(_norm_tokens(value))
    used_list = list(used or ())
    for u in used_list:
        if u == value:
            return True
        if val_norm and " ".join(_norm_tokens(str(u))) == val_norm:
            return True
    val_toks = _norm_tokens(value)
    if len(val_toks) >= 2:
        used_toks = set()
        for u in used_list:
            used_toks.update(_norm_tokens(str(u)))
        if all(t in used_toks for t in val_toks):
            return True
    return False


def match_label_to_slots(
    label: str,
    slots: Optional[Dict[str, str]],
    used: Iterable[str],
    n_editable: Optional[int] = None,
) -> Optional[str]:
    """Match an Android `EditText` label against cached `{slot: value}` entries."""
    if not slots:
        return None
    unused: List[Tuple[str, str]] = [
        (k, v) for k, v in slots.items() if not is_value_used(v, used)
    ]
    if not unused:
        return None

    # Exact label-key match (score 1000) or token/synonym overlap, over unused slots.
    label_low = (label or "").strip().lower()
    ltoks_raw = _clean_rid_tokens(label)
    ltoks = _expand_tokens(ltoks_raw)
    best_score = 0
    best_val: Optional[str] = None
    for k, v in unused:
        score = _slot_score(label_low, ltoks_raw, ltoks, k)
        if score > best_score:
            best_score = score
            best_val = v
    if best_val is not None and best_score > 0:
        return best_val

    # 3. Unambiguous single remaining value: only when the field does not already
    #    match a consumed slot. A filled filename field (`my_note` -> used `filename`)
    #    must not be handed the still-pending body value for a later screen, so skip
    #    the fallback when the label resolves to an already-typed slot.
    if len(unused) == 1 and (n_editable is None or n_editable <= 1) and not _matches_used_slot(label, slots, used):
        return unused[0][1]
    return None


class ParamExtractor:
    """Lazy, episode-cached text-only LLM parameter extractor."""

    def __init__(
        self,
        llm_client: Any,
        telemetry_logger: Optional[Any] = None,
        model_name: str = "MAI-UI-2B",
        quantization: str = "Q4_K_M",
        max_tokens: int = 128,
    ) -> None:
        self.llm_client = llm_client
        self.telemetry_logger = telemetry_logger
        self.model_name = model_name
        self.quantization = quantization
        self.max_tokens = int(max_tokens)
        self._goal: Optional[str] = None
        self._goal_slots: Optional[Dict[str, str]] = None
        self._field_cache: Dict[Tuple[str, ...], Dict[str, str]] = {}

    def reset(self) -> None:
        self._goal = None
        self._goal_slots = None
        self._field_cache.clear()

    def _run_text_completion(
        self,
        messages: List[Dict[str, str]],
        request_id: str,
        step_index: int,
    ) -> str:
        def _call() -> Any:
            return self.llm_client.complete(
                messages,
                images_b64=[],
                max_tokens=self.max_tokens,
                temperature=0.0,
            )

        if self.telemetry_logger is not None:
            comp = self.telemetry_logger.measure_call(
                request_id=request_id,
                step_index=step_index,
                model_name=self.model_name,
                model_role="param_extractor",
                quantization=self.quantization,
                fn=_call,
                extract_response=lambda r: getattr(r, "text", str(r)),
                extract_metrics=lambda r: {
                    "image_preprocess_ms": None,
                    "prefill_ms": getattr(r, "prefill_ms", None),
                    "decode_ms": getattr(r, "decode_ms", None),
                    "prompt_tokens": getattr(r, "prompt_tokens", None),
                    "generated_tokens": getattr(r, "generated_tokens", None),
                    "tokens_per_sec": getattr(r, "tokens_per_sec", None),
                },
                fallback_triggered=False,
                fallback_reason="param_extraction",
            )
        else:
            comp = _call()
        return getattr(comp, "text", str(comp))

    def ensure_goal_values(
        self,
        goal: str,
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
    ) -> Dict[str, str]:
        """Extract all literal text inputs from `goal` once per episode."""
        if self._goal == goal and self._goal_slots is not None:
            return dict(self._goal_slots)
        self._goal = goal
        self._field_cache.clear()
        messages = [
            {"role": "system", "content": _SYSTEM_EXTRACT},
            {"role": "user", "content": f"Goal: {goal}\nJSON:"},
        ]
        try:
            raw = self._run_text_completion(messages, request_id, step_index)
            parsed = parse_json_object(raw)
            # Only keep values whose normalized text actually appears in the goal
            # (prevents hallucinated strings).
            goal_norm = " ".join(_norm_tokens(goal))
            verified: Dict[str, str] = {}
            for k, v in parsed.items():
                v_norm = " ".join(_norm_tokens(v))
                if v in goal or (v_norm and v_norm in goal_norm):
                    verified[k] = v
            self._goal_slots = verified
        except Exception:
            self._goal_slots = {}
        return dict(self._goal_slots)

    def map_fields(
        self,
        goal: str,
        visible_labels: List[str],
        used: Iterable[str],
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
    ) -> Dict[str, str]:
        """Resolve visible editable field labels against `goal` (cached per label tuple)."""
        slots = self.ensure_goal_values(goal, request_id=request_id, step_index=step_index)
        clean_labels = [lab for lab in visible_labels if lab]
        if not clean_labels:
            return slots
        key = tuple(clean_labels)
        if key in self._field_cache:
            merged = dict(slots)
            merged.update(self._field_cache[key])
            return merged
        # Only pay an extra LLM field-mapping call when token matching leaves any
        # label unmatched AND there are unused extracted values (or slots was empty).
        # A field whose label already resolves to a consumed slot must not be re-mapped
        # to a pending value that belongs to a later screen (e.g. Markor's filename field
        # vs. the editor body), so only genuinely unlabelled fields (edit_box_1) are
        # resolved by this extra call.
        unresolved = [
            lab
            for lab in clean_labels
            if match_label_to_slots(lab, slots, used, n_editable=len(clean_labels)) is None
            and not _matches_used_slot(lab, slots, used)
        ]
        if not unresolved or (slots and not [v for v in slots.values() if not is_value_used(v, used)]):
            return slots
        payload = {
            "goal": goal,
            "fields": clean_labels,
            "already_typed": sorted(str(u) for u in used),
        }
        if slots:
            payload["candidates"] = [v for v in slots.values() if not is_value_used(v, used)]
        messages = [
            {"role": "system", "content": _SYSTEM_MAP_FIELDS},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            raw = self._run_text_completion(messages, request_id, step_index)
            mapped = parse_json_object(raw)
            goal_norm = " ".join(_norm_tokens(goal))
            verified = {
                k: v
                for k, v in mapped.items()
                if v in goal or (" ".join(_norm_tokens(v)) in goal_norm)
            }
            self._field_cache[key] = verified
        except Exception:
            self._field_cache[key] = {}
        merged = dict(slots)
        merged.update(self._field_cache[key])
        return merged

    def pending_values(
        self,
        goal: str,
        used: Iterable[str],
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
    ) -> List[str]:
        """Return extracted goal values that have not yet been typed."""
        slots = self.ensure_goal_values(goal, request_id=request_id, step_index=step_index)
        return [v for v in slots.values() if not is_value_used(v, used)]
