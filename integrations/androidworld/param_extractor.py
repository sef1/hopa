"""Generic text-only generative parameter-extractor for Android form/text tasks.

Replaces per-app regex gaps in `goal_rules.py` without vision prefill: runs a
single text-only LLM call (`images_b64=[]`) to extract structured `{slot: value}`
strings from the goal (and optionally visible `EditText` labels), caches them per
episode, and feeds them into `goal_rules.value_for_field`, `form_guard`, and the
`aw_policy_p3` COMMIT guard.
"""
from __future__ import annotations

import datetime
import json
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple

_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_PLACEHOLDER_VAL_RE = re.compile(r"^<[a-z0-9_ -]+>$", re.I)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_LIST_JOIN_KEYS = frozenset((
    "ingredients",
    "ingredient",
    "directions",
    "steps",
    "instructions",
    "items",
    "tags",
))

_SYSTEM_EXTRACT = (
    "Extract ALL inputs from the user goal (and any provided context) for an Android app form. "
    "Return ONLY a compact flat JSON object mapping short snake_case slot names "
    "(e.g. filename, body, recipient, message, first_name, last_name, phone, phone_label, "
    "email, title, description, category, servings, prep_time, ingredients, directions, "
    "date, start_time, end_time, duration, repeat, amount, currency, source, url, notes) "
    "to the value to enter (literal substring, or normalized YYYY-MM-DD date / HH:MM time / "
    "minutes duration / label). Treat bare 'Nh'/'N:MM' times without am/pm as literal 24-hour "
    "notation (e.g. '5h' -> '05:00', '17h' -> '17:00'). When context gives current_date, resolve "
    "'this <weekday>' to the nearest upcoming occurrence within 0..6 days (and 'next <weekday>' "
    "to 7..13 days). Never include empty strings or ungrounded values."
)

_SYSTEM_MAP_FIELDS = (
    "Match visible Android input field labels to the exact values to enter from the user goal "
    "(and any provided context). Reply with ONLY a compact flat JSON object mapping the "
    "matching field label strings verbatim to their values. Omit fields with no matching value."
)

# Generic semantic synonyms connecting LLM slot names and Android field labels
# (`text`, `hint_text`, `content_description`, `resource_id` segments).
_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("first", "given", "fname"),
    ("last", "family", "surname", "lname"),
    ("name", "filename", "file", "folder", "title", "subject", "heading"),
    ("body", "content", "text", "message", "msg", "editor", "highlighting", "description", "desc", "details", "comment"),
    ("phone", "number", "mobile", "tel", "recipient", "contact"),
    ("email", "mail"),
    ("location", "address", "place"),
    ("search", "query", "find"),
    ("amount", "price", "cost", "total"),
    ("currency", "curr"),
    ("category", "categories", "group", "tag"),
    ("servings", "serving", "portions", "portion", "yield"),
    ("ingredients", "ingredient"),
    ("directions", "direction", "instructions", "instruction", "steps", "method"),
    ("preparation", "prep"),
    ("date", "day"),
    ("start", "starts", "begin", "begins"),
    ("end", "ends", "until"),
    ("time", "hour", "hours"),
    ("duration", "length", "mins", "minutes"),
    ("repeat", "repeats", "recurrence", "recurring", "frequency"),
    ("label", "type"),
    ("source", "origin", "author"),
    ("url", "link", "website", "web"),
    ("notes", "memo", "remarks", "remark"),
)


def _fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _norm_tokens(text: str) -> List[str]:
    return [t for t in _NON_ALNUM_RE.split(_fold_accents(text).lower()) if t]


def _clean_rid_tokens(label: str) -> List[str]:
    """Extract normalized tokens from a field label, trimming `pkg:id/` noise."""
    parts = []
    for raw in (label or "").split():
        if ":id/" in raw:
            raw = raw.split(":id/", 1)[1]
        parts.append(_CAMEL_RE.sub(r"\1 \2", raw))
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
    and symmetric disambiguation (first/last, start/end, date/time, label vs value)."""
    if k.strip().lower() == label_low and label_low:
        return 1_000
    ktoks_raw = _clean_rid_tokens(k)
    ktoks = _expand_tokens(ktoks_raw)
    exact_overlap = len(set(ltoks_raw) & set(ktoks_raw))
    syn_overlap = len(ltoks & ktoks)
    score = exact_overlap * 4 + syn_overlap
    if ("first" in ktoks or "given" in ktoks) and ("last" in ltoks or "family" in ltoks or "surname" in ltoks):
        return 0
    if ("last" in ktoks or "family" in ktoks or "surname" in ktoks) and ("first" in ltoks or "given" in ltoks):
        return 0
    if ("start" in ktoks and "end" not in ktoks) and ("end" in ltoks and "start" not in ltoks):
        return 0
    if ("end" in ktoks and "start" not in ktoks) and ("start" in ltoks and "end" not in ltoks):
        return 0
    if ("date" in ltoks and "time" not in ltoks) and ("time" in ktoks and "date" not in ktoks):
        return 0
    if ("time" in ltoks and "date" not in ltoks) and ("date" in ktoks and "time" not in ktoks):
        return 0
    l_is_type = bool({"label", "type"} & set(ltoks_raw))
    k_is_type = bool({"label", "type"} & set(ktoks_raw))
    if l_is_type and not k_is_type and ({"phone", "email", "address", "first", "last"} & ktoks):
        return 0
    if k_is_type and not l_is_type and ({"phone", "email", "address", "first", "last"} & set(ltoks_raw)):
        return 0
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
_UNQUOTED_TIME_RE = re.compile(r'(:\s*)(\d{1,2}:\d{2}(?::\d{2})?)(\s*[,}\]\n])')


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


def parse_json_object_with_lists(raw_text: str) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Parse a flat JSON `{slot: value}` object, preserving list items in `raw_lists`."""
    cleaned = _THINK_RE.sub("", raw_text or "").strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    span = _find_json_object_span(cleaned)
    if not span:
        return {}, {}
    repaired = _TRAILING_COMMA_RE.sub(r"\1", _single_to_double_quotes(span))
    repaired = _UNQUOTED_TIME_RE.sub(r'\1"\2"\3', repaired)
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
        return {}, {}
    out: Dict[str, str] = {}
    raw_lists: Dict[str, List[str]] = {}
    for k, v in parsed.items():
        if not isinstance(k, str):
            continue
        key = k.strip()
        if not key or v is None:
            continue
        if isinstance(v, bool):
            val = "true" if v else "false"
        elif isinstance(v, (int, float)):
            val = str(v)
        elif isinstance(v, str):
            val = v.strip()
        elif isinstance(v, list):
            items: List[str] = []
            for item in v:
                if item is None:
                    continue
                if isinstance(item, bool):
                    s = "true" if item else "false"
                elif isinstance(item, (int, float, str)):
                    s = str(item).strip()
                else:
                    continue
                if s and s.lower() not in ("none", "null", "n/a", "<none>") and not _PLACEHOLDER_VAL_RE.fullmatch(s):
                    items.append(s)
            if not items:
                continue
            raw_lists[key] = items
            val = ", ".join(items)
        else:
            continue
        if not val or val.lower() in ("none", "null", "n/a", "<none>") or _PLACEHOLDER_VAL_RE.fullmatch(val):
            continue
        out[key] = val
    return out, raw_lists


def parse_json_object(raw_text: str) -> Dict[str, str]:
    """Parse a flat JSON `{slot: string_value}` object from raw LLM output."""
    out, _ = parse_json_object_with_lists(raw_text)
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
    best_used_score = max(
        (_slot_score(label_low, ltoks_raw, ltoks, k) for k, v in slots.items() if is_value_used(v, used)),
        default=0,
    )
    if best_val is not None and best_score > 0 and best_score >= best_used_score:
        return best_val

    # 3. Unambiguous single remaining value: only when the field does not already
    #    match a consumed slot. A filled filename field (`my_note` -> used `filename`)
    #    must not be handed the still-pending body value for a later screen, so skip
    #    the fallback when the label resolves to an already-typed slot.
    if len(unused) == 1 and (n_editable is None or n_editable <= 1) and not _matches_used_slot(label, slots, used):
        return unused[0][1]
    return None


_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_WEEKDAY_MAP = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_NUM_WORDS = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
    "ten": 10.0, "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0,
    "fourteen": 14.0, "fifteen": 15.0, "sixteen": 16.0, "seventeen": 17.0,
    "eighteen": 18.0, "nineteen": 19.0, "twenty": 20.0, "thirty": 30.0,
    "forty": 40.0, "fifty": 50.0, "sixty": 60.0, "half": 0.5, "quarter": 0.25,
}
_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_MDY_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_MONTH_NAME_PAT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_MD_TEXT_RE = re.compile(rf"\b({_MONTH_NAME_PAT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(\d{{4}}))?\b", re.I)
_DM_TEXT_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAME_PAT})(?:\s*,?\s*(\d{{4}}))?\b", re.I)
_REL_DATE_RE = re.compile(
    r"\b(?:today|tomorrow|yesterday|"
    r"(?:this|next|last)\s+(?:mon|tues?|wed(?:nes)?|thurs?|fri|sat(?:ur)?|sun)(?:day)?|"
    r"in\s+(?:\d+|one|two|three|four|five|six|a|an)\s+(?:day|week|month)s?)\b",
    re.I,
)
_TIME_VAL_RE = re.compile(
    r"^(?:(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2}))?(?:\s*(?P<ap>am|pm|a\.m\.|p\.m\.))?|"
    r"(?P<h24>\d{1,2})\s*(?P<ap2>am|pm|a\.m\.|p\.m\.)|"
    r"(?P<hh>\d{1,2})\s*h(?:\s*(?P<hm>\d{2}))?)$",
    re.I,
)
_CORPUS_COLON_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?:\s*(am|pm|a\.m\.|p\.m\.))?\b", re.I)
_CORPUS_H_TIME_RE = re.compile(r"\b(\d{1,2})\s*h(?:\s*(\d{2}))?\b", re.I)
_CORPUS_AP_TIME_RE = re.compile(r"\b(\d{1,2})\s*(am|pm|a\.m\.|p\.m\.)\b", re.I)
_DURATION_VAL_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d+)?)(?:\s*(?P<unit>mins?|minutes?|hrs?|hours?|secs?|seconds?|days?|weeks?|months?|years?))?$",
    re.I,
)
_CORPUS_DURATION_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|a|an|half(?:\s+an)?|quarter(?:\s+of\s+an)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?)\b",
    re.I,
)
_CURRENCY_TRIGGERS = {
    "usd": ("$", "usd", "dollar", "dollars"),
    "eur": ("€", "eur", "euro", "euros"),
    "gbp": ("£", "gbp", "pound", "pounds"),
    "jpy": ("¥", "jpy", "yen"),
    "inr": ("₹", "inr", "rupee", "rupees"),
    "cad": ("cad", "c$"),
    "aud": ("aud", "a$"),
    "chf": ("chf", "franc", "francs"),
    "cny": ("cny", "rmb", "yuan"),
}
_DROPDOWN_TRIGGERS = {
    "work": ("work", "office", "business", "company", "corporate"),
    "home": ("home", "house", "personal", "residential"),
    "mobile": ("mobile", "cell", "cellular", "smartphone"),
    "main": ("main", "primary"),
    "fax": ("fax", "facsimile"),
    "daily": ("daily", "every day", "each day"),
    "weekly": ("weekly", "every week", "each week"),
    "biweekly": ("biweekly", "bi-weekly", "every two weeks", "every 2 weeks", "fortnightly"),
    "monthly": ("monthly", "every month", "each month"),
    "yearly": ("yearly", "annually", "annual", "every year", "each year"),
    "annually": ("yearly", "annually", "annual", "every year", "each year"),
    "weekdays": ("weekdays", "every weekday", "monday to friday", "monday through friday"),
    "weekends": ("weekends", "every weekend", "saturday and sunday"),
    "never": ("no repeat", "does not repeat", "don't repeat", "never repeat", "one-time", "once"),
    "none": ("no repeat", "does not repeat", "don't repeat", "never repeat", "one-time", "once"),
}
_NEG_CUE_RE = re.compile(r"\b(?:not|don['’]t|doesn['’]t|never|no|without|disable|disabled|off|false|uncheck)\b", re.I)


def _safe_date(year: int, month: int, day: int) -> Optional[datetime.date]:
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def _parse_date_value(value: str) -> Optional[datetime.date]:
    s = (value or "").strip()
    m = _ISO_DATE_RE.fullmatch(s)
    if m:
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _MDY_DATE_RE.fullmatch(s)
    if m:
        y = int(m.group(3))
        if y < 100:
            y += 2000
        return _safe_date(y, int(m.group(1)), int(m.group(2))) or _safe_date(y, int(m.group(2)), int(m.group(1)))
    m = _MD_TEXT_RE.fullmatch(s)
    if m and m.group(3):
        return _safe_date(int(m.group(3)), _MONTH_MAP[m.group(1).lower()], int(m.group(2)))
    m = _DM_TEXT_RE.fullmatch(s)
    if m and m.group(3):
        return _safe_date(int(m.group(3)), _MONTH_MAP[m.group(2).lower()], int(m.group(1)))
    return None


def _extract_corpus_dates(corpus: str) -> List[Tuple[Optional[int], int, int]]:
    out: List[Tuple[Optional[int], int, int]] = []
    for m in _ISO_DATE_RE.finditer(corpus):
        out.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in _MDY_DATE_RE.finditer(corpus):
        y = int(m.group(3))
        if y < 100:
            y += 2000
        out.append((y, int(m.group(1)), int(m.group(2))))
        out.append((y, int(m.group(2)), int(m.group(1))))
    for m in _MD_TEXT_RE.finditer(corpus):
        y = int(m.group(3)) if m.group(3) else None
        out.append((y, _MONTH_MAP[m.group(1).lower()], int(m.group(2))))
    for m in _DM_TEXT_RE.finditer(corpus):
        y = int(m.group(3)) if m.group(3) else None
        out.append((y, _MONTH_MAP[m.group(2).lower()], int(m.group(1))))
    return out


def resolve_relative_date_iso(goal: str, ref_date: Optional[datetime.date]) -> Optional[str]:
    """Deterministically resolve relative date expressions in `goal` against `ref_date`."""
    if not goal or ref_date is None:
        return None
    g_low = goal.lower()
    if re.search(r"\btomorrow\b", g_low):
        return (ref_date + datetime.timedelta(days=1)).isoformat()
    if re.search(r"\byesterday\b", g_low):
        return (ref_date - datetime.timedelta(days=1)).isoformat()
    m_in = re.search(
        r"\bin\s+(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s+(day|week)s?\b",
        g_low,
    )
    if m_in:
        raw_n = m_in.group(1)
        if raw_n in ("a", "an"):
            n_val = 1
        elif raw_n in _NUM_WORDS:
            n_val = int(_NUM_WORDS[raw_n])
        else:
            n_val = int(raw_n)
        unit = m_in.group(2)
        days = n_val * 7 if unit == "week" else n_val
        return (ref_date + datetime.timedelta(days=days)).isoformat()
    for wname, widx in _WEEKDAY_MAP.items():
        if re.search(rf"\bthis\s+{wname}\b", g_low):
            delta = (widx - ref_date.weekday()) % 7
            return (ref_date + datetime.timedelta(days=delta)).isoformat()
        if re.search(rf"\bnext\s+{wname}\b", g_low):
            delta = (widx - ref_date.weekday()) % 7
            return (ref_date + datetime.timedelta(days=delta + 7)).isoformat()
    if re.search(r"\btoday\b", g_low):
        return ref_date.isoformat()
    return None


def _is_grounded_date(value: str, goal: str, hints: Dict[str, str]) -> bool:
    d = _parse_date_value(value)
    if d is None:
        return False
    explicit = _extract_corpus_dates(goal)
    if explicit:
        return any(
            (cy is None or cy == d.year) and cm == d.month and cd == d.day
            for cy, cm, cd in explicit
        )
    if not _REL_DATE_RE.search(goal):
        return False
    ref_raw = next(
        (hints[k] for k in ("current_date", "today", "reference_date") if hints.get(k)),
        None,
    )
    ref_date = _parse_date_value(ref_raw) if ref_raw else None
    if ref_date is None:
        return True
    delta = (d - ref_date).days
    g_low = goal.lower()
    if re.search(r"\btoday\b", g_low):
        return delta == 0
    if re.search(r"\btomorrow\b", g_low):
        return delta == 1
    if re.search(r"\byesterday\b", g_low):
        return delta == -1
    resolved = resolve_relative_date_iso(goal, ref_date)
    if resolved is not None and not re.search(r"\b(?:this|next)\s+(?:mon|tues?|wed(?:nes)?|thurs?|fri|sat(?:ur)?|sun)(?:day)?\b", g_low):
        return d.isoformat() == resolved
    for wname, widx in _WEEKDAY_MAP.items():
        if re.search(rf"\b(?:this|next)\s+{wname}\b", g_low):
            return 0 <= delta <= 14 and d.weekday() == widx
    return -31 <= delta <= 366


def _to_24h(hour: int, minute: int, ampm: Optional[str]) -> Optional[Tuple[int, int, bool]]:
    if minute < 0 or minute > 59:
        return None
    if ampm:
        if hour < 1 or hour > 12:
            return None
        ap = ampm.lower().replace(".", "")
        if ap == "am":
            h = 0 if hour == 12 else hour
        else:
            h = 12 if hour == 12 else hour + 12
        return (h, minute, True)
    if hour < 0 or hour > 23:
        return None
    return (hour, minute, False)


def _extract_corpus_durations_mins(corpus: str) -> List[float]:
    mins: List[float] = []
    for m in _CORPUS_DURATION_RE.finditer(corpus):
        raw_n = m.group(1).lower()
        if raw_n in ("a", "an"):
            val = 1.0
        elif raw_n.startswith("half"):
            val = 0.5
        elif raw_n.startswith("quarter"):
            val = 0.25
        elif raw_n in _NUM_WORDS:
            val = _NUM_WORDS[raw_n]
        else:
            try:
                val = float(raw_n)
            except ValueError:
                continue
        unit = m.group(2).lower()
        if unit.startswith(("hour", "hr")):
            mins.append(val * 60.0)
        elif unit.startswith(("min",)):
            mins.append(val)
        elif unit.startswith(("sec",)):
            mins.append(val / 60.0)
        elif unit.startswith("day"):
            mins.append(val * 1440.0)
        elif unit.startswith("week"):
            mins.append(val * 10080.0)
    return mins


def _corpus_numbers(corpus: str) -> List[float]:
    nums: List[float] = []
    for tok in re.findall(r"\d+(?:\.\d+)?", corpus):
        try:
            nums.append(float(tok))
        except ValueError:
            pass
    for tok in _norm_tokens(corpus):
        if tok in _NUM_WORDS:
            nums.append(_NUM_WORDS[tok])
    return nums


def _is_grounded_time(value: str, corpus: str) -> bool:
    m = _TIME_VAL_RE.fullmatch((value or "").strip())
    if not m:
        return False
    if m.group("h") is not None:
        parsed = _to_24h(int(m.group("h")), int(m.group("m")), m.group("ap"))
    elif m.group("h24") is not None:
        parsed = _to_24h(int(m.group("h24")), 0, m.group("ap2"))
    else:
        parsed = _to_24h(int(m.group("hh")), int(m.group("hm") or 0), None)
    if parsed is None:
        return False
    vh, vm, v_has_ap = parsed

    ctimes: List[Tuple[int, int, bool]] = []
    for cm in _CORPUS_COLON_TIME_RE.finditer(corpus):
        t = _to_24h(int(cm.group(1)), int(cm.group(2)), cm.group(3))
        if t:
            ctimes.append(t)
    for cm in _CORPUS_H_TIME_RE.finditer(corpus):
        t = _to_24h(int(cm.group(1)), int(cm.group(2) or 0), None)
        if t:
            ctimes.append(t)
    for cm in _CORPUS_AP_TIME_RE.finditer(corpus):
        t = _to_24h(int(cm.group(1)), 0, cm.group(2))
        if t:
            ctimes.append(t)
    if re.search(r"\bnoon\b", corpus, re.I):
        ctimes.append((12, 0, True))
    if re.search(r"\bmidnight\b", corpus, re.I):
        ctimes.append((0, 0, True))

    for ch, cm, c_has_ap in ctimes:
        if ch == vh and cm == vm:
            return True
        if (not v_has_ap or not c_has_ap) and (ch % 12) == (vh % 12) and cm == vm:
            return True

    dur_mins = _extract_corpus_durations_mins(corpus)
    for ch, cm, _ in ctimes:
        base = ch * 60 + cm
        for dm in dur_mins:
            end_tot = int(round(base + dm)) % (24 * 60)
            if end_tot // 60 == vh and end_tot % 60 == vm:
                return True

    # Timer duration formatted as HH:MM (e.g., "16 hours, 35 minutes" -> "16:35")
    if re.search(r"\b(?:hours?|hrs?)\b", corpus, re.I) and re.search(r"\b(?:minutes?|mins?)\b", corpus, re.I):
        cnums = _corpus_numbers(corpus)
        if float(vh) in cnums and float(vm) in cnums:
            return True
    return False


def _is_grounded_duration(value: str, corpus: str) -> bool:
    m = _DURATION_VAL_RE.fullmatch((value or "").strip())
    if not m:
        return False
    num = float(m.group("num"))
    unit = (m.group("unit") or "").lower()
    if num in _corpus_numbers(corpus):
        return True
    dur_mins = _extract_corpus_durations_mins(corpus)
    if not dur_mins:
        return False
    target_mins = num
    if unit.startswith(("hour", "hr")):
        target_mins = num * 60.0
    elif unit.startswith(("sec",)):
        target_mins = num / 60.0
    elif unit.startswith("day"):
        target_mins = num * 1440.0
    elif unit.startswith("week"):
        target_mins = num * 10080.0
    return any(abs(dm - target_mins) < 1e-6 for dm in dur_mins)


def _is_grounded_currency(value: str, corpus: str) -> bool:
    v_low = (value or "").strip().lower()
    c_low = (corpus or "").lower()
    if v_low in _CURRENCY_TRIGGERS:
        for trig in _CURRENCY_TRIGGERS[v_low]:
            if len(trig) == 1:
                if trig in c_low:
                    return True
            elif re.search(rf"\b{re.escape(trig)}\b", c_low):
                return True
        return False
    # Currency-prefixed number like "$45.00" or "USD 45"
    m = re.fullmatch(r"([$€£¥₹])\s*(\d+(?:\.\d+)?)", (value or "").strip())
    if m:
        sym, amt = m.group(1), float(m.group(2))
        return sym in corpus and amt in _corpus_numbers(corpus)
    return False


def _is_grounded_dropdown_or_bool(slot_key: str, value: str, corpus: str) -> bool:
    v_low = (value or "").strip().lower()
    c_low = _fold_accents(corpus or "").lower()
    c_norm = " ".join(_norm_tokens(corpus))
    if v_low in ("true", "false", "yes", "no"):
        ktoks = [t for t in _clean_rid_tokens(slot_key) if t not in ("is", "has", "flag", "enabled")]
        c_toks = set(_norm_tokens(corpus))
        key_grounded = bool(ktoks and any(t in c_toks for t in ktoks))
        if not key_grounded and "all" in ktoks and "day" in ktoks:
            key_grounded = bool(re.search(r"\ball[\s\-]+day\b", c_low))
        if not key_grounded and any(t in ("repeat", "recurring", "recurrence") for t in ktoks):
            key_grounded = bool(re.search(r"\b(?:every|repeat|repeats|recurring|daily|weekly|monthly|yearly)\b", c_low))
        if not key_grounded:
            return False
        if v_low in ("false", "no"):
            return bool(_NEG_CUE_RE.search(c_low))
        return True
    if v_low in _DROPDOWN_TRIGGERS:
        for trig in _DROPDOWN_TRIGGERS[v_low]:
            if re.search(rf"\b{re.escape(trig)}\b", c_low) or trig in c_norm:
                return True
    return False


def _composed_path_basename(value: str, corpus: str) -> Optional[str]:
    """If `value` is a composed `dir/file` path with both parts grounded in `corpus`, return `file`."""
    if "/" not in (value or ""):
        return None
    parent, base = (value or "").rsplit("/", 1)
    parent, base = parent.strip(), base.strip()
    if not parent or not base or base not in (corpus or ""):
        return None
    if parent in corpus:
        return base
    p_norm = " ".join(_norm_tokens(parent))
    if p_norm and p_norm in " ".join(_norm_tokens(corpus)):
        return base
    return None


def _is_grounded_value(
    slot_key: str,
    value: str,
    goal: str,
    context_hints: Optional[Dict[str, str]] = None,
) -> bool:
    """Verify `value` is verbatim in `goal`/`context_hints` OR cleanly derived from them."""
    if not value:
        return False
    hints = {str(k): str(v) for k, v in (context_hints or {}).items() if v is not None and str(v).strip()}
    sources = [goal] + list(hints.values())
    v_norm = " ".join(_norm_tokens(value))
    for src in sources:
        if value in src:
            return True
        if v_norm and v_norm in " ".join(_norm_tokens(src)):
            return True
    corpus = " ".join(sources)
    if _is_grounded_date(value, goal, hints):
        return True
    if _is_grounded_time(value, corpus):
        return True
    if _is_grounded_duration(value, corpus):
        return True
    if _is_grounded_currency(value, corpus):
        return True
    if _is_grounded_dropdown_or_bool(slot_key, value, corpus):
        return True
    return False


def _normalize_field_label_for_cache(label: str, used: Iterable[str]) -> str:
    """Normalize a field label so typing into an EditText does not bust `map_fields` cache."""
    s = label or ""
    for u in sorted((str(x) for x in (used or ()) if x), key=len, reverse=True):
        if u and u in s:
            s = s.replace(u, " ")
    return " ".join(s.split()).strip().lower()


def _structural_label_key(label: str, used: Iterable[str]) -> str:
    """Stable per-field identity preferring resource-id when present."""
    rids = [tok.lower() for tok in (label or "").split() if ":id/" in tok]
    if rids:
        return " ".join(rids)
    return _normalize_field_label_for_cache(label, used)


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
        self._goal_hints_key: Optional[Tuple[Tuple[str, str], ...]] = None
        self._goal_slots: Optional[Dict[str, str]] = None
        self._multi_item_slots: Dict[str, List[str]] = {}
        self._multi_item_count: int = 0
        self._field_cache: Dict[Tuple[Any, ...], Dict[str, str]] = {}
        self._mapped_by_hints: Dict[Tuple[Tuple[str, str], ...], Dict[str, str]] = {}
        self._seen_mapped_struct_keys: Dict[Tuple[Tuple[str, str], ...], set] = {}
        self._goal_cache: Dict[
            Tuple[str, Tuple[Tuple[str, str], ...]],
            Tuple[Dict[str, str], Dict[str, List[str]], int],
        ] = {}

    def reset(self) -> None:
        self._goal = None
        self._goal_hints_key = None
        self._goal_slots = None
        self._multi_item_slots.clear()
        self._multi_item_count = 0
        self._field_cache.clear()
        self._mapped_by_hints.clear()
        self._seen_mapped_struct_keys.clear()
        self._goal_cache.clear()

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

    @staticmethod
    def _clean_hints(context_hints: Optional[Dict[str, str]]) -> Tuple[Dict[str, str], Tuple[Tuple[str, str], ...]]:
        if not context_hints:
            return {}, ()
        clean = {
            str(k).strip(): str(v).strip()
            for k, v in context_hints.items()
            if k is not None and v is not None and str(k).strip() and str(v).strip()
        }
        return clean, tuple(sorted(clean.items()))

    def ensure_goal_values(
        self,
        goal: str,
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
        context_hints: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Extract all form inputs from `goal` (and optional `context_hints`) once per episode."""
        clean_hints, hints_key = self._clean_hints(context_hints)
        if self._goal == goal and self._goal_hints_key == hints_key and self._goal_slots is not None:
            return dict(self._goal_slots)
        cache_key = (goal, hints_key)
        cached = self._goal_cache.get(cache_key)
        if cached is not None:
            c_slots, c_multi, c_cnt = cached
            self._goal = goal
            self._goal_hints_key = hints_key
            self._goal_slots = dict(c_slots)
            self._multi_item_slots = {k: list(v) for k, v in c_multi.items()}
            self._multi_item_count = c_cnt
            return dict(self._goal_slots)
        self._goal = goal
        self._goal_hints_key = hints_key
        self._multi_item_slots.clear()
        self._multi_item_count = 0
        self._field_cache.clear()
        self._mapped_by_hints.clear()
        self._seen_mapped_struct_keys.clear()
        user_lines = [f"Goal: {goal}"]
        if clean_hints:
            user_lines.append("Context:")
            for hk, hv in sorted(clean_hints.items()):
                user_lines.append(f"- {hk}: {hv}")
        user_lines.append("JSON:")
        messages = [
            {"role": "system", "content": _SYSTEM_EXTRACT},
            {"role": "user", "content": "\n".join(user_lines)},
        ]
        try:
            raw = self._run_text_completion(messages, request_id, step_index)
            parsed, raw_lists = parse_json_object_with_lists(raw)
            slots_out: Dict[str, str] = {}
            multi_slots: Dict[str, List[str]] = {}
            multi_count = 0
            for k, v in parsed.items():
                if k in raw_lists:
                    corpus_hints = " ".join([goal] + list(clean_hints.values()))
                    grounded_items = []
                    for it in raw_lists[k]:
                        if _is_grounded_value(k, it, goal, clean_hints):
                            grounded_items.append(it)
                        else:
                            base = _composed_path_basename(it, corpus_hints)
                            if base is not None:
                                grounded_items.append(base)
                    if grounded_items:
                        k_low = k.strip().lower()
                        distinct = []
                        seen_norm = set()
                        for it in grounded_items:
                            nrm = " ".join(_norm_tokens(it)) or it.lower()
                            if nrm not in seen_norm:
                                seen_norm.add(nrm)
                                distinct.append(it)
                        if k_low in _LIST_JOIN_KEYS:
                            slots_out[k] = ", ".join(grounded_items)
                        else:
                            slots_out[k] = grounded_items[0]
                        if len(distinct) >= 2:
                            multi_slots[k] = grounded_items
                            multi_count = max(multi_count, len(distinct))
                elif _is_grounded_value(k, v, goal, clean_hints):
                    slots_out[k] = v
            # Deterministic relative-date backfill: small text LLMs occasionally omit
            # `date` for relative phrasing ("tomorrow", "this Thursday", "in two weeks").
            if (
                "date" not in slots_out
                and "start_date" not in slots_out
                and not _extract_corpus_dates(goal)
                and _REL_DATE_RE.search(goal)
            ):
                ref_raw = next(
                    (clean_hints[k] for k in ("current_date", "today", "reference_date") if clean_hints.get(k)),
                    None,
                )
                ref_date = _parse_date_value(ref_raw) if ref_raw else None
                rel_iso = resolve_relative_date_iso(goal, ref_date)
                if rel_iso:
                    slots_out["date"] = rel_iso
            self._goal_slots = slots_out
            self._multi_item_slots = multi_slots
            self._multi_item_count = multi_count
            self._goal_cache[cache_key] = (
                dict(slots_out),
                {k: list(v) for k, v in multi_slots.items()},
                multi_count,
            )
        except Exception:
            self._goal_slots = {}
            self._multi_item_slots = {}
            self._multi_item_count = 0
        return dict(self._goal_slots)

    def extract(
        self,
        goal: str,
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
        context_hints: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Alias for `ensure_goal_values`."""
        return self.ensure_goal_values(
            goal,
            request_id=request_id,
            step_index=step_index,
            context_hints=context_hints,
        )

    def map_fields(
        self,
        goal: str,
        visible_labels: List[str],
        used: Iterable[str],
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
        context_hints: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Resolve visible editable field labels against `goal` (cached per normalized label tuple)."""
        clean_hints, hints_key = self._clean_hints(context_hints)
        slots = self.ensure_goal_values(
            goal,
            request_id=request_id,
            step_index=step_index,
            context_hints=clean_hints or None,
        )
        clean_labels = [lab for lab in visible_labels if lab]
        if not clean_labels:
            return slots
        norm_labels = tuple(_normalize_field_label_for_cache(lab, used) for lab in clean_labels)
        key = (hints_key, norm_labels)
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
        struct_keys = {_structural_label_key(lab, used) for lab in unresolved}
        seen_struct = self._seen_mapped_struct_keys.get(hints_key)
        if step_index > 1 and seen_struct is not None and struct_keys <= seen_struct:
            merged = dict(slots)
            merged.update(self._mapped_by_hints.get(hints_key, {}))
            return merged
        payload: Dict[str, Any] = {
            "goal": goal,
            "fields": clean_labels,
            "already_typed": sorted(str(u) for u in used),
        }
        if clean_hints:
            payload["context_hints"] = clean_hints
        if slots:
            payload["candidates"] = [v for v in slots.values() if not is_value_used(v, used)]
        messages = [
            {"role": "system", "content": _SYSTEM_MAP_FIELDS},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            raw = self._run_text_completion(messages, request_id, step_index)
            mapped = parse_json_object(raw)
            verified = {
                k: v
                for k, v in mapped.items()
                if _is_grounded_value(k, v, goal, clean_hints)
            }
            self._field_cache[key] = verified
        except Exception:
            self._field_cache[key] = {}
        self._mapped_by_hints.setdefault(hints_key, {}).update(self._field_cache[key])
        self._seen_mapped_struct_keys.setdefault(hints_key, set()).update(struct_keys)
        merged = dict(slots)
        merged.update(self._field_cache[key])
        return merged

    def pending_multi_count(
        self,
        goal: str,
        used: Iterable[str],
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
        context_hints: Optional[Dict[str, str]] = None,
    ) -> int:
        """Number of items in multi-item array slots not yet covered by `used`."""
        slots = self.ensure_goal_values(
            goal,
            request_id=request_id,
            step_index=step_index,
            context_hints=context_hints,
        )
        if not self._multi_item_slots:
            return 0
        max_pending = 0
        for k, items in self._multi_item_slots.items():
            if k.strip().lower() in _LIST_JOIN_KEYS:
                joined = slots.get(k, "")
                if joined and is_value_used(joined, used):
                    continue
            rem = sum(1 for it in items if not is_value_used(it, used))
            if rem > max_pending:
                max_pending = rem
        return max_pending

    def next_multi_slot_values(
        self,
        used: Iterable[str],
        *,
        goal: Optional[str] = None,
        request_id: str = "aw-run",
        step_index: int = 0,
        context_hints: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Return the next unused item for each non-list-joined multi-item slot."""
        if goal is not None:
            self.ensure_goal_values(
                goal,
                request_id=request_id,
                step_index=step_index,
                context_hints=context_hints,
            )
        out: Dict[str, str] = {}
        for k, items in self._multi_item_slots.items():
            if k.strip().lower() in _LIST_JOIN_KEYS:
                continue
            for it in items:
                if not is_value_used(it, used):
                    out[k] = it
                    break
        return out

    def has_unfilled_multi_items(
        self,
        goal: str,
        used: Iterable[str],
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
        context_hints: Optional[Dict[str, str]] = None,
    ) -> bool:
        """True when an extracted array slot (>=2 distinct items) has unfilled items."""
        return self.pending_multi_count(
            goal,
            used,
            request_id=request_id,
            step_index=step_index,
            context_hints=context_hints,
        ) > 0

    def pending_values(
        self,
        goal: str,
        used: Iterable[str],
        *,
        request_id: str = "aw-run",
        step_index: int = 0,
        context_hints: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Return extracted goal values that have not yet been typed."""
        slots = self.ensure_goal_values(
            goal,
            request_id=request_id,
            step_index=step_index,
            context_hints=context_hints,
        )
        return [v for v in slots.values() if not is_value_used(v, used)]
