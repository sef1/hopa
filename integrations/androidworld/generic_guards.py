"""Generic, app-agnostic runtime guards for AndroidWorld hybrid execution.

Provides cohesive helpers across six structural failure classes:
1. Ordered multi-item queue cursor (`MultiItemQueue`).
2. Action-primitive / intent-level `vlm_first` routing (`goal_requires_vlm_first`).
3. Contextual selection-mode (ActionMode) hints & repeat long-press guard.
4. Material Date/TimePicker mode-toggle hints & scrollable-form hints.
5. Unlabeled toolbar coordinate hinting & dirty-editor terminate->Save redirect.
6. Multi-screen observation accumulation (`QueryObservationBuffer`) for QA tasks.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_TOOLBAR_VERB_RE = re.compile(
    r"(?i)(?:^|[^a-z])(save|done|confirm|delete|trash|select\s*all|move|copy|share|sort|filter|search|add|create|pause|start)(?:$|[^a-z])"
)
_SAVE_CONTROL_RE = re.compile(
    r"(?i)(?:\bsave\b|\bdone\b|\bconfirm\b|action_save|menu_save|save_button|save_note|btn_save)"
)
_NON_SAVE_NOISE_RE = re.compile(
    r"(?i)(?:cancel|discard|undo|redo|preview|eye|back|navigate|close|delete|trash)"
)
_DELETE_CONTROL_RE = re.compile(
    r"(?i)(?:\bdelete\b|\btrash\b|action_delete|menu_delete|delete_btn)"
)
_CAB_SELECTED_RE = re.compile(r"(?i)(?:\b\d+\s+selected\b|\bselected:\s*\d+\b|action_mode_close_button|action_bar_context)")
_PICKER_RE = re.compile(
    r"(?i)(?:date_?picker|time_?picker|radial_picker|material_timepicker|material_calendar|numberpicker)"
)
_PICKER_TOGGLE_RE = re.compile(
    r"(?i)(?:material_timepicker_mode_button|toggle_mode|switch to text input|text input mode|keyboard)"
)
_CROSS_APP_RE = re.compile(
    r"(?i)(?:\bfrom\s+(?:gallery|markor|clipboard|images?)\b|\bthat\s+.+?\s+just\s+sent\b|\btransfer\b)"
)
_VLM_INTENT_KEYWORDS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("delete_all", re.compile(r"(?i)\bdelete\s+all\b")),
    ("delete_newest", re.compile(r"(?i)\bdelete\s+(?:the\s+)?newest\b")),
    ("folder", re.compile(r"(?i)\b(?:create|make)\s+(?:a\s+)?(?:new\s+)?folder\b")),
    ("header", re.compile(r"(?i)\b(?:add\s+(?:a\s+)?header|prepend)\b")),
    ("move", re.compile(r"(?i)\bmove\s+(?:the\s+)?(?:file|note)\b")),
    ("merge", re.compile(r"(?i)\bmerge\s+(?:all\s+|the\s+)?notes?\b")),
    ("edit", re.compile(r"(?i)\b(?:edit|change\s+(?:the\s+)?content)\b")),
    ("transcribe", re.compile(r"(?i)\btranscribe\b")),
    ("resend", re.compile(r"(?i)\bresend\b")),
    ("forward", re.compile(r"(?i)\bjust\s+sent\b")),
    ("from_gallery", re.compile(r"(?i)\bfrom\s+(?:the\s+)?gallery\b")),
    ("from_markor", re.compile(r"(?i)\bfrom\s+markor\b")),
    ("add_multiple", re.compile(r"(?i)\bmultiple\b")),
)


def _el_str(el: Any, *attrs: str) -> str:
    for a in attrs:
        val = el.get(a) if isinstance(el, dict) else getattr(el, a, None)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _el_bool(el: Any, key: str, default: bool = False) -> bool:
    if isinstance(el, dict):
        if key in el:
            return bool(el.get(key))
        short = key[3:] if key.startswith("is_") else key
        if short in el:
            return bool(el.get(short))
        return default
    return bool(getattr(el, key, default))


def _el_bbox(el: Any) -> Optional[Tuple[int, int, int, int]]:
    if isinstance(el, dict):
        b = el.get("bounds") or el.get("bbox")
        if isinstance(b, (list, tuple)) and len(b) == 4:
            return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        return None
    b = getattr(el, "bbox_pixels", None)
    if b is not None:
        return (int(b.x_min), int(b.y_min), int(b.x_max), int(b.y_max))
    return None


def _el_coords(el: Any, screen: Tuple[int, int]) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    bb = _el_bbox(el)
    if bb is None or bb[2] <= bb[0] or bb[3] <= bb[1]:
        return None
    sw = max(1, int(screen[0] or 1080))
    sh = max(1, int(screen[1] or 2400))
    px = int(round((bb[0] + bb[2]) / 2.0))
    py = int(round((bb[1] + bb[3]) / 2.0))
    nx = max(0, min(999, int(round(px * 999.0 / sw))))
    ny = max(0, min(999, int(round(py * 999.0 / sh))))
    return (px, py), (nx, ny)


def _format_click_tool_call(nx: int, ny: int, reason: str) -> str:
    payload = json.dumps({"name": "mobile_use", "arguments": {"action": "click", "coordinate": [nx, ny]}})
    return f"<thinking>\n{reason}\n</thinking>\n<tool_call>\n{payload}\n</tool_call>"


def classify_goal_intents(goal: str, base_verb: Optional[str] = None) -> Tuple[str, ...]:
    """Return matched intent tags (specific multi-word intents + base verb)."""
    intents: List[str] = []
    g = goal or ""
    for tag, pat in _VLM_INTENT_KEYWORDS:
        if pat.search(g) and tag not in intents:
            intents.append(tag)
    if base_verb and base_verb not in intents:
        intents.append(base_verb)
    return tuple(intents)


_ISO_YMD_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DATE_RID_RE = re.compile(r"(?i)(?:^|[_:/])(?:event_)?(?:start_)?date$")
_MONTH_NAMES = (
    ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
    ("may", "may"), ("jun", "june"), ("jul", "july"), ("aug", "august"),
    ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"), ("dec", "december"),
)


def date_text_matches_iso(text: str, iso_date: str) -> bool:
    """True when a visible date-row label (e.g. 'October 15 (Sun)' or '2023-10-15') matches `YYYY-MM-DD`."""
    m = _ISO_YMD_RE.fullmatch((iso_date or "").strip())
    if not m or not text:
        return False
    yyyy, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mm <= 12 and 1 <= dd <= 31):
        return False
    s = text.strip().lower()
    if f"{yyyy:04d}-{mm:02d}-{dd:02d}" in s:
        return True
    if re.search(rf"(?<!\d)0?{mm}/0?{dd}(?:/{yyyy:04d})?(?!\d)", s):
        return True
    mon_pat = "|".join(re.escape(tok) for tok in _MONTH_NAMES[mm - 1])
    return bool(
        re.search(rf"\b(?:{mon_pat})\.?\s+0?{dd}(?!\d)", s)
        or re.search(rf"(?<!\d)0?{dd}\s+(?:{mon_pat})\.?\b", s)
    )


def satisfied_date_row_indices(
    candidates: Sequence[Dict[str, Any]],
    els: Sequence[Any],
    extracted_params: Optional[Dict[str, Any]],
) -> List[int]:
    """Return candidate indices whose form start_date/date row already displays the extracted ISO date."""
    if not extracted_params or not candidates or not els:
        return []
    iso = str(extracted_params.get("start_date") or extracted_params.get("date") or "").strip()
    if not _ISO_YMD_RE.fullmatch(iso):
        return []
    hits: List[int] = []
    for k, c in enumerate(candidates):
        if not isinstance(c, dict) or c.get("kind") != "node":
            continue
        ref = str(c.get("ref") or "")
        if not (ref.startswith("i") and ref[1:].isdigit()):
            continue
        idx = int(ref[1:])
        if not (0 <= idx < len(els)):
            continue
        el = els[idx]
        rid = _el_str(el, "resource_id", "rid")
        rid_tail = rid.split(":id/", 1)[-1] if ":id/" in rid else rid
        if not _DATE_RID_RE.search(rid_tail):
            continue
        txt = _el_str(el, "text", "content_description", "description")
        if date_text_matches_iso(txt, iso):
            hits.append(k)
    return hits


_HHMM_24_RE = re.compile(r"^(\d{2}):(\d{2})$")
_START_TIME_RID_RE = re.compile(r"(?i)(?:^|[_:/])(?:event_)?start_time$")
_END_TIME_RID_RE = re.compile(r"(?i)(?:^|[_:/])(?:event_)?end_time$")


def time_text_matches_hhmm(text: str, hhmm_24: str) -> bool:
    """True when a visible time-row label matches target `HH:MM` (24h or 12h form)."""
    m = _HHMM_24_RE.fullmatch((hhmm_24 or "").strip())
    if not m or not text:
        return False
    hh, mm = int(m.group(1)), int(m.group(2))
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return False
    s = text.strip().lower()
    t24 = f"{hh:02d}:{mm:02d}"
    if re.search(rf"(?<!\d){re.escape(t24)}(?!\d)", s):
        return True
    h12 = hh % 12 or 12
    ap = "pm" if hh >= 12 else "am"
    return bool(re.search(rf"(?<!\d){h12}:{mm:02d}\s*{ap}\b", s))


def satisfied_time_row_indices(
    candidates: Sequence[Dict[str, Any]],
    els: Sequence[Any],
    start_24: str = "",
    end_24: str = "",
) -> List[int]:
    """Return candidate indices whose form start_time/end_time row already matches target times."""
    if (not start_24 and not end_24) or not candidates or not els:
        return []
    hits: List[int] = []
    for k, c in enumerate(candidates):
        if not isinstance(c, dict) or c.get("kind") != "node":
            continue
        ref = str(c.get("ref") or "")
        if not (ref.startswith("i") and ref[1:].isdigit()):
            continue
        idx = int(ref[1:])
        if not (0 <= idx < len(els)):
            continue
        el = els[idx]
        rid = _el_str(el, "resource_id", "rid")
        rid_tail = rid.split(":id/", 1)[-1] if ":id/" in rid else rid
        txt = _el_str(el, "text", "content_description", "description")
        if start_24 and _START_TIME_RID_RE.search(rid_tail) and time_text_matches_hhmm(txt, start_24):
            hits.append(k)
        elif end_24 and _END_TIME_RID_RE.search(rid_tail) and time_text_matches_hhmm(txt, end_24):
            hits.append(k)
    return hits


_FORM_SAVE_BUTTON_RE = re.compile(r"^(?:save|submit|done|create)\b", re.I)


def unsatisfied_date_row_indices(
    candidates: Sequence[Dict[str, Any]],
    els: Sequence[Any],
    extracted_params: Optional[Dict[str, Any]],
) -> List[int]:
    """Return candidate indices whose form start_date/date row does NOT match extracted ISO date."""
    if not extracted_params or not candidates or not els:
        return []
    iso = str(extracted_params.get("start_date") or extracted_params.get("date") or "").strip()
    if not _ISO_YMD_RE.fullmatch(iso):
        return []
    hits: List[int] = []
    for k, c in enumerate(candidates):
        if not isinstance(c, dict) or c.get("kind") != "node":
            continue
        ref = str(c.get("ref") or "")
        if not (ref.startswith("i") and ref[1:].isdigit()):
            continue
        idx = int(ref[1:])
        if not (0 <= idx < len(els)):
            continue
        el = els[idx]
        rid = _el_str(el, "resource_id", "rid")
        rid_tail = rid.split(":id/", 1)[-1] if ":id/" in rid else rid
        if not _DATE_RID_RE.search(rid_tail):
            continue
        txt = _el_str(el, "text", "content_description", "description")
        if txt and not date_text_matches_iso(txt, iso):
            hits.append(k)
    return hits


def unsatisfied_time_row_indices(
    candidates: Sequence[Dict[str, Any]],
    els: Sequence[Any],
    start_24: str = "",
    end_24: str = "",
) -> List[int]:
    """Return candidate indices whose form start_time/end_time row does NOT match target times."""
    if (not start_24 and not end_24) or not candidates or not els:
        return []
    hits: List[int] = []
    for k, c in enumerate(candidates):
        if not isinstance(c, dict) or c.get("kind") != "node":
            continue
        ref = str(c.get("ref") or "")
        if not (ref.startswith("i") and ref[1:].isdigit()):
            continue
        idx = int(ref[1:])
        if not (0 <= idx < len(els)):
            continue
        el = els[idx]
        rid = _el_str(el, "resource_id", "rid")
        rid_tail = rid.split(":id/", 1)[-1] if ":id/" in rid else rid
        txt = _el_str(el, "text", "content_description", "description")
        if not txt:
            continue
        if start_24 and _START_TIME_RID_RE.search(rid_tail) and not time_text_matches_hhmm(txt, start_24):
            hits.append(k)
        elif end_24 and _END_TIME_RID_RE.search(rid_tail) and not time_text_matches_hhmm(txt, end_24):
            hits.append(k)
    return hits


def form_save_button_indices(
    candidates: Sequence[Dict[str, Any]],
    els: Sequence[Any],
) -> List[int]:
    """Return candidate indices for non-editable Save/Submit/Done/Create commit buttons."""
    if not candidates or not els:
        return []
    hits: List[int] = []
    for k, c in enumerate(candidates):
        if not isinstance(c, dict) or c.get("kind") != "node":
            continue
        ref = str(c.get("ref") or "")
        if not (ref.startswith("i") and ref[1:].isdigit()):
            continue
        idx = int(ref[1:])
        if not (0 <= idx < len(els)):
            continue
        el = els[idx]
        if _el_bool(el, "is_editable", False):
            continue
        rid = _el_str(el, "resource_id", "rid")
        rid_tail = rid.split(":id/", 1)[-1] if ":id/" in rid else rid
        txt = _el_str(el, "text")
        desc = _el_str(el, "content_description", "description")
        if any(s and _FORM_SAVE_BUTTON_RE.match(s.strip()) for s in (txt, desc, rid_tail)):
            hits.append(k)
    return hits


def unsatisfied_datetime_summary(
    els: Sequence[Any],
    extracted_params: Optional[Dict[str, Any]],
    start_24: str = "",
    end_24: str = "",
) -> str:
    """Return a concise VLM focus hint listing any visible date/time rows not yet at target."""
    if not els or (not extracted_params and not start_24 and not end_24):
        return ""
    iso = str((extracted_params or {}).get("start_date") or (extracted_params or {}).get("date") or "").strip()
    has_iso = bool(_ISO_YMD_RE.fullmatch(iso))
    mismatches: List[str] = []
    for el in els:
        if not _el_bool(el, "is_visible", True):
            continue
        rid = _el_str(el, "resource_id", "rid")
        rid_tail = rid.split(":id/", 1)[-1] if ":id/" in rid else rid
        txt = _el_str(el, "text", "content_description", "description").strip()
        if not txt:
            continue
        if has_iso and _DATE_RID_RE.search(rid_tail) and not date_text_matches_iso(txt, iso):
            mismatches.append(f"{rid_tail} shows '{txt}' (target {iso})")
        elif start_24 and _START_TIME_RID_RE.search(rid_tail) and not time_text_matches_hhmm(txt, start_24):
            mismatches.append(f"{rid_tail} shows '{txt}' (target {start_24})")
        elif end_24 and _END_TIME_RID_RE.search(rid_tail) and not time_text_matches_hhmm(txt, end_24):
            mismatches.append(f"{rid_tail} shows '{txt}' (target {end_24})")
    if not mismatches:
        return ""
    return (
        "Unsatisfied form fields: "
        + "; ".join(mismatches)
        + " — update these before saving."
    )


def goal_requires_vlm_first(goal: str, skill: Any, base_verb: Optional[str] = None) -> bool:
    """Return True when skill flags or non-tap goal intent require VLM ownership."""
    if skill is not None and getattr(skill, "vlm_first", False):
        return True
    intents = classify_goal_intents(goal, base_verb=base_verb)
    skill_intents = {str(x).strip().lower() for x in (getattr(skill, "vlm_first_intents", ()) or ())}
    if skill_intents and any(it in skill_intents for it in intents):
        return True
    if any(it in {"delete_all", "delete_newest", "resend", "forward", "from_gallery", "from_markor"} for it in intents):
        return True
    if _CROSS_APP_RE.search(goal or ""):
        return True
    return False


def _toolbar_candidates(els: Any, screen: Tuple[int, int]) -> List[Tuple[str, str, Tuple[int, int], Tuple[int, int]]]:
    """Extract visible non-editable top-bar / menu buttons as `(label, rid_tail, px, norm)`."""
    sh = max(1, int(screen[1] or 2400))
    out: List[Tuple[str, str, Tuple[int, int], Tuple[int, int]]] = []
    for e in (els or ()):
        if not _el_bool(e, "is_visible", True) or _el_bool(e, "is_editable", False):
            continue
        bb = _el_bbox(e)
        if bb is None:
            continue
        cls_low = _el_str(e, "class_name", "cls").lower()
        in_topbar = bb[1] <= int(0.16 * sh) and (bb[3] - bb[1]) <= int(0.14 * sh)
        is_menu_item = "actionmenuitem" in cls_low or "menuitem" in cls_low
        if not (in_topbar or is_menu_item):
            continue
        if not (_el_bool(e, "is_clickable", False) or is_menu_item):
            continue
        txt = _el_str(e, "text", "content_description", "description")
        rid = _el_str(e, "resource_id", "rid")
        rid_tail = rid.rsplit("/", 1)[-1] if rid else ""
        if not txt and not rid_tail:
            continue
        label = txt or rid_tail
        if "navigate up" in label.lower():
            continue
        coords = _el_coords(e, screen)
        if coords is None:
            continue
        out.append((label, rid_tail, coords[0], coords[1]))
    return out


def toolbar_action_hints(els: Any, screen: Tuple[int, int] = (1080, 2400)) -> str:
    """Summarize labeled/icon toolbar actions and normalized `[x, y]` bounds."""
    hits: List[str] = []
    seen = set()
    for label, rid_tail, _, (nx, ny) in _toolbar_candidates(els, screen):
        combo = f"{label} {rid_tail}"
        if not _TOOLBAR_VERB_RE.search(combo):
            continue
        desc = f"{label} (#{rid_tail})" if (rid_tail and rid_tail.lower() != label.lower()) else label
        key = (desc.lower(), nx, ny)
        if key in seen:
            continue
        seen.add(key)
        hits.append(f"{desc}=[{nx}, {ny}]")
        if len(hits) >= 4:
            break
    if not hits:
        return ""
    return "Toolbar controls: " + ", ".join(hits) + "."


def find_primary_save_target(
    els: Any,
    screen: Tuple[int, int] = (1080, 2400),
) -> Optional[Tuple[str, Tuple[int, int], Tuple[int, int]]]:
    """Return `(label, px_xy, norm_xy)` when a clear non-ambiguous Save/Confirm action is visible."""
    matches: List[Tuple[int, str, Tuple[int, int], Tuple[int, int]]] = []
    for e in (els or ()):
        if not _el_bool(e, "is_visible", True) or _el_bool(e, "is_editable", False):
            continue
        if not _el_bool(e, "is_clickable", True):
            continue
        txt = _el_str(e, "text", "content_description", "description")
        rid = _el_str(e, "resource_id", "rid")
        rid_tail = rid.rsplit("/", 1)[-1] if rid else ""
        combo = f"{txt} {rid_tail}".strip()
        if not combo or _NON_SAVE_NOISE_RE.search(combo) or not _SAVE_CONTROL_RE.search(combo):
            continue
        coords = _el_coords(e, screen)
        if coords is None:
            continue
        prio = 2 if ("action_save" in rid_tail.lower() or txt.lower() == "save") else 1
        matches.append((prio, txt or rid_tail, coords[0], coords[1]))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        return None
    _, label, px_xy, norm_xy = matches[0]
    return label, px_xy, norm_xy


def dirty_editor_with_visible_save(
    els: Any,
    prior: Any,
    goal: str,
    prohibited_verbs_fn: Any = None,
    screen: Tuple[int, int] = (1080, 2400),
) -> Optional[Tuple[str, Tuple[int, int], Tuple[int, int]]]:
    """Return visible Save target if editor inputs were typed into and Save is not prohibited."""
    if callable(prohibited_verbs_fn) and prohibited_verbs_fn(goal):
        return None
    has_typed = any(isinstance(a, dict) and a.get("action_type") == "input_text" for a in (prior or ()))
    if not has_typed:
        return None
    has_editable = any(
        _el_bool(e, "is_visible", True) and _el_bool(e, "is_editable", False)
        for e in (els or ())
    )
    if not has_editable:
        return None
    return find_primary_save_target(els, screen=screen)


def is_selection_mode_active(els: Any) -> bool:
    """Return True when Android contextual ActionMode / selection bar is active."""
    for e in (els or ()):
        if not _el_bool(e, "is_visible", True):
            continue
        blob = " ".join(
            part for part in (
                _el_str(e, "text"),
                _el_str(e, "content_description", "description"),
                _el_str(e, "resource_id", "rid"),
            ) if part
        )
        if _CAB_SELECTED_RE.search(blob):
            return True
    return False


def selection_mode_hint(els: Any, screen: Tuple[int, int] = (1080, 2400)) -> str:
    """Return concise instruction when Android contextual selection bar is already active."""
    if not is_selection_mode_active(els):
        return ""
    bar = toolbar_action_hints(els, screen=screen)
    extra = f" ({bar})" if bar else ""
    return (
        f"Selection mode is ALREADY ACTIVE{extra} — tap top toolbar action "
        f"(Trash/Delete/Move/Copy/Select all) instead of repeating long_press."
    )


def find_delete_toolbar_target(
    els: Any,
    screen: Tuple[int, int] = (1080, 2400),
) -> Optional[Tuple[str, Tuple[int, int], Tuple[int, int]]]:
    for label, rid_tail, px_xy, norm_xy in _toolbar_candidates(els, screen):
        if _DELETE_CONTROL_RE.search(f"{label} {rid_tail}"):
            return label, px_xy, norm_xy
    return None


def redirect_vlm_result_if_needed(
    res: Dict[str, Any],
    *,
    els: Any,
    prior: Any,
    goal: str,
    allow_commit: bool,
    prohibited_verbs_fn: Any = None,
    goal_verb_fn: Any = None,
    screen: Tuple[int, int] = (1080, 2400),
) -> Dict[str, Any]:
    """Redirect premature terminate in dirty editors or stuck CAB long_press loops."""
    if not isinstance(res, dict):
        return res
    act = res.get("action") or {}
    act_kind = str(act.get("action") or "")

    if act_kind == "terminate" or res.get("stop"):
        save_hit = dirty_editor_with_visible_save(
            els, prior, goal, prohibited_verbs_fn=prohibited_verbs_fn, screen=screen
        )
        if save_hit is not None and (not allow_commit or act_kind == "terminate"):
            lbl, (px, py), (nx, ny) = save_hit
            updated = dict(res)
            updated["stop"] = False
            updated["action"] = {
                "action": "click",
                "coordinate": [nx, ny],
                "pixel_coordinate": [px, py],
            }
            updated["raw_response"] = _format_click_tool_call(
                nx, ny, f"Editor has typed content and '{lbl}' is visible; tap Save before finishing."
            )
            return updated

    if act_kind == "long_press" and prior and isinstance(prior[-1], dict):
        last_kind = str(prior[-1].get("action_type") or prior[-1].get("action") or "")
        if last_kind == "long_press" and is_selection_mode_active(els):
            verb = goal_verb_fn(goal) if callable(goal_verb_fn) else None
            if verb == "delete":
                del_hit = find_delete_toolbar_target(els, screen=screen)
                if del_hit is not None:
                    lbl, (px, py), (nx, ny) = del_hit
                    updated = dict(res)
                    updated["stop"] = False
                    updated["action"] = {
                        "action": "click",
                        "coordinate": [nx, ny],
                        "pixel_coordinate": [px, py],
                    }
                    updated["raw_response"] = _format_click_tool_call(
                        nx, ny, f"Selection mode is active after long_press; tap '{lbl}' toolbar control."
                    )
                    return updated
    return res


def picker_mode_hint(els: Any, screen: Tuple[int, int] = (1080, 2400)) -> str:
    """Return text-input toggle `[x, y]` hint when a Material date/time picker is visible."""
    has_picker = False
    toggle_xy: Optional[Tuple[int, int]] = None
    for e in (els or ()):
        if not _el_bool(e, "is_visible", True):
            continue
        blob = " ".join(
            part for part in (
                _el_str(e, "class_name", "cls"),
                _el_str(e, "resource_id", "rid"),
                _el_str(e, "content_description", "description"),
                _el_str(e, "text"),
            ) if part
        )
        if _PICKER_RE.search(blob):
            has_picker = True
        if toggle_xy is None and _PICKER_TOGGLE_RE.search(blob):
            coords = _el_coords(e, screen)
            if coords is not None:
                toggle_xy = coords[1]
    if not has_picker:
        return ""
    if toggle_xy is not None:
        return (
            f"Picker dialog open — tap text-input/keyboard toggle at [{toggle_xy[0]}, {toggle_xy[1]}] "
            f"to type exact time/date digits cleanly, then confirm OK."
        )
    return "Picker dialog open — select exact target time/date or switch to text input, then tap OK."


def _is_horizontal_scrollable(el: Any, screen: Tuple[int, int] = (1080, 2400)) -> bool:
    """True when ``el`` is a visible horizontal scroll container or wide shallow scrollable band."""
    if not _el_bool(el, "is_visible", True):
        return False
    cls_low = _el_str(el, "class_name", "cls").lower()
    bb = _el_bbox(el)
    if "horizontalscrollview" in cls_low:
        if bb is None:
            return True
        sw = max(1, int(screen[0] or 1080))
        return bb[2] > bb[0] and bb[3] > bb[1] and (bb[2] - bb[0]) >= 0.3 * sw
    if not _el_bool(el, "is_scrollable", False) or bb is None:
        return False
    sw = max(1, int(screen[0] or 1080))
    sh = max(1, int(screen[1] or 2400))
    w = bb[2] - bb[0]
    h = bb[3] - bb[1]
    return w >= 0.6 * sw and 0 < h <= 0.25 * sh


def horizontal_scrollable_hint(els: Any, screen: Tuple[int, int] = (1080, 2400)) -> str:
    """Return normalized swipe coordinates for a visible horizontal scrollable row, or ''."""
    sw = max(1, int(screen[0] or 1080))
    best: Optional[Tuple[int, Tuple[int, int, int, int], int]] = None
    for e in (els or ()):
        if not _is_horizontal_scrollable(e, screen=screen):
            continue
        bb = _el_bbox(e)
        coords = _el_coords(e, screen)
        if bb is None or coords is None:
            continue
        cls_low = _el_str(e, "class_name", "cls").lower()
        prio = 0 if "horizontalscrollview" in cls_low else 1
        cand = (prio, bb, coords[1][1])
        if best is None or cand[0] < best[0]:
            best = cand
            if prio == 0:
                break
    if best is None:
        return ""
    _, bb, ny = best
    x1 = max(0, min(999, int(round(bb[0] * 999.0 / sw))))
    x2 = max(0, min(999, int(round(bb[2] * 999.0 / sw))))
    pad = max(1, int(round((x2 - x1) * 0.15)))
    x_lo = min(x2, x1 + pad)
    x_hi = max(x1, x2 - pad)
    return (
        f"Horizontal scrollable row at y={ny} (x={x1}..{x2}): "
        f"swipe left along y={ny} (e.g. [{x_hi}, {ny}] -> [{x_lo}, {ny}]) to reveal hidden items."
    )


def scrollable_unfilled_hint(
    els: Any,
    pending_values: Sequence[str],
    visible_editables: Sequence[Any],
    screen: Tuple[int, int] = (1080, 2400),
) -> str:
    """Warn when extracted slots remain unused on a vertically scrollable screen without matching EditTexts."""
    if not pending_values:
        return ""
    has_scrollable = any(
        _el_bool(e, "is_visible", True)
        and _el_bool(e, "is_scrollable", False)
        and not _is_horizontal_scrollable(e, screen=screen)
        for e in (els or ())
    )
    if not has_scrollable:
        return ""
    # Only emit when there are no visible empty editable fields left to fill directly.
    for e in (visible_editables or ()):
        if not _el_str(e, "text"):
            return ""
    preview = ", ".join(repr(v[:24]) for v in list(pending_values)[:2])
    return (
        f"Unused fields remain ({preview}) below the fold — scroll down (`swipe` up) "
        f"on the scrollable form before saving."
    )


class MultiItemQueue:
    """Ordered per-episode queue aligning parallel multi-item slots to an active index."""

    def __init__(self, items: Sequence[Dict[str, str]]) -> None:
        self.items: List[Dict[str, str]] = [dict(it) for it in items if it]
        self.current_idx: int = 0
        self.seen_save_sigs: set[Tuple[int, str]] = set()

    @classmethod
    def from_raw_lists(cls, raw_lists: Optional[Dict[str, Sequence[str]]]) -> Optional["MultiItemQueue"]:
        if not raw_lists:
            return None
        aligned_keys = [k for k, vals in raw_lists.items() if isinstance(vals, (list, tuple)) and len(vals) >= 2]
        if not aligned_keys:
            return None
        n = max(len(raw_lists[k]) for k in aligned_keys)
        items: List[Dict[str, str]] = []
        for idx in range(n):
            row: Dict[str, str] = {}
            for k in aligned_keys:
                seq = raw_lists[k]
                if idx < len(seq) and str(seq[idx]).strip():
                    row[k] = str(seq[idx]).strip()
            if row:
                items.append(row)
        return cls(items) if len(items) >= 2 else None

    @classmethod
    def from_numbered_dict(cls, params: Optional[Dict[str, Any]]) -> Optional["MultiItemQueue"]:
        """Build a queue from flattened numbered keys like `expense_1_amount`, `item_2_name`."""
        if not params or not isinstance(params, dict):
            return None
        pat = re.compile(r"^([a-z]+)_?(\d+)_([a-z0-9_]+)$", re.I)
        grouped: Dict[Tuple[str, int], Dict[str, str]] = {}
        prefixes: Dict[str, set[int]] = {}
        for raw_k, raw_v in params.items():
            if raw_v is None or not str(raw_v).strip():
                continue
            m = pat.fullmatch(str(raw_k).strip())
            if not m:
                continue
            prefix = m.group(1).lower()
            idx = int(m.group(2))
            field = m.group(3).lower()
            grouped.setdefault((prefix, idx), {})[field] = str(raw_v).strip()
            prefixes.setdefault(prefix, set()).add(idx)
        best_prefix = ""
        best_len = 1
        for pref, idxs in prefixes.items():
            if len(idxs) > best_len:
                best_len = len(idxs)
                best_prefix = pref
        if not best_prefix:
            return None
        items = [grouped[(best_prefix, idx)] for idx in sorted(prefixes[best_prefix])]
        return cls(items) if len(items) >= 2 else None

    def active_item(self) -> Dict[str, str]:
        if not self.items or self.current_idx >= len(self.items):
            return {}
        return dict(self.items[self.current_idx])

    def is_complete(self) -> bool:
        return bool(self.items) and self.current_idx >= len(self.items)

    def advance_if_saved(
        self,
        *,
        prior: Any,
        prior_labels: Optional[dict],
        screen_hash: str,
        els: Any,
    ) -> bool:
        """Advance cursor when a Save/Done/Create click closed or reset the item form."""
        if not self.items or self.current_idx >= len(self.items) or not prior:
            return False
        pl = prior_labels if isinstance(prior_labels, dict) else {}
        save_re = re.compile(r"^(?:save|done|ok|create)$", re.I)
        has_editable = any(
            _el_bool(e, "is_visible", True) and _el_bool(e, "is_editable", False)
            for e in (els or ())
        )
        # Advance once for each new Save-type tap that left editables closed (returned to list).
        if has_editable:
            return False
        for idx, act in enumerate(prior):
            if not isinstance(act, dict) or act.get("action_type") != "click":
                continue
            lbl = str(pl.get(idx) or act.get("label") or "").strip()
            if lbl and save_re.search(lbl) and (idx, "") not in self.seen_save_sigs:
                self.seen_save_sigs.add((idx, ""))
                if self.current_idx < len(self.items):
                    self.current_idx += 1
                    return True
        return False

    def prompt_hint(self) -> str:
        if len(self.items) < 2:
            return ""
        total = len(self.items)
        if self.is_complete():
            return (
                f"Multi-item queue COMPLETE ({total}/{total} items saved). "
                "Stop and finish/terminate now — do NOT add or repeat earlier items."
            )
        cur = self.current_idx + 1
        fields = ", ".join(f"{k}='{v}'" for k, v in self.active_item().items())
        return (
            f"Multi-item queue (active item {cur}/{total}): handle ONLY {{{fields}}} now, "
            f"then Save/Add. Do NOT re-enter earlier completed items."
        )


class QueryObservationBuffer:
    """Compact cross-screen A11y snippet accumulator for multi-screen IR query episodes."""

    def __init__(self, max_screens: int = 12, max_chars_per_screen: int = 420) -> None:
        self.max_screens = max_screens
        self.max_chars_per_screen = max_chars_per_screen
        self._seen_hashes: Dict[str, int] = {}
        self._entries: List[Tuple[str, str]] = []

    def record(self, screen_hash: str, els: Any) -> None:
        if not els or not screen_hash:
            return
        snippets: List[str] = []
        total = 0
        for e in els:
            if not _el_bool(e, "is_visible", True):
                continue
            pkg = _el_str(e, "package_name", "pkg").lower()
            if "systemui" in pkg or "inputmethod" in pkg or "nexuslauncher" in pkg:
                continue
            txt = _el_str(e, "text", "content_description", "description")
            if not txt:
                continue
            if len(txt) > 60:
                txt = txt[:57] + "..."
            if txt in snippets:
                continue
            snippets.append(txt)
            total += len(txt) + 3
            if total >= self.max_chars_per_screen:
                break
        if not snippets:
            return
        summary = " | ".join(snippets)[: self.max_chars_per_screen]
        if screen_hash in self._seen_hashes:
            self._entries[self._seen_hashes[screen_hash]] = (screen_hash, summary)
            return
        if len(self._entries) >= self.max_screens:
            return
        self._seen_hashes[screen_hash] = len(self._entries)
        self._entries.append((screen_hash, summary))

    def format_hint(self, *, current_hash: str = "") -> str:
        prior = [(i + 1, s) for i, (h, s) in enumerate(self._entries) if h != current_hash]
        if not prior:
            return ""
        lines = [f"Screen #{idx}: {txt}" for idx, txt in prior[-8:]]
        return "Previously viewed screens (for multi-screen comparison/counts):\n" + "\n".join(lines)
