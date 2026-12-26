"""Generic Material TimePicker controller. Pure logic, no I/O, no android imports.

Mirrors the slider_rule pattern: small VLMs struggle with Android's 24-hour dual-ring
radial clock face, whereas standard Material TimePicker dialogs expose a mode toggle
(`material_timepicker_mode_button`) into plain hour/minute EditTexts and an OK button.
Reuses `generic_guards` element helpers so it works with both dict and UIElement lists.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import generic_guards as gg

_TIME_PICKER_RE = re.compile(
    r"(?i)(?:material_timepicker|material_clock|radial_picker|time_?picker)"
)
_DATE_PICKER_RE = re.compile(
    r"(?i)(?:date_?picker|material_calendar|calendar_view)"
)
_END_ROLE_RE = re.compile(r"(?:^|[^a-z0-9])(?:end|ends|until|stop)(?:$|[^a-z0-9])", re.I)
_START_ROLE_RE = re.compile(r"(?:^|[^a-z0-9])(?:start|starts|begin|begins|from|time)(?:$|[^a-z0-9])", re.I)
_IME_KEY_RE = re.compile(r"(?i)key_pos_|inputmethod|keyboard_view")
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
_MAX_SESSION_STEPS = 6


def resolve_target_times(extracted_params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Derive normalized start/end `HH:MM` targets and optional duration minutes.

    Returns `None` when no valid `start_time`/`time` slot exists.
    """
    if not extracted_params:
        return None
    raw_start = str(extracted_params.get("start_time") or extracted_params.get("time") or "").strip()
    m_start = _HHMM_RE.fullmatch(raw_start)
    if not m_start:
        return None
    sh, sm = int(m_start.group(1)), int(m_start.group(2))
    if not (0 <= sh <= 23 and 0 <= sm <= 59):
        return None
    start_24 = f"{sh:02d}:{sm:02d}"
    end_24 = ""
    dur_mins: Optional[int] = None
    raw_end = str(extracted_params.get("end_time") or "").strip()
    raw_dur = str(extracted_params.get("duration") or "").strip()
    if raw_end:
        m_end = _HHMM_RE.fullmatch(raw_end)
        if m_end:
            eh, em = int(m_end.group(1)), int(m_end.group(2))
            if 0 <= eh <= 23 and 0 <= em <= 59:
                end_24 = f"{eh:02d}:{em:02d}"
    if not end_24 and raw_dur:
        m_dur = re.search(r"(\d+)", raw_dur)
        if m_dur:
            d_val = int(m_dur.group(1))
            if 0 < d_val <= 1440:
                dur_mins = d_val
                total = (sh * 60 + sm + d_val) % 1440
                eh, em = divmod(total, 60)
                end_24 = f"{eh:02d}:{em:02d}"
    return {
        "start_24": start_24,
        "end_24": end_24 if end_24 and end_24 != start_24 else "",
        "duration_mins": dur_mins,
    }


def _el_blob(el: Any) -> str:
    return " ".join(
        p for p in (
            gg._el_str(el, "class_name", "cls"),
            gg._el_str(el, "resource_id", "rid"),
            gg._el_str(el, "content_description", "description"),
            gg._el_str(el, "hint_text", "hint"),
            gg._el_str(el, "text"),
        ) if p
    )


def _is_ime_el(el: Any) -> bool:
    rid = gg._el_str(el, "resource_id", "rid")
    pkg = gg._el_str(el, "package_name", "pkg")
    return bool(_IME_KEY_RE.search(rid)) or "inputmethod" in pkg.lower()


def is_time_picker_open(els: Any) -> bool:
    """True when a visible Material/Android TimePicker dialog is currently on screen."""
    has_time = False
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        cls_rid = f"{gg._el_str(e, 'class_name', 'cls')} {gg._el_str(e, 'resource_id', 'rid')}"
        if _TIME_PICKER_RE.search(cls_rid):
            has_time = True
        if _DATE_PICKER_RE.search(cls_rid):
            return False
    return has_time


def _find_time_inputs(els: Any, screen: Tuple[int, int] = (1080, 2400)) -> Tuple[Optional[int], Optional[int]]:
    """Return `(hour_idx, minute_idx)` for visible EditTexts inside a TimePicker.

    AndroidX Material TimePicker in text-input mode often exposes only the currently
    focused EditText (`is_editable=True`), auto-advancing from the left (hour) box
    to the right (minute) box after typing 2 digits — so a single compact numeric
    EditText is classified by horizontal midpoint relative to `screen[0] / 2`.
    """
    sw = max(1, int(screen[0] or 1080))
    editables: List[Tuple[int, int, str]] = []
    compact_numeric: List[Tuple[int, int, int, str]] = []
    hour_idx: Optional[int] = None
    minute_idx: Optional[int] = None
    for idx, e in enumerate(els or ()):
        if not gg._el_bool(e, "is_visible", True) or not gg._el_bool(e, "is_editable", False):
            continue
        if _is_ime_el(e):
            continue
        blob = _el_blob(e).lower()
        bb = gg._el_bbox(e)
        x_min = bb[0] if bb is not None else idx
        x_mid = ((bb[0] + bb[2]) // 2) if bb is not None else x_min
        w = (bb[2] - bb[0]) if bb is not None else 0
        txt = gg._el_str(e, "text")
        editables.append((idx, x_min, blob))
        if (not txt or txt.isdigit()) and (bb is None or w <= int(0.45 * sw)):
            compact_numeric.append((idx, x_min, x_mid, blob))
        if hour_idx is None and ("hour" in blob or "material_hour" in blob):
            hour_idx = idx
        elif minute_idx is None and ("minute" in blob or "material_minute" in blob):
            minute_idx = idx
    if hour_idx is not None and minute_idx is not None:
        return hour_idx, minute_idx
    if len(compact_numeric) == 2:
        ordered = sorted(compact_numeric, key=lambda t: t[1])
        return ordered[0][0], ordered[1][0]
    if len(compact_numeric) == 1 and hour_idx is None and minute_idx is None:
        idx, _xmin, x_mid, _blob = compact_numeric[0]
        return (idx, None) if x_mid < sw // 2 else (None, idx)
    if len(editables) == 2:
        ordered = sorted(editables, key=lambda t: t[1])
        return ordered[0][0], ordered[1][0]
    return hour_idx, minute_idx


def _find_mode_toggle(els: Any, screen: Tuple[int, int]) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        blob = _el_blob(e)
        if gg._PICKER_TOGGLE_RE.search(blob) and "keyboard" not in gg._el_str(e, "resource_id", "rid").lower():
            coords = gg._el_coords(e, screen)
            if coords is not None:
                return coords
    return None


def _find_ok_button(els: Any, screen: Tuple[int, int]) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    fallback_ok: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        rid = gg._el_str(e, "resource_id", "rid").lower()
        txt = gg._el_str(e, "text", "content_description", "description").strip().lower()
        if "material_timepicker_ok_button" in rid or ("timepicker" in rid and "ok" in rid):
            coords = gg._el_coords(e, screen)
            if coords is not None:
                return coords
        if fallback_ok is None and txt == "ok" and gg._el_bool(e, "is_clickable", True):
            coords = gg._el_coords(e, screen)
            if coords is not None:
                fallback_ok = coords
    return fallback_ok


def _find_period_button(
    els: Any,
    want_pm: bool,
    screen: Tuple[int, int],
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int], bool]]:
    """Return `(px, norm, is_selected)` for the target 12h AM/PM toggle button, if present."""
    rid_key = "pm_button" if want_pm else "am_button"
    txt_key = "pm" if want_pm else "am"
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        rid = gg._el_str(e, "resource_id", "rid").lower()
        txt = gg._el_str(e, "text", "content_description", "description").strip().lower()
        if (rid_key in rid and "material_clock_period" in rid) or (
            "period" in rid and txt == txt_key
        ):
            coords = gg._el_coords(e, screen)
            if coords is not None:
                selected = bool(
                    gg._el_bool(e, "is_checked", False) or gg._el_bool(e, "is_selected", False)
                )
                return coords[0], coords[1], selected
    return None


def _click_reply(px: Tuple[int, int], norm: Tuple[int, int], reason: str) -> Dict[str, Any]:
    return {
        "stop": False,
        "raw_response": "",
        "thinking": f"picker_rule: {reason}",
        "action": {
            "action": "click",
            "coordinate": [int(norm[0]), int(norm[1])],
            "pixel_coordinate": [int(px[0]), int(px[1])],
        },
        "repaired": False,
        "warnings": [],
    }


def _type_reply(ref: str, text: str, reason: str) -> Dict[str, Any]:
    return {
        "stop": False,
        "raw_response": "",
        "thinking": f"picker_rule: {reason}",
        "action": {
            "action": "type",
            "text": text,
            "ref": ref,
        },
        "repaired": False,
        "warnings": [],
    }


def _infer_opener_role(last_tap_label: str, last_tap_rid: str) -> str:
    blob = f"{last_tap_label or ''} {last_tap_rid or ''}"
    if _END_ROLE_RE.search(blob):
        return "end"
    if _START_ROLE_RE.search(blob):
        return "start"
    return ""


_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_MAX_DATE_SESSION_STEPS = 12
_MONTH_MAP_LOWER = {
    name: idx + 1
    for idx, names in enumerate(gg._MONTH_NAMES)
    for name in names
}
_MONTH_ALT_PAT = "|".join(sorted(_MONTH_MAP_LOWER.keys(), key=len, reverse=True))
_DAY_DESC_DMY_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_ALT_PAT})\.?\s+(\d{{4}})\b", re.I)
_DAY_DESC_MDY_RE = re.compile(rf"\b({_MONTH_ALT_PAT})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I)
_DAY_DESC_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_NEXT_MONTH_RE = re.compile(r"(?i)(?:next\s+month|(?:^|[_:/])next$)")
_PREV_MONTH_RE = re.compile(r"(?i)(?:prev(?:ious)?\s+month|(?:^|[_:/])prev$)")


def resolve_target_date_iso(extracted_params: Optional[Dict[str, Any]]) -> str:
    """Return validated `YYYY-MM-DD` target date from `extracted_params`, else ''."""
    if not extracted_params:
        return ""
    raw = str(extracted_params.get("start_date") or extracted_params.get("date") or "").strip()
    m = _ISO_DATE_RE.fullmatch(raw)
    if not m:
        return ""
    yyyy, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1900 <= yyyy <= 2100 and 1 <= mm <= 12 and 1 <= dd <= 31):
        return ""
    return f"{yyyy:04d}-{mm:02d}-{dd:02d}"


def _parse_day_desc_ymd(desc: str) -> Optional[Tuple[int, int, int]]:
    s = (desc or "").strip()
    if not s:
        return None
    m = _DAY_DESC_ISO_RE.search(s)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    m = _DAY_DESC_DMY_RE.search(s)
    if m:
        return int(m.group(3)), _MONTH_MAP_LOWER[m.group(2).lower()], int(m.group(1))
    m = _DAY_DESC_MDY_RE.search(s)
    if m:
        return int(m.group(3)), _MONTH_MAP_LOWER[m.group(1).lower()], int(m.group(2))
    return None


def _find_date_ok_button(els: Any, screen: Tuple[int, int]) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    fallback_ok: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        rid = gg._el_str(e, "resource_id", "rid").lower()
        txt = gg._el_str(e, "text", "content_description", "description").strip().lower()
        if rid.endswith(":id/button1") or "confirm_button" in rid:
            coords = gg._el_coords(e, screen)
            if coords is not None:
                return coords
        if fallback_ok is None and txt == "ok" and gg._el_bool(e, "is_clickable", True):
            coords = gg._el_coords(e, screen)
            if coords is not None:
                fallback_ok = coords
    return fallback_ok


def is_date_picker_open(els: Any) -> bool:
    """True when a visible Android/Material DatePicker dialog (with OK/confirm) is open."""
    if not els:
        return False
    has_widget = False
    has_ok = False
    day_cells = 0
    for e in els:
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        cls_rid = f"{gg._el_str(e, 'class_name', 'cls')} {gg._el_str(e, 'resource_id', 'rid')}"
        if _TIME_PICKER_RE.search(cls_rid):
            return False
        if _DATE_PICKER_RE.search(cls_rid) or "mtrl_picker" in cls_rid.lower() or "date_picker" in cls_rid.lower():
            has_widget = True
        rid_l = gg._el_str(e, "resource_id", "rid").lower()
        txt_l = gg._el_str(e, "text", "content_description", "description").strip().lower()
        if (rid_l.endswith(":id/button1") or "confirm_button" in rid_l or txt_l == "ok") and gg._el_bool(e, "is_clickable", True):
            has_ok = True
        t_raw = gg._el_str(e, "text").strip()
        desc_raw = gg._el_str(e, "content_description", "description").strip()
        if t_raw.isdigit() and 1 <= int(t_raw) <= 31 and _parse_day_desc_ymd(desc_raw) is not None:
            day_cells += 1
    return has_ok and (has_widget or day_cells >= 7)


def _find_day_cell(
    els: Any,
    target_iso: str,
    screen: Tuple[int, int],
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int], bool]]:
    ty, tm, td = (int(p) for p in target_iso.split("-"))
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        t_raw = gg._el_str(e, "text").strip()
        if not (t_raw.isdigit() and int(t_raw) == td):
            continue
        desc_raw = gg._el_str(e, "content_description", "description").strip()
        parsed = _parse_day_desc_ymd(desc_raw)
        if parsed == (ty, tm, td):
            coords = gg._el_coords(e, screen)
            if coords is not None:
                selected = bool(gg._el_bool(e, "is_selected", False) or gg._el_bool(e, "is_checked", False))
                return coords[0], coords[1], selected
    return None


def _displayed_year_month(els: Any) -> Optional[Tuple[int, int]]:
    counts: Dict[Tuple[int, int], int] = {}
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        t_raw = gg._el_str(e, "text").strip()
        if not (t_raw.isdigit() and 1 <= int(t_raw) <= 31):
            continue
        desc_raw = gg._el_str(e, "content_description", "description").strip()
        parsed = _parse_day_desc_ymd(desc_raw)
        if parsed is not None:
            ym = (parsed[0], parsed[1])
            counts[ym] = counts.get(ym, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _find_month_nav_button(
    els: Any,
    direction: str,
    screen: Tuple[int, int],
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    pat = _NEXT_MONTH_RE if direction == "next" else _PREV_MONTH_RE
    for e in (els or ()):
        if not gg._el_bool(e, "is_visible", True) or _is_ime_el(e):
            continue
        rid = gg._el_str(e, "resource_id", "rid")
        rid_tail = rid.split(":id/", 1)[-1] if ":id/" in rid else rid
        desc = gg._el_str(e, "content_description", "description")
        if (desc and pat.search(desc)) or (rid_tail and pat.search(rid_tail)):
            coords = gg._el_coords(e, screen)
            if coords is not None:
                return coords
    return None


class DatePickerSession:
    """Per-episode state machine driving standard Android/Material DatePicker dialogs."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tapped_target_iso: str = ""
        self._steps_in_session: int = 0
        self._pending_reply: Optional[Dict[str, Any]] = None

    def peek_pending(self) -> Optional[Dict[str, Any]]:
        return self._pending_reply

    def consume_pending(self) -> Optional[Dict[str, Any]]:
        rep = self._pending_reply
        self._pending_reply = None
        return rep

    def plan_next_action(
        self,
        els: Any,
        extracted_params: Optional[Dict[str, Any]],
        *,
        screen: Tuple[int, int] = (1080, 2400),
    ) -> Optional[Dict[str, Any]]:
        """Return a structured action dict if a DatePicker step should run, else `None`."""
        self._pending_reply = None
        if not is_date_picker_open(els):
            self._tapped_target_iso = ""
            self._steps_in_session = 0
            return None
        target_iso = resolve_target_date_iso(extracted_params)
        if not target_iso or self._steps_in_session >= _MAX_DATE_SESSION_STEPS:
            return None
        day_hit = _find_day_cell(els, target_iso, screen)
        if day_hit is not None:
            px, norm, is_sel = day_hit
            if self._tapped_target_iso == target_iso or is_sel:
                ok_btn = _find_date_ok_button(els, screen)
                if ok_btn is not None:
                    self._steps_in_session += 1
                    self._tapped_target_iso = ""
                    rep = _click_reply(ok_btn[0], ok_btn[1], f"confirm date {target_iso}")
                    self._pending_reply = rep
                    return rep
                return None
            self._tapped_target_iso = target_iso
            self._steps_in_session += 1
            rep = _click_reply(px, norm, f"select date {target_iso}")
            self._pending_reply = rep
            return rep
        disp_ym = _displayed_year_month(els)
        if disp_ym is not None:
            ty, tm, _td = (int(p) for p in target_iso.split("-"))
            direction = "next" if (ty, tm) > disp_ym else "prev"
            if (ty, tm) != disp_ym:
                nav = _find_month_nav_button(els, direction, screen)
                if nav is not None:
                    self._steps_in_session += 1
                    rep = _click_reply(nav[0], nav[1], f"navigate {direction} month toward {target_iso}")
                    self._pending_reply = rep
                    return rep
        return None


class TimePickerSession:
    """Per-episode state machine driving standard Material TimePicker dialogs via text input."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._active_role: str = ""
        self._toggled_text_mode: bool = False
        self._typed_hour: bool = False
        self._typed_minute: bool = False
        self._focused_minute: bool = False
        self._tapped_period: bool = False
        self._steps_in_session: int = 0
        self._completed_roles: set[str] = set()
        self._pending_reply: Optional[Dict[str, Any]] = None

    def peek_pending(self) -> Optional[Dict[str, Any]]:
        return self._pending_reply

    def consume_pending(self) -> Optional[Dict[str, Any]]:
        rep = self._pending_reply
        self._pending_reply = None
        return rep

    def _begin_session(self, role: str) -> None:
        self._active_role = role
        self._toggled_text_mode = False
        self._typed_hour = False
        self._typed_minute = False
        self._focused_minute = False
        self._tapped_period = False
        self._steps_in_session = 0

    def plan_next_action(
        self,
        els: Any,
        extracted_params: Optional[Dict[str, Any]],
        *,
        screen: Tuple[int, int] = (1080, 2400),
        last_tap_label: str = "",
        last_tap_rid: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Return a structured action dict if a Material TimePicker step should run, else `None`."""
        self._pending_reply = None
        if not is_time_picker_open(els):
            self._active_role = ""
            self._toggled_text_mode = False
            self._typed_hour = False
            self._typed_minute = False
            self._tapped_period = False
            self._steps_in_session = 0
            return None

        targets = resolve_target_times(extracted_params)
        if not targets:
            return None

        if not self._active_role:
            role = _infer_opener_role(last_tap_label, last_tap_rid)
            if not role:
                role = "end" if ("start" in self._completed_roles and targets["end_24"]) else "start"
            if role == "end" and not targets["end_24"]:
                return None
            self._begin_session(role)

        if self._steps_in_session >= _MAX_SESSION_STEPS:
            return None

        target_hhmm = targets["end_24"] if self._active_role == "end" else targets["start_24"]
        if not target_hhmm:
            return None
        th, tm = (int(p) for p in target_hhmm.split(":"))
        target_m_str = f"{tm:02d}"

        hour_idx, min_idx = _find_time_inputs(els, screen=screen)
        if hour_idx is None and min_idx is None:
            if not self._toggled_text_mode:
                toggle = _find_mode_toggle(els, screen)
                if toggle is not None:
                    self._toggled_text_mode = True
                    self._steps_in_session += 1
                    rep = _click_reply(toggle[0], toggle[1], f"switch {self._active_role} time picker to text input")
                    self._pending_reply = rep
                    return rep
            return None

        # Detect 12h vs 24h mode via presence of AM/PM toggle buttons.
        want_pm = th >= 12
        period_btn = _find_period_button(els, want_pm, screen)
        if period_btn is not None:
            target_h_str = f"{(th % 12 or 12):02d}"
        else:
            target_h_str = f"{th:02d}"

        if hour_idx is not None:
            cur_h = gg._el_str(els[hour_idx], "text")
            h_ok = cur_h.isdigit() and int(cur_h) == int(target_h_str)
            if not self._typed_hour and not h_ok:
                self._typed_hour = True
                self._steps_in_session += 1
                rep = _type_reply(f"i{hour_idx}", target_h_str, f"set {self._active_role} hour to {target_h_str}")
                self._pending_reply = rep
                return rep
            if (
                min_idx is None
                and not self._typed_minute
                and not self._focused_minute
                and int(target_m_str) != 0
            ):
                bb = gg._el_bbox(els[hour_idx])
                if bb is not None and bb[2] > bb[0] and bb[3] > bb[1]:
                    sw = max(1, int(screen[0] or 1080))
                    sh = max(1, int(screen[1] or 2400))
                    hw = bb[2] - bb[0]
                    mx = min(int(sw * 0.85), max(sw // 2 + 10, int(bb[2] + hw * 0.75)))
                    my = (bb[1] + bb[3]) // 2
                    nx = max(0, min(999, int(round(mx * 999.0 / sw))))
                    ny = max(0, min(999, int(round(my * 999.0 / sh))))
                    # Hour already matched target (`h_ok` is True), so don't re-type it after focusing minute.
                    self._typed_hour = True
                    self._focused_minute = True
                    self._steps_in_session += 1
                    rep = _click_reply((mx, my), (nx, ny), f"focus {self._active_role} minute box for {target_m_str}")
                    self._pending_reply = rep
                    return rep

        if min_idx is not None:
            cur_m = gg._el_str(els[min_idx], "text")
            m_ok = cur_m.isdigit() and int(cur_m) == int(target_m_str)
            if not self._typed_minute and not m_ok:
                self._typed_minute = True
                self._steps_in_session += 1
                rep = _type_reply(f"i{min_idx}", target_m_str, f"set {self._active_role} minute to {target_m_str}")
                self._pending_reply = rep
                return rep

        if period_btn is not None and not self._tapped_period and not period_btn[2]:
            self._tapped_period = True
            self._steps_in_session += 1
            rep = _click_reply(
                period_btn[0],
                period_btn[1],
                f"select {'PM' if want_pm else 'AM'} for {self._active_role} time",
            )
            self._pending_reply = rep
            return rep

        ok_btn = _find_ok_button(els, screen)
        if ok_btn is not None:
            self._completed_roles.add(self._active_role)
            role_done = self._active_role
            self._steps_in_session += 1
            self._active_role = ""
            rep = _click_reply(ok_btn[0], ok_btn[1], f"confirm {role_done} time {target_hhmm}")
            self._pending_reply = rep
            return rep

        return None
