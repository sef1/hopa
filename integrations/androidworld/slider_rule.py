"""Slider (SeekBar) target parsing + slide geometry. Pure logic, no I/O, no android imports.

Mirrors the p4_set_toggle / form_guard pattern: mmbert can rank a SeekBar node (it sees
"Brightness level" / "Use Bluetooth" etc.), but it can only tap the center, which lands a
Material SeekBar at ~50% — never the exact 255/1 that AndroidWorld's checker requires. This
module turns "pick the slider" into a horizontal drag from the bar center to the target
edge (overshooting, because the draggable track sits inside the bbox with padding).
"""
import re

_MAX = re.compile(r"\b(max|maximum|highest|full|brightest)\b", re.IGNORECASE)
_MIN = re.compile(r"\b(min|minimum|lowest|dim|dimmest|darkest)\b", re.IGNORECASE)
_PCT = re.compile(r"(\d{1,3})\s*%")
_OVERSHOOT = 60  # px past the bbox edge, to defeat SeekBar track padding


def parse_target(goal):
    """Target slider level in [0, 1], or None when the goal doesn't set a level.
    max/maximum/highest/full -> 1.0; min/minimum/lowest -> 0.0; 'N%' -> N/100."""
    g = goal or ""
    if _MAX.search(g):
        return 1.0
    if _MIN.search(g):
        return 0.0
    m = _PCT.search(g)
    if m:
        return max(0.0, min(1.0, int(m.group(1)) / 100.0))
    return None


def is_slider(class_name):
    """True when the node's class is a SeekBar (Android's slider widget)."""
    return "seekbar" in (class_name or "").lower()


def slide_plan(bounds, level):
    """((start_x, start_y), (end_x, end_y)) to drag a horizontal slider to `level`.
    bounds = [x_min, y_min, x_max, y_max]. Drags from the bar center to the target x,
    overshooting past the edge for min/max so the padding doesn't stop it short."""
    x_min, y_min, x_max, y_max = bounds
    mid_x = int((x_min + x_max) / 2)
    mid_y = int((y_min + y_max) / 2)
    if level >= 0.999:
        target_x = int(x_max) + _OVERSHOOT
    elif level <= 0.001:
        target_x = int(x_min) - _OVERSHOOT
    else:
        target_x = int(x_min + level * (x_max - x_min))
    return [mid_x, mid_y], [target_x, mid_y]
