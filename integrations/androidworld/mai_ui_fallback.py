"""MAI-UI-2B multimodal fallback controller, prompt builder, parser, and mapper.

Mirrors the Kotlin core implementation (`core/agent/.../decision/vlm/`) for
the Python AndroidWorld / `awbridge` scorer loop. Prompt format and action
schema credited to Tongyi-MAI/MAI-UI (Apache-2.0); see NOTICE.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import skill_v1
from runtime_logger import ModelRuntimeLogger

SCALE_MAX = 999

DEFAULT_AVAILABLE_APPS = [
    "Camera", "Chrome", "Clock", "Contacts", "Dialer", "Files", "Settings",
    "Markor", "Tasks", "Simple Draw Pro", "Simple Gallery Pro",
    "Simple SMS Messenger", "Audio Recorder", "Pro Expense",
    "Broccoli APP", "OSMand", "VLC", "Joplin", "Retro Music",
    "OpenTracks", "Simple Calendar Pro",
]

DESTRUCTIVE_KEYWORDS = (
    "pay", "payment", "checkout", "purchase", "buy", "order", "transfer",
    "send", "submit", "confirm", "delete", "remove", "erase", "uninstall",
    "reset", "publish", "post",
)


@dataclass
class MaiUiConfig:
    llm_gguf_path: str = ""
    mmproj_gguf_path: str = ""
    server_bin: str = ""
    openai_base_url: str = ""
    model_name: str = "MAI-UI-2B"
    quantization: str = "Q4_K_M"
    threads: int = 4
    context_size: int = 8192
    gpu_layers: int = 0
    temperature: float = 0.0
    top_p: float = 0.8
    top_k: int = 20
    max_tokens: int = 1024
    preload: bool = False
    max_history_images: int = 3
    min_image_pixels: int = 256 * 32 * 32
    max_image_pixels: int = 512 * 32 * 32
    qa_max_image_pixels: int = 768 * 32 * 32
    patch_align: int = 32
    confidence_threshold: float = 0.30
    min_margin: float = 0.10
    primary_max_step: int = 3
    max_steps: int = 15
    loop_repeat_threshold: int = 3
    redact_logs: bool = False
    a11y_in_vlm: bool = True

    @classmethod
    def from_env(cls) -> "MaiUiConfig":
        env = os.environ
        llm_gguf_path = env.get("HOPA_MAI_UI_LLM_GGUF", "")
        raw_quant = env.get("HOPA_MAI_UI_QUANTIZATION", "").strip()
        if raw_quant:
            quantization = raw_quant
        elif "q8_0" in os.path.basename(llm_gguf_path).lower():
            quantization = "Q8_0"
        else:
            quantization = "Q4_K_M"
        return cls(
            llm_gguf_path=llm_gguf_path,
            mmproj_gguf_path=env.get("HOPA_MAI_UI_MMPROJ_GGUF", ""),
            server_bin=env.get("HOPA_MAI_UI_SERVER", ""),
            openai_base_url=env.get("HOPA_MAI_UI_OPENAI_URL", ""),
            model_name=env.get("HOPA_MAI_UI_MODEL_NAME", "MAI-UI-2B"),
            quantization=quantization,
            threads=int(env.get("HOPA_MAI_UI_THREADS", "4")),
            context_size=int(env.get("HOPA_MAI_UI_CTX", "8192")),
            gpu_layers=int(env.get("HOPA_MAI_UI_GPU_LAYERS", "0")),
            temperature=float(env.get("HOPA_MAI_UI_TEMPERATURE", "0.0")),
            top_p=float(env.get("HOPA_MAI_UI_TOP_P", "0.8")),
            top_k=int(env.get("HOPA_MAI_UI_TOP_K", "20")),
            max_tokens=int(env.get("HOPA_MAI_UI_MAX_TOKENS", "1024")),
            preload=env.get("HOPA_MAI_UI_PRELOAD", "0") == "1",
            max_history_images=max(1, min(3, int(env.get("HOPA_MAI_UI_HISTORY_IMAGES", "3")))),
            max_image_pixels=int(env.get("HOPA_MAI_UI_MAX_PIXELS", str(512 * 32 * 32))),
            qa_max_image_pixels=int(env.get("HOPA_MAI_UI_QA_MAX_PIXELS", str(768 * 32 * 32))),
            confidence_threshold=float(env.get("HOPA_MAI_UI_CONFIDENCE_THRESHOLD", "0.30")),
            min_margin=float(env.get("HOPA_MAI_UI_MIN_MARGIN", "0.10")),
            max_steps=int(env.get("HOPA_MAI_UI_MAX_STEPS", "15")),
            redact_logs=env.get("HOPA_MAI_UI_REDACT_LOGS", "0") == "1",
            a11y_in_vlm=env.get("HOPA_MAI_UI_A11Y_IN_VLM", "1").strip().lower() not in ("0", "false", "no", "off", ""),
        )


def _action_space(available_apps: Optional[List[str]] = None) -> str:
    apps = list(dict.fromkeys(available_apps or DEFAULT_AVAILABLE_APPS))
    apps_json = json.dumps(apps, ensure_ascii=False)
    return (
        "## Output Format\n"
        "For each function call, return the thinking process in <thinking> </thinking> tags, and a json object "
        "with function name and arguments within <tool_call></tool_call> XML tags:\n"
        "```\n<thinking>\n...\n</thinking>\n<tool_call>\n"
        "{\"name\": \"mobile_use\", \"arguments\": <args-json-object>}\n</tool_call>\n```\n\n"
        "## Action Space\n\n"
        "{\"action\": \"click\", \"coordinate\": [x, y]}\n"
        "{\"action\": \"long_press\", \"coordinate\": [x, y]}\n"
        "{\"action\": \"type\", \"text\": \"\"}\n"
        "{\"action\": \"swipe\", \"direction\": \"up or down or left or right\", \"coordinate\": [x, y]} "
        "# \"coordinate\" is optional. Use the \"coordinate\" if you want to swipe a specific UI element.\n"
        "{\"action\": \"open\", \"text\": \"app_name\"}\n"
        "{\"action\": \"drag\", \"start_coordinate\": [x1, y1], \"end_coordinate\": [x2, y2]}\n"
        "{\"action\": \"system_button\", \"button\": \"button_name\"} # Options: back, home, menu, enter\n"
        "{\"action\": \"wait\"}\n"
        "{\"action\": \"ask_user\", \"text\": \"xxx\"} # Ask the user for missing information or confirmation.\n"
        "{\"action\": \"terminate\", \"status\": \"success or fail\"}\n"
        "{\"action\": \"answer\", \"text\": \"xxx\"}\n\n"
        "Coordinates use normalized integers in the 0-999 range ([0, 0] top-left to [999, 999] bottom-right).\n\n"
        "## Note\n"
        "- Write a small plan and finally summarize your next action (with its target element) in one sentence in <thinking></thinking> part.\n"
        f"- Available Apps: `{apps_json}`.\n"
        "You should use the `open` action to open the app as possible as you can, because it is the fast way to open the app.\n"
        "- You must follow the Action Space strictly, and return the correct json object within <thinking> </thinking> and <tool_call></tool_call> XML tags."
    )


def build_system_prompt(available_apps: Optional[List[str]] = None) -> str:
    return (
        "You are a GUI agent. You are given a task and your action history, with screenshots. "
        "You need to perform the next action to complete the task.\n\n"
    ) + _action_space(available_apps)


def build_query_system_prompt(available_apps: Optional[List[str]] = None) -> str:
    return build_system_prompt(available_apps) + (
        "\n- Only emit `answer` once the requested app, folder, filter, tab, or date is open on screen "
        "and the answer is visible; navigate first if not."
    )


QA_SYSTEM_PROMPT = (
    "You are answering a question about a mobile app shown in a screenshot. "
    "Read the question and the screenshot, then answer the question using only the "
    "information visible in the screenshot. Return ONLY the answer: a short phrase, a "
    "number, a date, a time, or a comma-separated list. No explanation, no preamble, "
    "no extra punctuation."
)


def compute_tile_target(
    width: int,
    height: int,
    min_pixels: int = 256 * 32 * 32,
    max_pixels: int = 768 * 32 * 32,
    patch_align: int = 32,
) -> Tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid dimensions {width}x{height}")
    align = max(1, patch_align)
    total = width * height
    sw, sh = float(width), float(height)
    if max_pixels > 0 and total > max_pixels:
        s = math.sqrt(max_pixels / total)
        sw *= s
        sh *= s
    elif min_pixels > 0 and total < min_pixels:
        s = math.sqrt(min_pixels / total)
        sw *= s
        sh *= s
    ow = max(align, int(round(sw / align)) * align)
    oh = max(align, int(round(sh / align)) * align)
    while max_pixels > 0 and ow * oh > max_pixels and (ow > align or oh > align):
        if ow >= oh and ow > align:
            ow = max(align, ow - align)
        elif oh > align:
            oh = max(align, oh - align)
        else:
            break
    return ow, oh


def preprocess_screenshot(
    image_bytes: bytes,
    config: MaiUiConfig,
    max_pixels: Optional[int] = None,
) -> Tuple[str, float, Tuple[int, int], Tuple[int, int]]:
    """Downscale screenshot to tile budget when Pillow is available; returns (b64, ms, orig, scaled)."""
    t0 = time.perf_counter()
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            orig = rgb.size
            budget = config.max_image_pixels if max_pixels is None else max_pixels
            target = compute_tile_target(
                orig[0], orig[1],
                min_pixels=config.min_image_pixels,
                max_pixels=budget,
                patch_align=config.patch_align,
            )
            if target != orig:
                rgb = rgb.resize(target, Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=88)
            out_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return out_b64, (time.perf_counter() - t0) * 1000.0, orig, target
    except Exception:
        # Pillow unavailable OR the frame is corrupt/blank (e.g. a truncated 8-byte PNG
        # stub raises PIL.UnidentifiedImageError, an OSError subclass). Fall back to raw
        # bytes rather than crash: the caller always has valid raw bytes to pass on.
        out_b64 = base64.b64encode(image_bytes).decode("ascii")
        return out_b64, (time.perf_counter() - t0) * 1000.0, (0, 0), (0, 0)


def map_coordinates(
    x: int,
    y: int,
    width: int,
    height: int,
    rotation_degrees: int = 0,
    insets: Tuple[int, int, int, int] = (0, 0, 0, 0),
    map_within_insets: bool = False,
) -> Tuple[int, int]:
    """Map [0, 999] coordinates to display pixels accounting for resolution, orientation, insets."""
    if width <= 0 or height <= 0:
        raise ValueError(f"display dimensions must be positive ({width}x{height})")
    nx = max(0, min(SCALE_MAX, int(x))) / float(SCALE_MAX)
    ny = max(0, min(SCALE_MAX, int(y))) / float(SCALE_MAX)
    rot = ((rotation_degrees % 360) + 360) % 360
    lw, lh = (height, width) if rot in (90, 270) and width < height else (width, height)
    if map_within_insets:
        il, it, ir, ib = insets
        min_x = max(0, min(lw - 1, il))
        max_x = max(min_x, lw - 1 - max(0, ir))
        min_y = max(0, min(lh - 1, it))
        max_y = max(min_y, lh - 1 - max(0, ib))
    else:
        min_x, max_x, min_y, max_y = 0, lw - 1, 0, lh - 1
    px = max(0, min(lw - 1, int(min_x + nx * (max_x - min_x))))
    py = max(0, min(lh - 1, int(min_y + ny * (max_y - min_y))))
    return px, py


_THINK_RE = re.compile(r"<think(?:ing)?>(.*?)</think(?:ing)?>", re.S | re.I)
_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S | re.I)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_UNQUOTED_KEY_RE = re.compile(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:")
_SINGLE_KEY_RE = re.compile(r"([{,]\s*)'([^'\\]+)'\s*:")
_SINGLE_VAL_RE = re.compile(r":\s*'([^'\\]*)'")
_SINGLE_LIST_RE = re.compile(r"([\[,]\s*)'([^'\\]*)'(?=\s*[,\]])")
_CURLY_QUOTES = str.maketrans({
    "\u201c": '"',  # "
    "\u201d": '"',  # "
    "\u201e": '"',  # "
    "\u2018": "'",  # '
    "\u2019": "'",  # '
    "\u201a": "'",  # '
})
# The model sometimes expresses a swipe as `"coordinate":[A], "coordinate":[B]`
# (duplicate key). Rename the second to end_coordinate so the pair survives
# JSON parsing and the direction can be inferred.
_DUP_COORD_RE = re.compile(r'(["\']coordinate["\']\s*:\s*\[[^\]]*\])\s*,\s*["\']coordinate["\']\s*:\s*(\[[^\]]*\])')
# Q8_0 occasionally writes a stray quote+space before the "arguments" key,
# e.g. `" "arguments": {...}` instead of `"arguments": {...}`.
_STRAY_ARGS_QUOTE_RE = re.compile(r'["\']\s+(["\'][Aa]rguments["\'])')
# Q8_0 occasionally appends a trailing `//}` (or `//...`) after the closing braces.
# Strip only outside JSON string literals so URLs (`https://...`) and strings
# containing `} //` (e.g. `"foo} // bar"}}`) are never truncated.
def _strip_trailing_line_comment(payload: str) -> str:
    in_quote: Optional[str] = None
    escaped = False
    last_close_brace = -1
    for i, ch in enumerate(payload):
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "}":
            last_close_brace = i
        elif (
            ch == "/"
            and i + 1 < len(payload)
            and payload[i + 1] == "/"
            and last_close_brace != -1
            and not payload[last_close_brace + 1 : i].strip()
            and "\n" not in payload[i:]
        ):
            return payload[:i].rstrip()
    return payload


def _collapse_point(raw_vals: Any, warnings: List[str]) -> Tuple[int, int]:
    if not isinstance(raw_vals, list):
        raise ValueError("coordinate must be a list")
    nums = [float(v) for v in raw_vals]
    if len(nums) == 2:
        rx, ry = nums[0], nums[1]
    elif len(nums) == 4:
        warnings.append("collapsed 4-element bbox to center")
        rx, ry = (nums[0] + nums[2]) / 2.0, (nums[1] + nums[3]) / 2.0
    else:
        raise ValueError(f"expected 2 or 4 coordinates, got {len(nums)}")
    ix, iy = int(round(rx)), int(round(ry))
    cx = max(0, min(SCALE_MAX, ix))
    cy = max(0, min(SCALE_MAX, iy))
    if (cx, cy) != (ix, iy):
        warnings.append(f"clamped coordinate [{ix}, {iy}] -> [{cx}, {cy}]")
    return cx, cy


def parse_mai_ui_output(raw_text: str) -> Dict[str, Any]:
    """Parse `<thinking>` and `<tool_call>` with JSON repair and regex fallback."""
    text = raw_text.strip().translate(_CURLY_QUOTES)
    if not text:
        raise ValueError("empty MAI-UI-2B output")
    warnings: List[str] = []
    repaired = False

    m_think = _THINK_RE.search(text)
    if m_think:
        thinking = m_think.group(1).strip()
    elif "</think>" in text:
        thinking = text.split("</think>", 1)[0].strip()
    else:
        thinking = ""

    m_call = _CALL_RE.search(text)
    if m_call:
        payload = m_call.group(1).strip()
        if "</tool_call>" not in text:
            repaired = True
            warnings.append("missing </tool_call> closing tag")
    else:
        start = text.find("{")
        end = text.rfind("}")
        payload = text[start : end + 1] if start >= 0 and end > start else text
        repaired = True

    payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", payload.strip(), flags=re.I)
    payload = _DUP_COORD_RE.sub(r'\1, "end_coordinate": \2', payload)
    payload = _STRAY_ARGS_QUOTE_RE.sub(r"\1", payload)
    payload = _strip_trailing_line_comment(payload).strip()

    obj: Optional[Dict[str, Any]] = None
    try:
        obj = json.loads(payload)
    except Exception:
        cand = payload
        if cand.count("{") > cand.count("}"):
            cand += "}" * (cand.count("{") - cand.count("}"))
            warnings.append("appended missing closing brace")
        cand = (
            cand.replace(": True", ": true")
            .replace(": False", ": false")
            .replace(": None", ": null")
        )
        cand = _SINGLE_KEY_RE.sub(r'\1"\2":', cand)
        cand = _SINGLE_VAL_RE.sub(r': "\1"', cand)
        cand = _SINGLE_LIST_RE.sub(r'\1"\2"', cand)
        cand = _UNQUOTED_KEY_RE.sub(r'\1"\2":', cand)
        cand = _TRAILING_COMMA_RE.sub(r"\1", cand)
        try:
            obj = json.loads(cand)
            repaired = True
            warnings.append("repaired malformed JSON syntax")
        except Exception:
            obj = None

    if isinstance(obj, dict):
        args = obj.get("arguments", obj)
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            obj = None
        elif "action" not in args:
            if "status" in args:
                action = dict(args)
                action["action"] = "terminate"
                repaired = True
                warnings.append("inferred terminate action from status field")
            else:
                obj = None
        else:
            action = dict(args)
            if "arguments" not in obj:
                repaired = True
                warnings.append("parsed flat action object")
    if obj is None:
        m_act = re.search(r"""["']?action["']?\s*[:=]\s*["']([a-zA-Z_]+)["']""", payload)
        m_status = re.search(r"""["']?status["']?\s*[:=]\s*["']((?:\\.|[^"'\\])*)["']""", payload)
        if not m_act and not m_status:
            raise ValueError("could not extract MAI-UI action")
        if m_act:
            action = {"action": m_act.group(1).lower()}
            warnings.append("extracted action via regex fallback")
        else:
            action = {"action": "terminate", "status": m_status.group(1)}
            warnings.append("inferred terminate action from status via regex fallback")
        repaired = True
        for key in ("coordinate", "start_coordinate", "end_coordinate"):
            m_pt = re.search(rf"""["']?{key}["']?\s*[:=]\s*\[([^\]]+)\]""", payload)
            if m_pt:
                action[key] = [float(x.strip()) for x in m_pt.group(1).split(",") if x.strip()]
        for key in ("text", "direction", "button", "status"):
            m_str = re.search(rf"""["']?{key}["']?\s*[:=]\s*["']((?:\\.|[^"'\\])*)["']""", payload)
            if m_str:
                action[key] = m_str.group(1)

    for key in ("coordinate", "start_coordinate", "end_coordinate"):
        if key in action and action[key] is not None:
            px, py = _collapse_point(action[key], warnings)
            action[key] = [px, py]
            if len(warnings) > 0:
                repaired = True

    # The model sometimes emits `swipe` with a coordinate pair instead of a
    # `direction` (e.g. coordinate + end_coordinate). Infer the direction from
    # the dominant axis of the vector so the action stays executable.
    if action.get("action") == "swipe" and action.get("direction") not in ("up", "down", "left", "right"):
        start = action.get("coordinate") or action.get("start_coordinate")
        end = action.get("end_coordinate")
        if start and end:
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            action["direction"] = (
                ("down" if dy >= 0 else "up")
                if abs(dy) >= abs(dx)
                else ("right" if dx >= 0 else "left")
            )
            warnings.append("inferred swipe direction from coordinate pair")
            repaired = True

    return {
        "thinking": thinking,
        "action": action,
        "repaired": repaired,
        "warnings": warnings,
    }


def _el_is_dict(el: Any) -> bool:
    return isinstance(el, dict)


def _el_bounds(el: Any) -> Optional[Tuple[int, int, int, int]]:
    if _el_is_dict(el):
        b = el.get("bounds")
        if b and len(b) == 4:
            return int(b[0]), int(b[1]), int(b[2]), int(b[3])
        return None
    b = getattr(el, "bbox_pixels", None)
    if b is not None:
        return int(b.x_min), int(b.y_min), int(b.x_max), int(b.y_max)
    return None


def _el_is_visible(el: Any) -> bool:
    return (el.get("visible", True) is not False) if _el_is_dict(el) else (getattr(el, "is_visible", True) is not False)


def _el_is_enabled(el: Any) -> bool:
    return (el.get("enabled", True) is not False) if _el_is_dict(el) else (getattr(el, "is_enabled", True) is not False)


def _el_is_editable(el: Any) -> bool:
    if _el_is_dict(el):
        return bool(el.get("editable")) or "edittext" in str(el.get("type") or el.get("class_name") or "").lower()
    return bool(getattr(el, "is_editable", False)) or "edittext" in str(getattr(el, "class_name", "") or "").lower()


def _el_is_focused(el: Any) -> bool:
    return bool(el.get("focused", False)) if _el_is_dict(el) else bool(getattr(el, "is_focused", False))


def _el_is_checked(el: Any) -> bool:
    return bool(el.get("checked", False)) if _el_is_dict(el) else bool(getattr(el, "is_checked", False))


def _el_is_scrollable(el: Any) -> bool:
    return bool(el.get("scrollable", False)) if _el_is_dict(el) else bool(getattr(el, "is_scrollable", False))


_INTERACTABLE_DICT_CLASSES = frozenset({
    "button", "imagebutton", "switch", "checkbox", "radiobutton",
    "togglebutton", "seekbar", "edittext", "spinner", "floatingactionbutton",
})

_CONTAINER_CLASS_TOKENS = (
    "layout", "viewgroup", "scrollview", "recyclerview",
    "listview", "gridview", "viewpager", "webview",
)


def _el_is_seekbar(el: Any) -> bool:
    return "seekbar" in _el_class_short(el).lower()


def _el_is_clickable(el: Any) -> bool:
    if _el_is_dict(el):
        if any(k in el for k in ("clickable", "long_clickable", "interactable")):
            return bool(el.get("clickable") or el.get("long_clickable") or el.get("interactable"))
        return _el_class_short(el).lower() in _INTERACTABLE_DICT_CLASSES or _el_is_editable(el)
    return bool(getattr(el, "is_clickable", False) or getattr(el, "is_long_clickable", False))


def _el_is_interactable(el: Any) -> bool:
    return _el_is_clickable(el) or _el_is_editable(el) or _el_is_seekbar(el)


def _el_class_short(el: Any) -> str:
    raw = str((el.get("class_name") or el.get("type") or "") if _el_is_dict(el) else (getattr(el, "class_name", None) or ""))
    short = raw.rsplit(".", 1)[-1].strip()
    return short or "View"


def _el_text_desc_hint(el: Any) -> Tuple[str, str, str]:
    if _el_is_dict(el):
        text = el.get("text")
        desc = el.get("description") or el.get("content_description")
        hint = el.get("hint") or el.get("hint_text")
    else:
        text = getattr(el, "text", None)
        desc = getattr(el, "content_description", None)
        hint = getattr(el, "hint_text", None)
    clean = lambda v: " ".join(str(v).split()) if v else ""
    return clean(text), clean(desc), clean(hint)


def _el_label(el: Any) -> str:
    text, desc, _ = _el_text_desc_hint(el)
    return " ".join(x for x in (text, desc) if x)


def _el_snap_label(el: Any) -> str:
    text, desc, hint = _el_text_desc_hint(el)
    if text and desc and text != desc:
        return f"{text} | {desc}"
    if text or desc or hint:
        return text or desc or hint
    rid_tail = _el_rid(el).rsplit("/", 1)[-1].strip()
    return f"#{rid_tail}" if rid_tail else ""


def _el_ref(el: Any, idx: int) -> str:
    ref = el.get("ref") if _el_is_dict(el) else getattr(el, "ref", None)
    return str(ref) if ref else f"i{idx}"


def _el_pkg(el: Any) -> str:
    return str(
        (el.get("package_name") or el.get("pkg") or "") if _el_is_dict(el)
        else (getattr(el, "package_name", None) or "")
    ).lower()


def _el_rid(el: Any) -> str:
    return str(
        (el.get("resource_id") or el.get("rid") or "") if _el_is_dict(el)
        else (getattr(el, "resource_id", None) or "")
    ).strip()


_KB_PKG_TOKENS = ("inputmethod", "gboard", "latinime", "swiftkey", "fleksy")


def _el_is_keyboard(el: Any) -> bool:
    """True for soft-keyboard / IME nodes, which waste the a11y tree budget.

    Restricted to IME packages and the unmistakable ``key_pos_*`` resource ids, so a
    legitimate in-app button (``open_keyboard_btn``, ``KeyboardView``) is not stripped."""
    pkg = _el_pkg(el)
    if any(k in pkg for k in _KB_PKG_TOKENS):
        return True
    return "key_pos_" in _el_rid(el).lower()


def format_a11y_tree(
    elements: Optional[List[Any]],
    width: int,
    height: int,
    max_chars: int = 1500,
) -> str:
    """Format visible UI elements into compact normalized [0-999] lines within `max_chars`."""
    if not elements or max_chars <= 0:
        return ""
    lines: List[str] = []
    total = 0
    has_dims = width > 0 and height > 0
    x_denom = max(1, width - 1)
    y_denom = max(1, height - 1)
    for idx, el in enumerate(elements):
        if not _el_is_visible(el):
            continue
        if _el_is_keyboard(el):
            continue
        bounds = _el_bounds(el)
        if bounds is not None and (bounds[2] <= bounds[0] or bounds[3] <= bounds[1]):
            continue
        text, desc, hint = _el_text_desc_hint(el)
        flags: List[str] = []
        if _el_is_checked(el):
            flags.append("checked")
        if _el_is_editable(el):
            flags.append("editable")
        if _el_is_scrollable(el):
            flags.append("scrollable")
        if _el_is_focused(el):
            flags.append("focused")
        if text and desc and text != desc:
            label_part = f"{text} | {desc}"
        else:
            label_part = text or desc or hint

        # Textless/desc-less nodes (icons) get a short resource-id tail so the VLM
        # can still tell them apart.
        if not label_part:
            rid_tail = _el_rid(el).rsplit("/", 1)[-1].strip()
            if rid_tail:
                label_part = f"#{rid_tail}"

        if not label_part and not flags:
            continue

        ref = (el.get("ref") if _el_is_dict(el) else getattr(el, "ref", None)) or f"i{idx}"
        cls = _el_class_short(el)
        coord_part = ""
        if bounds is not None and has_dims:
            cx = (bounds[0] + bounds[2]) / 2.0
            cy = (bounds[1] + bounds[3]) / 2.0
            nx = max(0, min(SCALE_MAX, int(round(cx * SCALE_MAX / x_denom))))
            ny = max(0, min(SCALE_MAX, int(round(cy * SCALE_MAX / y_denom))))
            coord_part = f" ({nx},{ny})"

        line = f"[{ref}]{coord_part} {cls}"
        if label_part:
            line += f": {label_part}"
        if flags:
            line += f" [{'/'.join(flags)}]"

        sep = 1 if lines else 0
        if total + sep + len(line) > max_chars:
            if not lines:
                return line[:max_chars]
            break
        lines.append(line)
        total += sep + len(line)
    return "\n".join(lines)


def _infer_swipe_direction(act: Dict[str, Any]) -> str:
    explicit = act.get("direction")
    if explicit:
        return str(explicit)
    x1, y1 = act.get("x1"), act.get("y1")
    x2, y2 = act.get("x2"), act.get("y2")
    if all(v is not None for v in (x1, y1, x2, y2)):
        dx = float(x2) - float(x1)
        dy = float(y2) - float(y1)
        if abs(dy) >= abs(dx):
            return "down" if dy >= 0 else "up"
        return "right" if dx >= 0 else "left"
    return ""


def format_prior_actions(
    prior: Optional[List[Dict[str, Any]]],
    last_tap: Optional[str] = None,
    limit: int = 6,
    prior_labels: Optional[Any] = None,
) -> str:
    """Format the latest `limit` executed actions (mmbert + VLM) as compact history lines."""
    if not prior or limit <= 0:
        return ""
    total_len = len(prior)
    tail = list(prior)[-limit:]
    start_idx = total_len - len(tail)
    start_num = start_idx + 1
    lines: List[str] = []
    tap_label = " ".join(str(last_tap).split()) if last_tap else ""
    for offset, act in enumerate(tail):
        step_num = start_num + offset
        real_idx = start_idx + offset
        is_last = offset == len(tail) - 1
        if not isinstance(act, dict):
            lines.append(f"{step_num}. {act}")
            continue
        atype = str(act.get("action_type") or act.get("action") or "unknown")
        if atype in ("click", "tap", "double_tap", "long_press"):
            x, y = act.get("x"), act.get("y")
            coord = f"({int(x)},{int(y)})" if x is not None and y is not None else ""
            side_lbl = ""
            if isinstance(prior_labels, dict):
                side_lbl = prior_labels.get(real_idx) or ""
            elif isinstance(prior_labels, (list, tuple)) and 0 <= real_idx < len(prior_labels):
                side_lbl = prior_labels[real_idx] or ""
            lbl = act.get("label") or side_lbl or (tap_label if is_last else "")
            lbl_part = f" '{lbl}'" if lbl else ""
            lines.append(f"{step_num}. {atype}{coord}{lbl_part}")
        elif atype == "input_text":
            txt = str(act.get("text") or "")
            if len(txt) > 80:
                txt = txt[:77] + "..."
            lines.append(f"{step_num}. type({txt!r})")
        elif atype == "swipe":
            direction = _infer_swipe_direction(act)
            x1, y1, x2, y2 = act.get("x1"), act.get("y1"), act.get("x2"), act.get("y2")
            coords = f" ({int(x1)},{int(y1)}->{int(x2)},{int(y2)})" if all(v is not None for v in (x1, y1, x2, y2)) else ""
            dir_part = f" {direction}" if direction else ""
            lbl_part = f" '{tap_label}'" if is_last and tap_label else ""
            lines.append(f"{step_num}. swipe{dir_part}{coords}{lbl_part}")
        elif atype == "open_app":
            app = act.get("app_name") or act.get("app") or ""
            lines.append(f"{step_num}. open_app({app!r})")
        elif atype == "navigate_back":
            lines.append(f"{step_num}. back")
        elif atype == "navigate_home":
            lines.append(f"{step_num}. home")
        elif atype in ("keyboard_enter", "press_key"):
            key = act.get("key") or ("enter" if atype == "keyboard_enter" else "")
            lines.append(f"{step_num}. key({key})")
        else:
            lines.append(f"{step_num}. {atype}")
    return "\n".join(lines)


def select_type_target_ref(
    elements: Optional[List[Any]],
    pixel_coordinate: Optional[List[int]] = None,
) -> Optional[str]:
    """Auto-target an EditText when VLM emits `type` without a ref.

    Priority: (1) editable element containing `pixel_coordinate` (smallest bbox),
    (2) focused visible EditText, (3) single visible EditText, else None.
    """
    if not elements:
        return None
    editables: List[Tuple[str, bool, Optional[Tuple[int, int, int, int]]]] = []
    for idx, el in enumerate(elements):
        if not _el_is_editable(el) or not _el_is_visible(el) or not _el_is_enabled(el):
            continue
        bounds = _el_bounds(el)
        if bounds is not None and (bounds[2] <= bounds[0] or bounds[3] <= bounds[1]):
            continue
        ref = (el.get("ref") if _el_is_dict(el) else getattr(el, "ref", None)) or f"i{idx}"
        editables.append((ref, _el_is_focused(el), bounds))
    if not editables:
        return None
    if pixel_coordinate is not None and len(pixel_coordinate) == 2:
        px, py = int(pixel_coordinate[0]), int(pixel_coordinate[1])
        hits = [
            (max(1, (b[2] - b[0]) * (b[3] - b[1])), ref)
            for ref, _foc, b in editables
            if b is not None and b[0] <= px <= b[2] and b[1] <= py <= b[3]
        ]
        if hits:
            hits.sort(key=lambda t: t[0])
            return hits[0][1]
    focused = [ref for ref, foc, _b in editables if foc]
    if focused:
        return focused[0]
    if len(editables) == 1:
        return editables[0][0]
    return None


def _top_element_label_at_point(
    elements: Optional[List[Any]],
    pixel_coordinate: Optional[List[int]],
    skip_editable: bool = True,
) -> Optional[str]:
    """Return the label of the smallest visible element containing `pixel_coordinate`."""
    if not elements or not pixel_coordinate or len(pixel_coordinate) != 2:
        return None
    px, py = int(pixel_coordinate[0]), int(pixel_coordinate[1])
    hits: List[Tuple[int, str]] = []
    for el in elements:
        if (skip_editable and _el_is_editable(el)) or not _el_is_visible(el):
            continue
        b = _el_bounds(el)
        if b is None or not (b[0] <= px <= b[2] and b[1] <= py <= b[3]):
            continue
        lab = _el_label(el)
        if lab:
            area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
            hits.append((area, lab))
    if not hits:
        return None
    hits.sort(key=lambda t: t[0])
    return hits[0][1]


def find_prohibited_commit_hit(
    elements: Optional[List[Any]],
    pixel_coordinate: Optional[List[int]],
    verbs: set,
) -> Optional[str]:
    """Return the matched label if `pixel_coordinate` hits a non-editable control matching `verbs`."""
    if not verbs:
        return None
    top_lab = _top_element_label_at_point(elements, pixel_coordinate, skip_editable=True)
    return top_lab if (top_lab and skill_v1.matches_prohibited_commit(top_lab, verbs)) else None


def snap_point_to_element(
    elements: Optional[List[Any]],
    pixel_coordinate: Optional[List[int]],
    max_dist_px: int = 24,
    screen_width: Optional[int] = None,
    screen_height: Optional[int] = None,
) -> Tuple[Optional[List[int]], Any, Optional[str], str]:
    """Snap a pixel point to the smallest visible interactable element containing or near it.

    Returns ``(snapped_xy, matched_el, ref, label)``. For ``SeekBar`` elements, preserves
    the exact ``[px, py]`` instead of snapping to center so slider positions stay accurate.
    """
    if pixel_coordinate is None or len(pixel_coordinate) != 2:
        return None, None, None, ""
    px, py = int(pixel_coordinate[0]), int(pixel_coordinate[1])
    if not elements:
        return [px, py], None, None, ""

    screen_area: Optional[int] = None
    if screen_width and screen_height and screen_width > 0 and screen_height > 0:
        screen_area = int(screen_width) * int(screen_height)
    else:
        max_x, max_y = 0, 0
        for el in elements:
            if not _el_is_visible(el):
                continue
            b = _el_bounds(el)
            if b is not None and b[2] > b[0] and b[3] > b[1]:
                if b[2] > max_x:
                    max_x = b[2]
                if b[3] > max_y:
                    max_y = b[3]
        if max_x >= 480 and max_y >= 800:
            screen_area = max_x * max_y

    containing: List[Tuple[int, int, Any, Tuple[int, int, int, int]]] = []
    nearby: List[Tuple[float, int, int, Any, Tuple[int, int, int, int]]] = []
    for idx, el in enumerate(elements):
        if not _el_is_visible(el) or not _el_is_enabled(el) or _el_is_keyboard(el):
            continue
        if not _el_is_interactable(el):
            continue
        b = _el_bounds(el)
        if b is None or b[2] <= b[0] or b[3] <= b[1]:
            continue
        area = (b[2] - b[0]) * (b[3] - b[1])
        text, desc, hint = _el_text_desc_hint(el)
        cls_l = _el_class_short(el).lower()
        is_container_cls = any(tok in cls_l for tok in _CONTAINER_CLASS_TOKENS) or cls_l == "view"
        is_huge = (area > 900 * 1600) or (screen_area is not None and area >= 0.65 * screen_area)
        if is_huge and not _el_is_editable(el) and (not (text or desc or hint) or is_container_cls):
            continue

        if b[0] <= px <= b[2] and b[1] <= py <= b[3]:
            containing.append((area, idx, el, b))
        elif max_dist_px >= 0:
            dx = max(b[0] - px, 0, px - b[2])
            dy = max(b[1] - py, 0, py - b[3])
            dist = math.hypot(dx, dy)
            if dist <= max_dist_px:
                nearby.append((dist, area, idx, el, b))

    if containing:
        containing.sort(key=lambda t: (t[0], t[1]))
        _, idx, el, b = containing[0]
    elif nearby:
        nearby.sort(key=lambda t: (t[0], t[1], t[2]))
        _, _, idx, el, b = nearby[0]
    else:
        return [px, py], None, None, ""

    ref = _el_ref(el, idx)
    label = _el_snap_label(el)
    if _el_is_seekbar(el):
        snapped_xy = [px, py]
    else:
        snapped_xy = [int((b[0] + b[2]) // 2), int((b[1] + b[3]) // 2)]
    return snapped_xy, el, ref, label


def is_focused_empty_editable(
    elements: Optional[List[Any]],
    pixel_coordinate: Optional[List[int]],
) -> bool:
    """True when `pixel_coordinate` targets an already-focused empty editable element."""
    if not elements or pixel_coordinate is None or len(pixel_coordinate) != 2:
        return False
    _, el, _, _ = snap_point_to_element(elements, pixel_coordinate)
    if el is None or not _el_is_editable(el) or not _el_is_focused(el):
        return False
    text, _desc, hint = _el_text_desc_hint(el)
    return not text or (bool(hint) and text.lower() == hint.lower())


def _focused_editable_info(elements: List[Any]) -> Optional[Tuple[str, str, str]]:
    for el in elements:
        if not _el_is_visible(el) or _el_is_keyboard(el) or not _el_is_editable(el) or not _el_is_focused(el):
            continue
        b = _el_bounds(el)
        if b is not None and (b[2] <= b[0] or b[3] <= b[1]):
            continue
        text, desc, hint = _el_text_desc_hint(el)
        rid_tail = _el_rid(el).rsplit("/", 1)[-1].strip()
        label = hint or desc or (f"#{rid_tail}" if rid_tail else "") or text or "EditText"
        effective_text = "" if (not text or (hint and text.lower() == hint.lower())) else text
        preview = effective_text[:40] + ("..." if len(effective_text) > 40 else "")
        ident = f"{_el_rid(el)}|{desc}|{hint}"
        return ident, label, preview
    return None


def _visible_element_labels(elements: List[Any]) -> List[str]:
    seen = set()
    out: List[str] = []
    for el in elements:
        if not _el_is_visible(el) or _el_is_keyboard(el):
            continue
        b = _el_bounds(el)
        if b is not None and (b[2] <= b[0] or b[3] <= b[1]):
            continue
        text, desc, hint = _el_text_desc_hint(el)
        if text and desc and text != desc:
            lbl = f"{text} | {desc}"
        elif text or desc or hint:
            lbl = text or desc or hint
        elif _el_is_interactable(el):
            rid_tail = _el_rid(el).rsplit("/", 1)[-1].strip()
            lbl = f"#{rid_tail}" if rid_tail else ""
        else:
            lbl = ""
        if not lbl:
            continue
        if len(lbl) > 40:
            lbl = lbl[:37] + "..."
        if lbl not in seen:
            seen.add(lbl)
            out.append(lbl)
    return out


def compute_a11y_diff(
    prev_elements: Optional[List[Any]],
    curr_elements: Optional[List[Any]],
    prev_pkg: str = "",
    curr_pkg: str = "",
    max_items: int = 6,
) -> str:
    """Compute 1-3 compact lines summarizing app, focused-field, and UI label changes."""
    if prev_elements is None or curr_elements is None:
        return ""
    lines: List[str] = []
    p_pkg = (prev_pkg or "").strip()
    c_pkg = (curr_pkg or "").strip()
    if p_pkg and c_pkg and p_pkg != c_pkg:
        lines.append(f"App changed: {p_pkg} -> {c_pkg}")

    prev_foc = _focused_editable_info(prev_elements)
    curr_foc = _focused_editable_info(curr_elements)
    if curr_foc is not None and curr_foc != prev_foc:
        _, label, preview = curr_foc
        if preview:
            lines.append(f"Focused field: '{label}' (text: {preview!r})")
        else:
            lines.append(f"Focused field: '{label}' (empty)")

    if max_items > 0:
        prev_labels = _visible_element_labels(prev_elements)
        curr_labels = _visible_element_labels(curr_elements)
        prev_set = set(prev_labels)
        curr_set = set(curr_labels)
        added = [x for x in curr_labels if x not in prev_set][:max_items]
        removed = [x for x in prev_labels if x not in curr_set][:max_items]
        parts: List[str] = []
        if added:
            parts.append(f"+[{', '.join(repr(x) for x in added)}]")
        if removed:
            parts.append(f"-[{', '.join(repr(x) for x in removed)}]")
        if parts:
            lines.append("Screen changes: " + " / ".join(parts))
    return "\n".join(lines)


def _actions_match_coarse(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """True when two VLM actions target the same control (tolerant of small pixel jitter)."""
    ka = str(a.get("action") or "unknown").lower()
    kb = str(b.get("action") or "unknown").lower()
    if ka != kb:
        return False
    if ka in ("click", "long_press"):
        ca = a.get("coordinate") or a.get("pixel_coordinate")
        cb = b.get("coordinate") or b.get("pixel_coordinate")
        if isinstance(ca, (list, tuple)) and len(ca) >= 2 and isinstance(cb, (list, tuple)) and len(cb) >= 2:
            return abs(int(ca[0]) - int(cb[0])) <= 60 and abs(int(ca[1]) - int(cb[1])) <= 60
        return False
    if ka in ("swipe", "drag"):
        sa, ea = a.get("start_coordinate"), a.get("end_coordinate")
        sb, eb = b.get("start_coordinate"), b.get("end_coordinate")
        if (
            isinstance(sa, (list, tuple)) and len(sa) >= 2
            and isinstance(ea, (list, tuple)) and len(ea) >= 2
            and isinstance(sb, (list, tuple)) and len(sb) >= 2
            and isinstance(eb, (list, tuple)) and len(eb) >= 2
        ):
            return (
                abs(int(sa[0]) - int(sb[0])) <= 80
                and abs(int(sa[1]) - int(sb[1])) <= 80
                and abs(int(ea[0]) - int(eb[0])) <= 80
                and abs(int(ea[1]) - int(eb[1])) <= 80
            )
        return str(a.get("direction") or "") == str(b.get("direction") or "")
    if ka == "type":
        return str(a.get("text") or "").strip().lower() == str(b.get("text") or "").strip().lower()
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _swipe_direction(act: Dict[str, Any]) -> str:
    d = str(act.get("direction") or "").strip().lower()
    if d in ("up", "down", "left", "right"):
        return d
    s, e = act.get("start_coordinate"), act.get("end_coordinate")
    if isinstance(s, (list, tuple)) and len(s) >= 2 and isinstance(e, (list, tuple)) and len(e) >= 2:
        dx = int(e[0]) - int(s[0])
        dy = int(e[1]) - int(s[1])
        if abs(dy) >= abs(dx) and abs(dy) >= 40:
            return "up" if dy < 0 else "down"
        if abs(dx) > abs(dy) and abs(dx) >= 40:
            return "left" if dx < 0 else "right"
    return ""


def _detect_repeated_swipes(trajectory: Any, min_run: int = 4) -> Optional[Tuple[str, int]]:
    """Return ``(direction, count)`` when the last `min_run`+ VLM actions are same-direction swipes."""
    if not trajectory or len(trajectory) < min_run:
        return None
    dirs: List[str] = []
    for item in reversed(trajectory):
        act = getattr(item, "action", item)
        if not isinstance(act, dict) or str(act.get("action") or "").lower() != "swipe":
            break
        d = _swipe_direction(act)
        if not d:
            break
        if dirs and d != dirs[0]:
            break
        dirs.append(d)
    if len(dirs) >= min_run:
        return dirs[0], len(dirs)
    return None


def _detect_trajectory_oscillation(trajectory: Any) -> Optional[Tuple[str, str]]:
    """Return ``(desc_a, desc_b)`` when the last 4 VLM actions alternate A -> B -> A -> B."""
    if not trajectory or len(trajectory) < 4:
        return None
    tail = trajectory[-4:]
    actions = [getattr(item, "action", item) for item in tail]
    if not all(isinstance(a, dict) for a in actions):
        return None
    if (
        _actions_match_coarse(actions[0], actions[2])
        and _actions_match_coarse(actions[1], actions[3])
        and not _actions_match_coarse(actions[0], actions[1])
    ):
        return (_format_action_desc(actions[0]), _format_action_desc(actions[1]))
    return None


def _format_action_desc(act: Dict[str, Any], elements: Optional[List[Any]] = None) -> str:
    kind = str(act.get("action") or "unknown")
    if kind in ("click", "long_press"):
        coord = act.get("coordinate")
        coord_str = f"({coord[0]},{coord[1]})" if coord and len(coord) == 2 else ""
        lbl = ""
        px_coord = act.get("pixel_coordinate")
        if elements is not None and px_coord:
            _, matched_el, _, snap_lbl = snap_point_to_element(elements, px_coord)
            if matched_el is not None and snap_lbl:
                lbl = snap_lbl
        lbl_part = f" '{lbl}'" if lbl else ""
        return f"{kind}{coord_str}{lbl_part}"
    if kind == "type":
        txt = str(act.get("text") or "")
        if len(txt) > 30:
            txt = txt[:27] + "..."
        return f"type({txt!r})"
    if kind == "swipe":
        direction = str(act.get("direction") or "").strip()
        return f"swipe {direction}".strip()
    if kind == "open":
        return f"open({act.get('text', '')!r})"
    if kind == "system_button":
        return f"system_button({act.get('button', '')!r})"
    return kind


def _infer_elements_pkg(elements: Optional[List[Any]]) -> str:
    if not elements:
        return ""
    for el in elements:
        if not _el_is_visible(el) or _el_is_keyboard(el):
            continue
        pkg = _el_pkg(el)
        if pkg:
            return pkg
    return ""


@dataclass
class _TrajectoryItem:
    step_index: int
    thinking: str
    action: Dict[str, Any]
    screenshot_b64: Optional[str] = None


def _format_compressed_trajectory(items: List[_TrajectoryItem], max_chars: int = 800) -> str:
    """Summarize trajectory steps whose screenshots dropped out of the sliding window."""
    if not items:
        return ""
    lines = [
        f"- step {item.step_index}: {json.dumps(item.action, separators=(',', ':'), ensure_ascii=False)}"
        for item in items
    ]
    kept_rev: List[str] = []
    total = 0
    for line in reversed(lines):
        sep = 1 if kept_rev else 0
        if total + sep + len(line) > max_chars:
            if not kept_rev:
                kept_rev.append(line[:max_chars])
            break
        kept_rev.append(line)
        total += sep + len(line)
    kept_rev.reverse()
    omitted = len(lines) - len(kept_rev)
    header = f"Earlier steps ({omitted} older omitted):" if omitted > 0 else "Earlier steps:"
    return header + "\n" + "\n".join(kept_rev)


def _extract_model_response(c: Any) -> str:
    """Return the completion's response text for telemetry recording.

    MAI-UI completions carry only ``.text``; Holo tool-calling replies leave
    ``.text`` empty and put the action in ``.tool_calls``. Serialize the tool
    calls to JSON so a tool-calling reply still records a non-empty
    ``model_response``, and fall back to ``""`` for a completion with neither.
    """
    text = getattr(c, "text", None)
    if text:
        return text
    tool_calls = getattr(c, "tool_calls", None)
    if tool_calls:
        return json.dumps(tool_calls)
    return ""


class MaiUiFallbackController:
    """Coordinates primary scorer thresholds + MAI-UI-2B multimodal fallback."""

    def __init__(
        self,
        vlm_client: Any,
        config: Optional[MaiUiConfig] = None,
        telemetry: Optional[ModelRuntimeLogger] = None,
        confirmation_hook: Optional[Callable[[Dict[str, Any], str], bool]] = None,
    ) -> None:
        self.vlm_client = vlm_client
        self.config = config or MaiUiConfig.from_env()
        self.telemetry = telemetry
        self.confirmation_hook = confirmation_hook
        self.trajectory: List[_TrajectoryItem] = []
        self._seen_action_screens: Dict[str, int] = {}
        self._last_screen_hash: Optional[str] = None
        self._prev_a11y_elements: Optional[List[Any]] = None
        self._prev_pkg: str = ""
        self._last_action_desc: str = ""
        self._last_act_sig: Optional[str] = None

    def reset(self) -> None:
        self.trajectory.clear()
        self._seen_action_screens.clear()
        self._last_screen_hash = None
        self._prev_a11y_elements = None
        self._prev_pkg = ""
        self._last_action_desc = ""
        self._last_act_sig = None

    def sync_external_step(
        self,
        screen_hash: str = "",
        elements: Optional[List[Any]] = None,
        foreground_pkg: str = "",
    ) -> None:
        """Keep screen hash and A11y diff baseline fresh when mmbert/rules act externally."""
        self._last_screen_hash = screen_hash or None
        if elements is not None:
            self._prev_a11y_elements = list(elements)
        pkg = (foreground_pkg or "").strip() or _infer_elements_pkg(elements)
        if pkg:
            self._prev_pkg = pkg
        self._last_action_desc = ""
        self._last_act_sig = None

    _QA_SORT_FILTER_RE = re.compile(r"\b(?:sort\s+by|by\s+priority|filter)\b", re.I)

    def answer_query(
        self,
        request_id: str,
        goal: str,
        screenshot_bytes: bytes,
        step: int = 0,
        qa_screen_text: str = "",
        prior_actions_text: str = "",
        qa_extra_hint: str = "",
    ) -> str:
        """Single screenshot QA call: answer the goal's question from the current screen.

        Returns the model's answer text (stripped), or '' when there is no client or no
        screenshot. Used by the answer_source path when mmbert picks finish on a query
        goal: a dedicated plain-text prompt is more reliable than the UI-agent prompt for
        extracting a concise answer."""
        if self.vlm_client is None or not screenshot_bytes:
            return ""
        shot_b64, pre_ms, _, _ = preprocess_screenshot(
            screenshot_bytes,
            self.config,
            max_pixels=self.config.qa_max_image_pixels,
        )
        user_parts: List[str] = [goal]
        if shot_b64:
            user_parts.append("<__media__>")
        if prior_actions_text:
            user_parts.append(f"Recent actions:\n{prior_actions_text}")
        if qa_screen_text and self.config.a11y_in_vlm:
            user_parts.append(f"Visible UI elements:\n{qa_screen_text}")
        if qa_screen_text and self._QA_SORT_FILTER_RE.search(qa_screen_text):
            user_parts.append(
                "Note: Do not answer with a Sort/Filter menu label (e.g. 'By priority'); "
                "read the underlying task/list items."
            )
        if qa_extra_hint:
            user_parts.append(qa_extra_hint)
        messages = [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]
        images = [shot_b64] if shot_b64 else []

        def _invoke():
            return self._invoke_vlm_qa(messages, images, self.config.temperature, self.config.max_tokens)

        if self.telemetry is not None:
            completion = self.telemetry.measure_call(
                request_id=request_id,
                step_index=step,
                model_name=self.config.model_name,
                model_role="answer_qa",
                quantization=self.config.quantization,
                fn=_invoke,
                extract_response=_extract_model_response,
                extract_metrics=lambda c: {
                    "image_preprocess_ms": pre_ms,
                    "prefill_ms": c.prefill_ms,
                    "decode_ms": c.decode_ms,
                    "prompt_tokens": c.prompt_tokens,
                    "generated_tokens": c.generated_tokens,
                    "tokens_per_sec": c.tokens_per_sec,
                },
                fallback_triggered=False,
                fallback_reason="answer_qa",
            )
        else:
            completion = _invoke()
        return completion.text.strip()

    def should_fallback_from_scores(
        self,
        scores: List[float],
        step: int,
        previous_execution_failed: bool = False,
        unresolved: bool = False,
    ) -> Optional[str]:
        """Mirrors Kotlin `ScorerConfidence.assess` + `ScorerWithVlmFallbackPolicy`."""
        if previous_execution_failed:
            return "primary_execution_failed"
        if step > self.config.primary_max_step:
            return "multi_step_navigation"
        if unresolved:
            return "unresolved_action"
        finite = [float(s) for s in scores if math.isfinite(float(s)) and float(s) > -1e29]
        if not finite:
            return "unresolved_action"
        m = max(finite)
        exps = [math.exp(s - m) for s in finite]
        total = sum(exps)
        probs = sorted(((e / total) if total > 0.0 else (1.0 / len(exps)) for e in exps), reverse=True)
        top_p = probs[0]
        runner_up = probs[1] if len(probs) >= 2 else 0.0
        if top_p < self.config.confidence_threshold:
            return "low_confidence"
        if len(probs) >= 2 and (top_p - runner_up) < self.config.min_margin:
            return "low_margin"
        return None

    def build_messages(
        self,
        goal: str,
        current_b64: str,
        available_apps: Optional[List[str]] = None,
        query: bool = False,
        screen_text: str = "",
        prior_actions_text: str = "",
        fallback_reason: str = "",
        clipboard_text: str = "",
        previous_failure_reason: str = "",
        launched_apps: Optional[List[str]] = None,
        note: str = "",
        unchanged_screen: bool = False,
        a11y_diff_text: str = "",
        focus_hint: str = "",
        post_type_feedback: str = "",
        early_loop_warning: str = "",
        app_skill_text: str = "",
    ) -> Tuple[List[Dict[str, str]], List[str]]:
        """Build canonical alternating system/user/assistant messages for Qwen3-VL / MAI-UI."""
        window = max(1, min(3, self.config.max_history_images))
        prior_imgs = window - 1
        start_img_idx = max(0, len(self.trajectory) - prior_imgs)

        # Compress any prefix steps without kept screenshots into text so we never
        # emit consecutive `assistant` turns or empty-image `user` turns.
        first_kept_idx = len(self.trajectory)
        for idx in range(start_img_idx, len(self.trajectory)):
            if self.trajectory[idx].screenshot_b64:
                first_kept_idx = idx
                break
        earlier_text = _format_compressed_trajectory(self.trajectory[:first_kept_idx])
        kept = self.trajectory[first_kept_idx:]

        ctx_parts: List[str] = []
        if fallback_reason:
            ctx_parts.append(f"Fallback reason: {fallback_reason}")
        if previous_failure_reason:
            ctx_parts.append(f"Previous action failed: {previous_failure_reason}")
        if launched_apps:
            ctx_parts.append("Already launched: " + ", ".join(launched_apps))
        if note:
            ctx_parts.append(f"Note: {note}")
        if early_loop_warning:
            ctx_parts.append(early_loop_warning)
        elif unchanged_screen:
            ctx_parts.append(
                "The screen did not change after your last action — that action had no "
                "effect. Do something different instead of repeating it."
            )
        if post_type_feedback:
            ctx_parts.append(post_type_feedback)
        if focus_hint:
            ctx_parts.append(focus_hint)
        if a11y_diff_text:
            ctx_parts.append(a11y_diff_text)
        if app_skill_text:
            ctx_parts.append(app_skill_text)
        if clipboard_text:
            ctx_parts.append(f"Clipboard content: {clipboard_text}")
        if prior_actions_text:
            ctx_parts.append(f"Prior actions:\n{prior_actions_text}")
        if screen_text and self.config.a11y_in_vlm:
            ctx_parts.append(f"Visible UI elements (0-999 normalized):\n{screen_text}")

        system = build_query_system_prompt(available_apps) if query else build_system_prompt(available_apps)
        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        images: List[str] = []

        turn0_prefix: List[str] = [goal]
        if earlier_text:
            turn0_prefix.append(earlier_text)

        if not kept:
            if current_b64:
                images.append(current_b64)
                turn0_prefix.append("<__media__>")
            turn0_prefix.extend(ctx_parts)
            messages.append({"role": "user", "content": "\n\n".join(turn0_prefix)})
            return messages, images

        for k_idx, item in enumerate(kept):
            user_parts: List[str] = list(turn0_prefix) if k_idx == 0 else []
            if item.screenshot_b64:
                images.append(item.screenshot_b64)
                user_parts.append("<__media__>")
            else:
                user_parts.append("(screen unavailable)")
            messages.append({"role": "user", "content": "\n\n".join(user_parts)})
            tc = json.dumps({"name": "mobile_use", "arguments": item.action}, separators=(",", ":"))
            messages.append({
                "role": "assistant",
                "content": f"<thinking>\n{item.thinking}\n</thinking>\n<tool_call>\n{tc}\n</tool_call>",
            })

        cur_parts: List[str] = []
        if current_b64:
            images.append(current_b64)
            cur_parts.append("<__media__>")
        cur_parts.extend(ctx_parts)
        if not cur_parts:
            cur_parts.append("(screen unavailable)")
        messages.append({"role": "user", "content": "\n\n".join(cur_parts)})
        return messages, images

    # ------------------------------------------------------------------ #
    # Backend-neutral hooks. `decide()` and `answer_query()` call ONLY these
    # three hooks (never `self.vlm_client` or the parser directly), so a
    # subclass can swap the backend (e.g. HoloFallbackController -> tool-calling)
    # without touching stop/guard/confirmation/loop-detection semantics.
    # ------------------------------------------------------------------ #

    def _build_decision_messages(
        self,
        *,
        goal: str,
        current_b64: str,
        step: int,
        screen_width: int,
        screen_height: int,
        rotation_degrees: int = 0,
        available_apps: Optional[List[str]] = None,
        query: bool = False,
        screen_text: str = "",
        prior_actions_text: str = "",
        fallback_reason: str = "",
        clipboard_text: str = "",
        previous_failure_reason: str = "",
        launched_apps: Optional[List[str]] = None,
        note: str = "",
        unchanged_screen: bool = False,
        a11y_diff_text: str = "",
        focus_hint: str = "",
        post_type_feedback: str = "",
        early_loop_warning: str = "",
        app_skill_text: str = "",
        elements: Optional[List[Any]] = None,
        element_scores: Optional[List[float]] = None,
    ) -> Tuple[List[Dict[str, str]], List[str]]:
        """Build the ``(messages, images)`` pair for one decision step.

        The base implementation delegates to :meth:`build_messages` with the exact
        arguments ``decide`` used before the hook split, so MAI-UI behavior is
        byte-identical. The extra ``step``/``screen_width``/``screen_height``/
        ``rotation_degrees``/``elements``/``element_scores`` kwargs are ignored
        here but consumed by ``HoloFallbackController`` to drive
        ``build_holo_messages`` and its a11y top-K compressor.
        """
        return self.build_messages(
            goal,
            current_b64,
            available_apps=available_apps,
            query=query,
            screen_text=screen_text,
            prior_actions_text=prior_actions_text,
            fallback_reason=fallback_reason,
            clipboard_text=clipboard_text,
            previous_failure_reason=previous_failure_reason,
            launched_apps=launched_apps,
            note=note,
            unchanged_screen=unchanged_screen,
            a11y_diff_text=a11y_diff_text,
            focus_hint=focus_hint,
            post_type_feedback=post_type_feedback,
            early_loop_warning=early_loop_warning,
            app_skill_text=app_skill_text,
        )

    def _invoke_vlm(
        self,
        messages: List[Dict[str, str]],
        images: List[str],
        temperature: float,
        max_tokens: int,
    ) -> Any:
        """Invoke the fallback VLM and return its completion object.

        Mirrors the exact ``vlm_client.complete`` call that ``decide``/``answer_query``
        used before the hook split (same kwargs, same values). Overridden by
        ``HoloFallbackController`` to route through ``complete_tools``.
        """
        return self.vlm_client.complete(
            messages=messages,
            images_b64=images,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
        )

    def _invoke_vlm_qa(
        self,
        messages: List[Dict[str, str]],
        images: List[str],
        temperature: float,
        max_tokens: int,
    ) -> Any:
        """Invoke the fallback VLM for a plain-text QA call and return its completion.

        Mirrors the exact ``vlm_client.complete`` call ``answer_query`` used before
        the QA hook split (same kwargs, same values). This is a *separate* hook
        from :meth:`_invoke_vlm` so a tool-calling backend (Holo) can keep routing
        its decision path through ``complete_tools`` while QA goes through plain
        ``complete()`` (a tool-call reply leaves ``completion.text`` empty).
        """
        return self.vlm_client.complete(
            messages=messages,
            images_b64=images,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
        )

    def _parse_vlm_reply(self, completion: Any) -> Dict[str, Any]:
        """Parse a completion into the normalized 4-key reply dict."""
        return parse_mai_ui_output(completion.text)

    def decide(
        self,
        *,
        request_id: str,
        goal: str,
        step: int,
        screenshot_bytes: bytes,
        screen_width: int,
        screen_height: int,
        rotation_degrees: int = 0,
        screen_hash: str = "",
        fallback_reason: str = "low_confidence",
        available_apps: Optional[List[str]] = None,
        screen_text: str = "",
        query: bool = False,
        elements: Optional[List[Any]] = None,
        prior_actions: Optional[List[Dict[str, Any]]] = None,
        prior_actions_text: str = "",
        last_tap: Optional[str] = None,
        clipboard_text: str = "",
        previous_failure_reason: str = "",
        launched_apps: Optional[List[str]] = None,
        note: str = "",
        foreground_pkg: str = "",
        a11y_diff_text: str = "",
        focus_hint: str = "",
        post_type_feedback: str = "",
        early_loop_warning: str = "",
        app_skill_text: str = "",
        temperature_override: Optional[float] = None,
        element_scores: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        if step >= self.config.max_steps:
            return {
                "stop": True,
                "reason": "max_steps_reached",
                "raw_response": "",
                "action": {"action": "terminate", "status": "fail"},
            }

        a11y_text = ""
        if self.config.a11y_in_vlm:
            a11y_text = screen_text or (
                format_a11y_tree(elements, screen_width, screen_height) if elements is not None else ""
            )
        prior_text = prior_actions_text or (
            format_prior_actions(prior_actions, last_tap=last_tap) if prior_actions else ""
        )
        curr_pkg = (foreground_pkg or "").strip() or _infer_elements_pkg(elements)
        diff_text = a11y_diff_text
        if not diff_text and elements is not None and self._prev_a11y_elements is not None:
            diff_text = compute_a11y_diff(
                self._prev_a11y_elements,
                elements,
                prev_pkg=self._prev_pkg,
                curr_pkg=curr_pkg,
            )

        unchanged_screen = bool(screen_hash) and screen_hash == self._last_screen_hash
        repeat_risk = bool(
            unchanged_screen
            and screen_hash
            and self._last_act_sig
            and self._last_act_sig.endswith("|" + screen_hash)
            and self._seen_action_screens.get(self._last_act_sig, 0) >= 1
        )
        osc_pair = _detect_trajectory_oscillation(self.trajectory)
        swipe_run = _detect_repeated_swipes(self.trajectory)
        last_traj_act = getattr(self.trajectory[-1], "action", None) if self.trajectory else None
        last_was_swipe = isinstance(last_traj_act, dict) and str(last_traj_act.get("action") or "").lower() == "swipe"
        loop_warning = early_loop_warning
        if osc_pair and not loop_warning:
            desc_a, desc_b = osc_pair
            loop_warning = (
                f"Loop detected: you have alternated between the same two actions "
                f"({desc_a} <-> {desc_b}). Do NOT repeat either one — inspect the "
                "screen and pick a different control (e.g. Save/Done/Confirm if fields are already set)."
            )
        elif repeat_risk and last_was_swipe and not loop_warning:
            desc = self._last_action_desc or "previous swipe"
            loop_warning = (
                f"Scroll edge reached: your last swipe ({desc}) left the screen unchanged — "
                "you are at the top/bottom of the scrollable list. Do NOT swipe in this "
                "direction again; answer from collected observations or switch view/filter."
            )
        elif repeat_risk and not loop_warning:
            desc = self._last_action_desc or "previous action"
            loop_warning = (
                f"Your last action ({desc}) left the screen unchanged — pick a "
                "different control or action instead of repeating it."
            )
        elif swipe_run and not loop_warning:
            sdir, scnt = swipe_run
            loop_warning = (
                f"Repeated scrolling detected: you have swiped {sdir} {scnt} times in a row. "
                "Stop blind scrolling — use the collected observations to answer, open a filter/sort, "
                "or change direction if needed."
            )
        call_temperature = (
            float(temperature_override)
            if temperature_override is not None
            else (max(self.config.temperature, 0.2) if (repeat_risk or osc_pair) else self.config.temperature)
        )

        shot_b64, pre_ms, _, _ = preprocess_screenshot(screenshot_bytes, self.config)
        messages, images = self._build_decision_messages(
            goal=goal,
            current_b64=shot_b64,
            step=step,
            screen_width=screen_width,
            screen_height=screen_height,
            rotation_degrees=rotation_degrees,
            available_apps=available_apps,
            query=query,
            screen_text=a11y_text,
            prior_actions_text=prior_text,
            fallback_reason=fallback_reason,
            clipboard_text=clipboard_text,
            previous_failure_reason=previous_failure_reason,
            launched_apps=launched_apps,
            note=note,
            unchanged_screen=unchanged_screen,
            a11y_diff_text=diff_text,
            focus_hint=focus_hint,
            post_type_feedback=post_type_feedback,
            early_loop_warning=loop_warning,
            app_skill_text=app_skill_text,
            elements=elements,
            element_scores=element_scores,
        )
        self._last_screen_hash = screen_hash or None
        if elements is not None:
            self._prev_a11y_elements = list(elements)
        if curr_pkg:
            self._prev_pkg = curr_pkg

        def _invoke():
            return self._invoke_vlm(messages, images, call_temperature, self.config.max_tokens)

        if self.telemetry is not None:
            completion = self.telemetry.measure_call(
                request_id=request_id,
                step_index=step,
                model_name=self.config.model_name,
                model_role="fallback_vlm",
                quantization=self.config.quantization,
                fn=_invoke,
                extract_response=_extract_model_response,
                extract_metrics=lambda c: {
                    "image_preprocess_ms": pre_ms,
                    "prefill_ms": c.prefill_ms,
                    "decode_ms": c.decode_ms,
                    "prompt_tokens": c.prompt_tokens,
                    "generated_tokens": c.generated_tokens,
                    "tokens_per_sec": c.tokens_per_sec,
                },
                fallback_triggered=True,
                fallback_reason=fallback_reason,
            )
        else:
            completion = _invoke()

        parsed = self._parse_vlm_reply(completion)
        act = dict(parsed["action"])
        kind = act["action"]

        if "coordinate" in act and act["coordinate"]:
            px, py = map_coordinates(
                act["coordinate"][0], act["coordinate"][1],
                screen_width, screen_height, rotation_degrees,
            )
            act["pixel_coordinate"] = [px, py]
        if "start_coordinate" in act and act["start_coordinate"]:
            sx, sy = map_coordinates(
                act["start_coordinate"][0], act["start_coordinate"][1],
                screen_width, screen_height, rotation_degrees,
            )
            act["pixel_start_coordinate"] = [sx, sy]
        if "end_coordinate" in act and act["end_coordinate"]:
            ex, ey = map_coordinates(
                act["end_coordinate"][0], act["end_coordinate"][1],
                screen_width, screen_height, rotation_degrees,
            )
            act["pixel_end_coordinate"] = [ex, ey]

        if kind == "type" and not act.get("ref") and elements is not None:
            target_ref = select_type_target_ref(elements, pixel_coordinate=act.get("pixel_coordinate"))
            if target_ref is not None:
                act["ref"] = target_ref

        if kind in ("click", "long_press") and elements is not None and act.get("pixel_coordinate"):
            neg_verbs = skill_v1.prohibited_commit_verbs(goal)
            if neg_verbs and find_prohibited_commit_hit(elements, act["pixel_coordinate"], neg_verbs) is not None:
                return {
                    "stop": True,
                    "reason": f"negative_commit_blocked:{'/'.join(sorted(neg_verbs))}",
                    "raw_response": completion.text,
                    "action": act,
                }

        # Confirmation hook for ask_user and destructive/commit actions
        if kind == "ask_user":
            approved = self.confirmation_hook(act, "ask_user") if self.confirmation_hook else False
            if not approved:
                return {
                    "stop": True,
                    "confirmation_required": True,
                    "reason": "ask_user",
                    "question": act.get("text", ""),
                    "raw_response": completion.text,
                    "action": act,
                }
        else:
            if elements is not None:
                target_label = (
                    _top_element_label_at_point(elements, act.get("pixel_coordinate"), skip_editable=False)
                    if kind in ("click", "long_press") and act.get("pixel_coordinate")
                    else None
                ) or ""
                haystack = f"{parsed['thinking']} {act.get('text', '')} {target_label}".lower()
            else:
                haystack = f"{parsed['thinking']} {act.get('text', '')} {screen_text}".lower()
            matched = next((kw for kw in DESTRUCTIVE_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", haystack)), None)
            if matched is not None:
                approved = self.confirmation_hook(act, matched) if self.confirmation_hook else False
                if not approved:
                    return {
                        "stop": True,
                        "confirmation_required": True,
                        "reason": f"destructive_or_commit:{matched}",
                        "raw_response": completion.text,
                        "action": act,
                    }

        # Loop detection on unchanged screen hash (coarse swipe direction prevents
        # minor coordinate jitter from bypassing scroll-edge termination).
        if kind == "swipe":
            sdir = _swipe_direction(act) or "unknown"
            sig = f"swipe:{sdir}|{screen_hash}"
        else:
            sig = json.dumps(act, sort_keys=True) + "|" + screen_hash
        self._seen_action_screens[sig] = self._seen_action_screens.get(sig, 0) + 1
        self._last_act_sig = sig
        self._last_action_desc = _format_action_desc(act, elements=elements)
        if self._seen_action_screens[sig] >= self.config.loop_repeat_threshold:
            return {
                "stop": True,
                "reason": "vlm_loop_detected",
                "raw_response": completion.text,
                "action": act,
            }

        self.trajectory.append(
            _TrajectoryItem(
                step_index=step,
                thinking=parsed["thinking"],
                action=parsed["action"],
                screenshot_b64=shot_b64,
            )
        )
        keep = max(1, min(3, self.config.max_history_images))
        if len(self.trajectory) > keep:
            for item in self.trajectory[: len(self.trajectory) - keep]:
                item.screenshot_b64 = None

        return {
            "stop": False,
            "raw_response": completion.text,
            "thinking": parsed["thinking"],
            "action": act,
            "repaired": parsed["repaired"],
            "warnings": parsed["warnings"],
            "image_preprocess_ms": pre_ms,
            "prefill_ms": completion.prefill_ms,
            "decode_ms": completion.decode_ms,
            "prompt_tokens": completion.prompt_tokens,
            "generated_tokens": completion.generated_tokens,
            "tokens_per_sec": completion.tokens_per_sec,
            "model_name": self.config.model_name,
            "quantization": self.config.quantization,
        }
