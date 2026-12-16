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

import app_guides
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


def load_env_file(path: Optional[str] = None) -> None:
    """Load KEY=VALUE lines from `integrations/androidworld/.env` if present.

    Existing process env vars win, so a shell export overrides the file.
    """
    env_path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(key, value)


@dataclass
class MaiUiConfig:
    llm_gguf_path: str = ""
    mmproj_gguf_path: str = ""
    server_bin: str = ""
    openai_base_url: str = ""
    openai_api_key: str = ""
    model_name: str = "MAI-UI-2B"
    quantization: str = "Q4_K_M"
    threads: int = 4
    context_size: int = 6144
    gpu_layers: int = 0
    temperature: float = 0.0
    top_p: float = 0.8
    top_k: int = 20
    max_tokens: int = 512
    preload: bool = False
    max_history_images: int = 1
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

    @classmethod
    def from_env(cls) -> "MaiUiConfig":
        load_env_file()
        env = os.environ
        return cls(
            llm_gguf_path=env.get("HOPA_MAI_UI_LLM_GGUF", ""),
            mmproj_gguf_path=env.get("HOPA_MAI_UI_MMPROJ_GGUF", ""),
            server_bin=env.get("HOPA_MAI_UI_SERVER", ""),
            openai_base_url=env.get("HOPA_MAI_UI_OPENAI_URL", ""),
            openai_api_key=env.get("HOPA_MAI_UI_API_KEY", ""),
            model_name=env.get("HOPA_MAI_UI_MODEL_NAME", "MAI-UI-2B"),
            quantization=env.get("HOPA_MAI_UI_QUANTIZATION", "Q4_K_M"),
            threads=int(env.get("HOPA_MAI_UI_THREADS", "4")),
            context_size=int(env.get("HOPA_MAI_UI_CTX", "6144")),
            gpu_layers=int(env.get("HOPA_MAI_UI_GPU_LAYERS", "0")),
            temperature=float(env.get("HOPA_MAI_UI_TEMPERATURE", "0.0")),
            top_p=float(env.get("HOPA_MAI_UI_TOP_P", "0.8")),
            top_k=int(env.get("HOPA_MAI_UI_TOP_K", "20")),
            max_tokens=int(env.get("HOPA_MAI_UI_MAX_TOKENS", "512")),
            preload=env.get("HOPA_MAI_UI_PRELOAD", "0") == "1",
            max_history_images=max(1, min(3, int(env.get("HOPA_MAI_UI_HISTORY_IMAGES", "1")))),
            max_image_pixels=int(env.get("HOPA_MAI_UI_MAX_PIXELS", str(512 * 32 * 32))),
            qa_max_image_pixels=int(env.get("HOPA_MAI_UI_QA_MAX_PIXELS", str(768 * 32 * 32))),
            confidence_threshold=float(env.get("HOPA_MAI_UI_CONFIDENCE_THRESHOLD", "0.30")),
            min_margin=float(env.get("HOPA_MAI_UI_MIN_MARGIN", "0.10")),
            max_steps=int(env.get("HOPA_MAI_UI_MAX_STEPS", "15")),
            redact_logs=env.get("HOPA_MAI_UI_REDACT_LOGS", "0") == "1",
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
    return (
        "You are answering a question about a mobile app. You are shown the current screen; "
        "navigate (click, swipe, back, open) only when the answer to the question is NOT yet "
        "visible. As soon as the answer is visible in the screenshot, respond with the "
        "\"answer\" action giving the exact, concise answer (no prose). Do NOT tap an item to "
        "\"confirm\" it once you already know the answer — answer immediately.\n\n"
    ) + _action_space(available_apps)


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
_DSML_INVOKE_RE = re.compile(
    r"<｜｜DSML｜｜\s*invoke\b[^>]*>(.*?)</｜｜DSML｜｜\s*invoke>", re.S
)
_DSML_INVOKE_NAME_RE = re.compile(r'name="([^"]+)"')
_DSML_PARAM_RE = re.compile(
    r"<｜｜DSML｜｜\s*parameter\s+name=\"([^\"]+)\"[^>]*>(.*?)</｜｜DSML｜｜\s*parameter>",
    re.S,
)


def _dsml_payload(text: str) -> Optional[str]:
    """Convert DeepSeek DSML tool-call markup into a MAI-UI JSON payload."""
    m_invoke = _DSML_INVOKE_RE.search(text)
    if not m_invoke:
        return None
    open_tag_start = text.rfind("<｜｜DSML｜｜", 0, m_invoke.start(1))
    open_tag = text[open_tag_start:m_invoke.start(1)] if open_tag_start >= 0 else ""
    m_name = _DSML_INVOKE_NAME_RE.search(open_tag)
    invoke_name = m_name.group(1).strip().lower() if m_name else ""
    params: Dict[str, str] = {}
    for m_param in _DSML_PARAM_RE.finditer(m_invoke.group(1)):
        params[m_param.group(1)] = m_param.group(2).strip()
    nested_args: Optional[Dict[str, Any]] = None
    for key in ("input", "arguments"):
        raw = params.get(key)
        if not raw:
            continue
        try:
            candidate = json.loads(raw)
        except Exception:
            candidate = None
        if isinstance(candidate, dict) and "action" in candidate:
            nested_args = candidate
            break
    if nested_args is not None:
        return json.dumps(nested_args, ensure_ascii=False)
    if not params and invoke_name not in ("", "mobile_use"):
        return json.dumps({"action": invoke_name}, ensure_ascii=False)
    if not params:
        return None
    args: Dict[str, Any] = {}
    if "action" in params:
        args["action"] = params["action"].lower()
    if "arguments" in params:
        try:
            parsed_args = json.loads(params["arguments"])
        except Exception:
            parsed_args = None
        if isinstance(parsed_args, dict):
            args.update(parsed_args)
    generic = ("", "mobile_use", "tool_call", "thinking")
    if "action" not in args and invoke_name not in generic:
        # DeepSeek sometimes puts the action in the invoke name:
        # <invoke name="open"><parameter name="text">Markor</parameter></invoke>
        args = {k: v for k, v in params.items() if k not in ("arguments", "input")}
        args["action"] = invoke_name
    if "action" not in args:
        # Parameters may name fields directly (e.g. action="click" text="...").
        args = {k: v for k, v in params.items() if k not in ("arguments", "input")}
        if "action" in args:
            args["action"] = args["action"].lower()
    if "action" not in args and set(args.keys()) == {"text"}:
        # DeepSeek omitted the action entirely; the only usable hint is the text.
        args["action"] = "open"
    if "action" not in args:
        return None
    return json.dumps(args, ensure_ascii=False)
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
    dsml = _dsml_payload(text)
    if dsml is not None:
        payload = dsml
        repaired = True
        warnings.append("converted DeepSeek DSML tool call")
    elif m_call:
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
        raw_args = obj.get("arguments", obj)
        if isinstance(raw_args, str):
            raw_args = json.loads(raw_args)
        call_name = obj.get("name")
        if (
            isinstance(raw_args, dict)
            and "action" not in raw_args
            and isinstance(call_name, str)
            and call_name.strip().lower() not in ("", "mobile_use", "tool_call", "thinking")
        ):
            # DeepSeek sometimes emits {"name": "open", "arguments": {"text": "Camera"}}.
            action = dict(raw_args)
            action["action"] = call_name.strip().lower()
            repaired = True
            warnings.append("used tool name as action")
        elif (
            isinstance(raw_args, dict)
            and "action" not in raw_args
            and set(raw_args.keys()) == {"text"}
        ):
            action = dict(raw_args)
            action["action"] = "open"
            repaired = True
            warnings.append("inferred open action from text-only arguments")
        elif not isinstance(raw_args, dict) or "action" not in raw_args:
            obj = None
        else:
            action = dict(raw_args)
            if "arguments" not in obj:
                repaired = True
                warnings.append("parsed flat action object")
    if obj is None:
        m_act = re.search(r"""["']?action["']?\s*[:=]\s*["']([a-zA-Z_]+)["']""", payload)
        if not m_act:
            raise ValueError("could not extract MAI-UI action")
        action = {"action": m_act.group(1).lower()}
        repaired = True
        warnings.append("extracted action via regex fallback")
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
        if not text and not desc and not hint and not flags:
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

        if text and desc and text != desc:
            label_part = f"{text} | {desc}"
        else:
            label_part = text or desc or hint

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
) -> str:
    """Format the latest `limit` executed actions (mmbert + VLM) as compact history lines."""
    if not prior or limit <= 0:
        return ""
    total_len = len(prior)
    tail = list(prior)[-limit:]
    start_num = total_len - len(tail) + 1
    lines: List[str] = []
    tap_label = " ".join(str(last_tap).split()) if last_tap else ""
    for offset, act in enumerate(tail):
        step_num = start_num + offset
        is_last = offset == len(tail) - 1
        if not isinstance(act, dict):
            lines.append(f"{step_num}. {act}")
            continue
        atype = str(act.get("action_type") or act.get("action") or "unknown")
        if atype in ("click", "tap", "double_tap", "long_press"):
            x, y = act.get("x"), act.get("y")
            coord = f"({int(x)},{int(y)})" if x is not None and y is not None else ""
            lbl = act.get("label") or (tap_label if is_last else "")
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


@dataclass
class _TrajectoryItem:
    step_index: int
    thinking: str
    action: Dict[str, Any]
    screenshot_b64: Optional[str] = None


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

    def reset(self) -> None:
        self.trajectory.clear()
        self._seen_action_screens.clear()

    def answer_query(
        self,
        request_id: str,
        goal: str,
        screenshot_bytes: bytes,
        step: int = 0,
        qa_screen_text: str = "",
        prior_actions_text: str = "",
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
        messages = [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "user", "content": goal},
            {"role": "user", "content": "<__media__>"},
        ]
        ctx_parts: List[str] = []
        if prior_actions_text:
            ctx_parts.append(f"Recent actions:\n{prior_actions_text}")
        if qa_screen_text:
            ctx_parts.append(f"Visible UI elements:\n{qa_screen_text}")
        if ctx_parts:
            messages.append({"role": "user", "content": "\n\n".join(ctx_parts)})
        images = [shot_b64]

        def _invoke():
            return self.vlm_client.complete(
                messages=messages,
                images_b64=images,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
            )

        if self.telemetry is not None:
            completion = self.telemetry.measure_call(
                request_id=request_id,
                step_index=step,
                model_name=self.config.model_name,
                model_role="answer_qa",
                quantization=self.config.quantization,
                fn=_invoke,
                extract_response=lambda c: c.text,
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
        *,
        app_guide: str = "",
    ) -> Tuple[List[Dict[str, str]], List[str]]:
        window = max(1, min(3, self.config.max_history_images))
        prior_imgs = window - 1
        start_img_idx = max(0, len(self.trajectory) - prior_imgs)

        system = build_query_system_prompt(available_apps) if query else build_system_prompt(available_apps)
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": goal},
        ]
        images: List[str] = []
        for idx, item in enumerate(self.trajectory):
            if idx >= start_img_idx and item.screenshot_b64:
                images.append(item.screenshot_b64)
                messages.append({"role": "user", "content": "<__media__>"})
            tc = json.dumps({"name": "mobile_use", "arguments": item.action}, separators=(",", ":"))
            messages.append({
                "role": "assistant",
                "content": f"<thinking>\n{item.thinking}\n</thinking>\n<tool_call>\n{tc}\n</tool_call>",
            })
        if current_b64:
            images.append(current_b64)
            messages.append({"role": "user", "content": "<__media__>"})
        ctx_parts: List[str] = []
        if fallback_reason:
            ctx_parts.append(f"Fallback reason: {fallback_reason}")
        if clipboard_text:
            ctx_parts.append(f"Clipboard content: {clipboard_text}")
        if prior_actions_text:
            ctx_parts.append(f"Prior actions:\n{prior_actions_text}")
        if screen_text:
            ctx_parts.append(f"Visible UI elements (0-999 normalized):\n{screen_text}")
        guide = (app_guide or "").strip()
        if guide:
            ctx_parts.append(f"## App playbook\n{guide}")
        if ctx_parts:
            messages.append({"role": "user", "content": "\n\n".join(ctx_parts)})
        return messages, images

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
        app_guide: str = "",
        app_guide_pkg: str = "",
    ) -> Dict[str, Any]:
        if step >= self.config.max_steps:
            return {
                "stop": True,
                "reason": "max_steps_reached",
                "raw_response": "",
                "action": {"action": "terminate", "status": "fail"},
            }

        a11y_text = screen_text or (
            format_a11y_tree(elements, screen_width, screen_height) if elements is not None else ""
        )
        prior_text = prior_actions_text or (
            format_prior_actions(prior_actions, last_tap=last_tap) if prior_actions else ""
        )
        shot_b64, pre_ms, _, _ = preprocess_screenshot(screenshot_bytes, self.config)
        messages, images = self.build_messages(
            goal,
            shot_b64,
            available_apps=available_apps,
            query=query,
            screen_text=a11y_text,
            prior_actions_text=prior_text,
            fallback_reason=fallback_reason,
            clipboard_text=clipboard_text,
            app_guide=app_guide,
        )

        def _invoke():
            return self.vlm_client.complete(
                messages=messages,
                images_b64=images,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
            )

        guide_text = (app_guide or "").strip()
        guide_tokens = app_guides.estimate_tokens(guide_text) if guide_text else 0
        if self.telemetry is not None:
            completion = self.telemetry.measure_call(
                request_id=request_id,
                step_index=step,
                model_name=self.config.model_name,
                model_role="fallback_vlm",
                quantization=self.config.quantization,
                fn=_invoke,
                extract_response=lambda c: c.text,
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
                extra_fields={
                    "app_guide_pkg": (app_guide_pkg or "").strip(),
                    "app_guide_tokens": guide_tokens,
                },
            )
        else:
            completion = _invoke()

        parsed = parse_mai_ui_output(completion.text)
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

        # Loop detection on unchanged screen hash
        sig = json.dumps(act, sort_keys=True) + "|" + screen_hash
        self._seen_action_screens[sig] = self._seen_action_screens.get(sig, 0) + 1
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
