"""Holo3.1-4B prompt builder, OpenAI tool schemas, and reply parser.

Holo3.1-4B (H Company, Apache 2.0, Qwen3.5-4B base, 262k ctx) is the tool-calling
VLM fallback backend. Unlike the MAI-UI-2B backend (which parses ``<thinking>`` /
``<tool_call>`` XML out of a plain-text completion), Holo is driven through OpenAI
tool-calling: the model must end the loop by calling the ``answer`` or
``terminate`` tool.

This module is intentionally self-contained (stdlib only, no ``android_world``
import, no network) so it stays importable standalone for offline unit testing.
It maps Holo tool calls back onto the *same* normalized action contract emitted by
``mai_ui_fallback.parse_mai_ui_output`` so the downstream executor is unchanged:

    {"action": "click", "coordinate": [x, y]}            # 0-999 normalized
    {"action": "long_press", "coordinate": [x, y]}
    {"action": "swipe", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2], "direction": "up|down|left|right"}
    {"action": "drag", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2]}
    {"action": "type", "text": "..."}
    {"action": "open", "text": "app_name"}
    {"action": "system_button", "button": "back|home|menu|enter"}
    {"action": "wait", "seconds": 1.0}
    {"action": "answer", "text": "..."}
    {"action": "ask_user", "text": "..."}
    {"action": "terminate", "status": "success|fail"}

The parsed reply carries exactly the same four keys as ``parse_mai_ui_output`` —
``thinking``, ``action``, ``repaired``, ``warnings`` — with no extra ``stop`` flag.
``answer`` and ``terminate`` are ordinary actions like any other.

Coordinate convention: Holo emits integers in [0, 1000]; they are rescaled to the
[0, 999] space used by the MAI-UI contract (``int(v * 999 / 1000)``, clamped to
[0, 999], so [500, 1000] -> [499, 999]).
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

# The controller subclasses the MAI-UI fallback controller to reuse its stop/
# guard/confirmation/loop-detection pipeline. `mai_ui_fallback` is a sibling
# module in this package (stdlib only, no network) so this stays offline-testable.
from mai_ui_fallback import (
    MaiUiConfig,
    MaiUiFallbackController,
    _el_bounds,
    _el_class_short,
    _el_is_checked,
    _el_is_editable,
    _el_is_focused,
    _el_is_interactable,
    _el_is_keyboard,
    _el_is_scrollable,
    _el_is_visible,
    _el_ref,
    _el_rid,
    _el_text_desc_hint,
)


def resolve_vlm_backend(env: Optional[Dict[str, str]] = None) -> str:
    """Resolve the fallback VLM backend from ``HOPA_VLM_BACKEND`` (default ``mai_ui``).

    Returns ``"mai_ui"`` or ``"holo"``. Raises ``RuntimeError`` for an unknown
    value, or when ``holo`` is requested but ``HOPA_HOLO_OPENAI_URL`` is not set.
    ``HoloConfig.from_env()`` supplies a default URL, so the presence check must
    read the environment directly to distinguish "unset" from "defaulted".
    """
    env = os.environ if env is None else env
    backend = (env.get("HOPA_VLM_BACKEND") or "").strip().lower()
    if backend in ("", "mai_ui", "mai-ui", "maiui"):
        return "mai_ui"
    if backend == "holo":
        if not (env.get("HOPA_HOLO_OPENAI_URL") or "").strip():
            raise RuntimeError(
                "HOPA_VLM_BACKEND=holo requires HOPA_HOLO_OPENAI_URL to be set to the "
                "Holo3.1-4B llama-server OpenAI-compatible endpoint "
                "(e.g. http://127.0.0.1:8080/v1)."
            )
        return "holo"
    raise RuntimeError(
        f"unknown HOPA_VLM_BACKEND value {backend!r} (expected 'mai_ui' or 'holo')"
    )


# Normalized output coordinate scale (MAI-UI contract).
SCALE_MAX = 999
# Holo's input coordinate convention.
HOLO_SCALE_MAX = 1000
# Maximum number of screenshot user turns kept in a single request (incl. current).
MAX_SCREENSHOTS = 3

DEFAULT_AVAILABLE_APPS = [
    "Camera", "Chrome", "Clock", "Contacts", "Dialer", "Files", "Settings",
    "Markor", "Tasks", "Simple Draw Pro", "Simple Gallery Pro",
    "Simple SMS Messenger", "Audio Recorder", "Pro Expense",
    "Broccoli APP", "OSMand", "VLC", "Joplin", "Retro Music",
    "OpenTracks", "Simple Calendar Pro",
]

# The full MAI-UI action vocabulary: 11 actions (CLICK/LONG_PRESS/TYPE/SWIPE/
# DRAG/OPEN/SYSTEM_BUTTON/WAIT/ASK_USER/ANSWER/TERMINATE).
HOLO_ACTION_NAMES = (
    "click", "long_press", "swipe", "drag", "type", "open",
    "system_button", "wait", "answer", "ask_user", "terminate",
)

_COORD_PROP: Dict[str, Any] = {
    "type": "array",
    "description": "Normalized [x, y] integer coordinates in the 0-1000 range "
                   "([0, 0] top-left to [1000, 1000] bottom-right).",
    "items": {"type": "integer", "minimum": 0, "maximum": 1000},
    "minItems": 2,
    "maxItems": 2,
}

def _tool(name: str, description: str, properties: Dict[str, Any],
          required: List[str]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


HOLO_TOOLS: List[Dict[str, Any]] = [
    _tool("click", "Tap the element at the given coordinate.",
          {"coordinate": _COORD_PROP}, ["coordinate"]),
    _tool("long_press", "Press and hold the element at the given coordinate.",
          {"coordinate": _COORD_PROP}, ["coordinate"]),
    _tool("swipe", "Drag your finger from start_coordinate to end_coordinate.",
          {"start_coordinate": _COORD_PROP, "end_coordinate": _COORD_PROP},
          ["start_coordinate", "end_coordinate"]),
    _tool("drag", "Drag an element from start_coordinate to end_coordinate.",
          {"start_coordinate": _COORD_PROP, "end_coordinate": _COORD_PROP},
          ["start_coordinate", "end_coordinate"]),
    _tool("type", "Enter text into the focused field.",
          {"text": {"type": "string", "description": "The text to type."}}, ["text"]),
    _tool("open", "Open an app by name.",
          {"app": {"type": "string", "description": "The app name to open."}}, ["app"]),
    _tool("system_button", "Press a system button (back, home, menu, enter).",
          {"button": {"type": "string", "enum": ["back", "home", "menu", "enter"]}},
          ["button"]),
    _tool("wait", "Wait for the given number of seconds.",
          {"seconds": {"type": "number", "minimum": 0, "description": "Seconds to wait."}},
          ["seconds"]),
    _tool("answer", "Provide the final answer and end the task.",
          {"text": {"type": "string", "description": "The final answer text."}}, ["text"]),
    _tool("ask_user", "Ask the user for missing information or confirmation.",
          {"text": {"type": "string", "description": "The question to ask the user."}}, ["text"]),
    _tool("terminate", "End the task with a final status.",
          {"status": {"type": "string", "enum": ["success", "fail"],
                      "description": "The task outcome."}}, ["status"]),
]


# --------------------------------------------------------------------------- #
# A11y top-K compressor
# --------------------------------------------------------------------------- #

# Default number of ranked a11y nodes kept in an action-turn decision prompt.
DEFAULT_HOLO_TOP_K = 8

# Skip top-K compression when a screen has at most this many visible, non-keyboard,
# non-zero-area elements: compressing sparse screens (e.g. dialogs, camera, toggles)
# saves almost no tokens while risking dropping non-clickable state indicators.
DEFAULT_HOLO_COMPRESS_MIN_NODES = 16

# Coordinate-convention note appended to compressed action-turn prompts. Deliberately
# concise for a 4B model: the emitted 0-1000 coords are used verbatim by the VLM.
COMPRESSED_COORD_NOTE = (
    "UI element coordinates are 0-1000; emit tool outputs in 0-1000."
)

# BONUS: exact class short-name matches are a strong decision signal. TextView
# nets +1 here (and, after the penalty fix below, no longer loses that +1 to a
# bare-substring "View" penalty).
_BONUS_CLASS_SHORTS = frozenset({
    "Button", "TextView", "EditText", "CheckBox", "Switch", "ImageButton",
})

# PENALTY: exact short-name "View" is a plain container; "Layout"/"Decor"
# substrings mark container/decor nodes (e.g. "DecorView" contains "Decor").
# Deliberately NOT a bare-substring "View" (which would also hit TextView,
# ImageView, etc.) and NOT "FrameLayout" (covered by the "Layout" substring).
_PENALTY_EXACT_CLASSES = frozenset({"View"})
_PENALTY_CLASS_SUBSTRINGS = ("Layout", "Decor")


def holo_top_k() -> int:
    """Read the a11y compressor cap from ``HOPA_HOLO_TOP_K`` (default 8).

    ``0`` disables compression (full tree). Distinct from ``MaiUiConfig.top_k``,
    which is the llama-server sampling ``top_k`` and is left untouched.
    """
    raw = (os.environ.get("HOPA_HOLO_TOP_K") or "").strip()
    if not raw:
        return DEFAULT_HOLO_TOP_K
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_HOLO_TOP_K


def _rank_score(el: Any, width: int, height: int) -> float:
    text, desc, hint = _el_text_desc_hint(el)
    has_label = bool(text or desc or hint)
    cls = _el_class_short(el)
    bonus = 1.0 if cls in _BONUS_CLASS_SHORTS else 0.0
    penalty = 1.0 if (cls in _PENALTY_EXACT_CLASSES or any(tok in cls for tok in _PENALTY_CLASS_SUBSTRINGS)) else 0.0
    area_norm = 0.0
    bounds = _el_bounds(el)
    if bounds is not None and width > 0 and height > 0:
        w = max(0, bounds[2] - bounds[0])
        h = max(0, bounds[3] - bounds[1])
        area_norm = (w * h) / float(width * height)
    return (
        5.0 * float(_el_is_interactable(el))
        + 3.0 * float(_el_is_editable(el))
        + 3.0 * float(_el_is_focused(el))
        + 2.0 * float(_el_is_checked(el))
        + 2.0 * float(has_label)
        + bonus
        - penalty
        + min(area_norm, 1.0)
    )


def candidate_node_text(el: Any) -> str:
    """Mirror ``scorer_client.node_text`` for a dict OR UIElement object.

    Joins ``text | content_description | hint_text | tooltip_text | resource-id
    tail`` and truncates to 200 chars — the exact candidate representation the
    mmbert scorer was trained on, so per-element scores align with ``els`` order.
    """
    if isinstance(el, dict):
        text = el.get("text")
        desc = el.get("content_description")
        hint = el.get("hint_text")
        tooltip = el.get("tooltip_text")
        rid = el.get("resource_id") or el.get("view_id_resource_name")
    else:
        text = getattr(el, "text", None)
        desc = getattr(el, "content_description", None)
        hint = getattr(el, "hint_text", None)
        tooltip = getattr(el, "tooltip_text", None) or getattr(el, "tooltip", None)
        rid = getattr(el, "resource_id", None) or getattr(el, "view_id_resource_name", None)
    parts = [str(v) for v in (text, desc, hint, tooltip) if v]
    if rid:
        parts.append(str(rid).split("/")[-1])
    return " | ".join(parts)[:200]


_WORD_RE = re.compile(r"[a-z0-9]+")


# Overlap-derived scores are weighted so the additive _rank_score blend in
# _rank_scored does not bury goal-matching nodes: mmbert scores are typically in
# [0, 1] while _rank_score can reach ~12+, so a raw token count needs this
# multiplier to stay competitive in the top-K selection.
OVERLAP_SCORE_WEIGHT = 3.0


def goal_token_overlap_scores(goal: str, cand_texts: List[str]) -> List[float]:
    """Fallback pre-rank when no scorer is available: goal-token overlap per candidate.

    Each candidate scores the number of lowercase alphanumeric goal tokens that
    also appear in its text (multiplied by ``OVERLAP_SCORE_WEIGHT``), so elements
    sharing words with the goal outrank the rest. Deterministic and side-effect
    free (no scorer subprocess).
    """
    goal_tokens = set(_WORD_RE.findall((goal or "").lower()))
    out: List[float] = []
    for cand in cand_texts:
        cand_tokens = set(_WORD_RE.findall((cand or "").lower()))
        overlap = float(len(goal_tokens & cand_tokens))
        out.append(OVERLAP_SCORE_WEIGHT * overlap if goal_tokens else 0.0)
    return out


def scores_unrankable(scores: Optional[List[float]]) -> bool:
    """True when the ranking signal is unusable (None/empty, non-finite, or all-equal).

    Any non-finite score (NaN/±inf) poisons the spread computation, so the list is
    unrankable. ``max(scores) - min(scores) < 1e-6`` covers all-equal-zero AND
    all-equal-nonzero: with no spread there is nothing to rank, so the caller
    must fall back to the full tree rather than blindly slicing to top-K.
    """
    if not scores:
        return True
    finite = [float(s) for s in scores]
    if any(not math.isfinite(s) for s in finite):
        return True
    return (max(finite) - min(finite)) < 1e-6


def _el_is_dialog(el: Any) -> bool:
    """True when the element's class short-name contains 'dialog' (e.g. AlertDialog),
    or is a standard AlertDialog action button (class short-name 'Button' whose
    resource-id tail is button1/button2/button3)."""
    cls = _el_class_short(el).lower()
    if "dialog" in cls:
        return True
    rid_tail = _el_rid(el).rsplit("/", 1)[-1].strip()
    return cls == "button" and rid_tail in ("button1", "button2", "button3")


def _el_is_rankable_a11y(el: Any) -> bool:
    """True when ``el`` is visible, non-keyboard, and has non-zero bounds (if present)."""
    if not _el_is_visible(el):
        return False
    if _el_is_keyboard(el):
        return False
    bounds = _el_bounds(el)
    if bounds is not None and (bounds[2] <= bounds[0] or bounds[3] <= bounds[1]):
        return False
    return True


def _rank_scored(
    elements: Optional[List[Any]],
    width: int,
    height: int,
    top_k: int,
    element_scores: Optional[List[float]] = None,
) -> List[Tuple[float, int, Any]]:
    """Return ``(score, original_idx, element)`` triples, pinning key nodes first.

    Pre-filters invisible / keyboard / zero-area nodes out entirely (they never
    compete for a top-K slot). The final score is the additive blend
    ``_rank_score(el) + element_scores[idx]``; ``element_scores`` is aligned to
    the ORIGINAL ``elements`` order, so ``idx`` stays the pre-filter index.

    Pinning (deterministic, element-property only): focused / editable / dialog
    nodes are force-included FIRST in original element order, then the remaining
    top-K slots are filled from the ranked (score-desc, idx-asc) list, skipping
    already-pinned nodes. If the pinned count exceeds ``top_k``, the first
    ``top_k`` pinned nodes (in element order) win.
    """
    if not elements or top_k <= 0:
        return []
    scored: List[Tuple[float, int, Any]] = []
    for idx, el in enumerate(elements):
        if not _el_is_rankable_a11y(el):
            continue
        extra = float(element_scores[idx]) if element_scores and idx < len(element_scores) else 0.0
        final = _rank_score(el, width, height) + extra
        scored.append((final, idx, el))
    scored.sort(key=lambda t: (-t[0], t[1]))

    pinned = sorted(
        (t for t in scored
         if _el_is_focused(t[2]) or _el_is_editable(t[2]) or _el_is_dialog(t[2])),
        key=lambda t: t[1],
    )
    pinned_idxs = {t[1] for t in pinned}
    rest = [t for t in scored if t[1] not in pinned_idxs]
    return (pinned + rest)[:top_k]


def rank_a11y_elements(
    elements: Optional[List[Any]],
    width: int,
    height: int,
    top_k: int,
    element_scores: Optional[List[float]] = None,
) -> List[Tuple[float, Any]]:
    """Rank UI ``elements`` by decision relevance and return the top-K.

    Returns ``(score, element)`` pairs. Focused / editable / dialog nodes are
    pinned FIRST (in original element order); the remaining slots are filled by
    descending score, tie-broken by input order. ``K = min(top_k, ranked_count)``
    with no floor: empty input yields an empty list and no padding is ever
    applied. ``top_k <= 0`` returns an empty list (the caller disables compression
    entirely on ``top_k == 0``). Pure: no environment, file, or scorer access —
    ``element_scores`` (when given) is folded in additively per the pinned formula.
    """
    return [(score, el) for score, _idx, el in _rank_scored(
        elements, width, height, top_k, element_scores
    )]


def _format_compressed_a11y_line(el: Any, idx: int, width: int, height: int) -> str:
    text, desc, hint = _el_text_desc_hint(el)
    if text and desc and text != desc:
        label = f"{text} | {desc}"
    else:
        label = text or desc or hint
    if not label:
        # Textless/desc-less icons get a resource-id tail so the VLM can still
        # tell them apart (parity with format_a11y_tree).
        rid_tail = _el_rid(el).rsplit("/", 1)[-1].strip()
        label = f"#{rid_tail}" if rid_tail else _el_class_short(el)
    cls = _el_class_short(el)
    coord_part = ""
    bounds = _el_bounds(el)
    if bounds is not None and width > 0 and height > 0:
        cx = (bounds[0] + bounds[2]) / 2.0
        cy = (bounds[1] + bounds[3]) / 2.0
        nx = max(0, min(HOLO_SCALE_MAX, int(round(cx * HOLO_SCALE_MAX / max(1, width - 1)))))
        ny = max(0, min(HOLO_SCALE_MAX, int(round(cy * HOLO_SCALE_MAX / max(1, height - 1)))))
        coord_part = f" ({nx},{ny})"
    flags: List[str] = []
    if _el_is_checked(el):
        flags.append("checked")
    if _el_is_editable(el):
        flags.append("editable")
    if _el_is_scrollable(el):
        flags.append("scrollable")
    if _el_is_focused(el):
        flags.append("focused")
    ref = _el_ref(el, idx)
    line = f"[{ref}] {label}{coord_part} {cls}"
    if flags:
        line += f" [{'/'.join(flags)}]"
    return line


def format_compressed_a11y(
    elements: Optional[List[Any]],
    width: int,
    height: int,
    top_k: int,
    scores: Optional[List[float]] = None,
) -> str:
    """Format the top-K ranked elements into ``[ref] label (nx,ny) Class [flags]`` lines."""
    ranked = _rank_scored(elements, width, height, top_k, scores)
    lines = [_format_compressed_a11y_line(el, idx, width, height) for _score, idx, el in ranked]
    return "\n".join(lines)


def build_holo_system_prompt(available_apps: Optional[List[str]] = None) -> str:
    """System prompt describing the Holo agent loop, action vocabulary, and conventions."""
    apps = list(dict.fromkeys(available_apps or DEFAULT_AVAILABLE_APPS))
    apps_json = json.dumps(apps, ensure_ascii=False)
    return (
        "You are a GUI agent controlling an Android device. You are given a task and "
        "your history of screenshots and executed actions. Decide the next action to "
        "complete the task.\n\n"
        "Each screenshot is shown inside <observation>...</observation> tags in a user "
        "message. Respond ONLY by calling one of the provided tools.\n\n"
        "## Action Space\n"
        "- click: tap the element at coordinate [x, y]\n"
        "- long_press: press and hold the element at coordinate [x, y]\n"
        "- swipe: drag your finger from start_coordinate to end_coordinate\n"
        "- drag: drag an element from start_coordinate to end_coordinate\n"
        "- type: enter text into the focused field\n"
        "- open: open an app by name\n"
        "- system_button: press a system button (back, home, menu, enter)\n"
        "- wait: wait for the given number of seconds\n"
        "- answer: provide the final answer and end the task\n"
        "- ask_user: ask the user for missing information or confirmation\n"
        "- terminate: end the task with a final status (success or fail)\n\n"
        "Coordinates are normalized integers in the 0-1000 range "
        "([0, 0] top-left to [1000, 1000] bottom-right).\n\n"
        f"Available apps: {apps_json}.\n\n"
        "End the task by calling the `answer` tool with the final text or the "
        "`terminate` tool with a status. Only call `answer` once the requested "
        "result is visible on screen. NEVER call `ask_user` — there is no human "
        "user available to reply; use the exact literal names and values from the "
        "goal, inspect the screen (scroll/open/back as needed), and proceed autonomously."
    )


def _observation(content: str) -> str:
    return "<observation>\n" + content + "\n</observation>"


def _action_to_assistant_tool_call(index: int, action: Any) -> Dict[str, Any]:
    """Render a prior executed action as an assistant tool-call-shaped message."""
    if not isinstance(action, dict):
        action = {"action": str(action)}
    name = str(action.get("action") or "")
    # `status` is stripped below (terminate); terminal actions (answer/terminate)
    # never appear in a prior trajectory, so that strip is correct as-is.
    args = {
        k: v for k, v in action.items()
        if k not in ("action", "stop", "status", "repaired", "warnings")
        and not k.startswith("pixel_")
    }
    # Map normalized action keys back to the Holo tool-schema parameter names so
    # the replayed tool call stays schema-valid.
    if name == "open":
        # Normalized contract stores the app under `text`; the `open` param is `app`.
        args = {"app": args.get("text", "")}
    elif name in ("swipe", "drag") and "direction" in args:
        # swipe/drag schemas accept only start_coordinate/end_coordinate.
        del args["direction"]
    return {
        "role": "assistant",
        # Replayed assistant turns carry empty text content (never None): the action
        # lives in `tool_calls`, and None would crash the client's media expansion.
        "content": "",
        "tool_calls": [{
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }],
    }


def build_holo_messages(
    *,
    goal: str,
    step: int,
    fallback_reason: str = "",
    screen_width: int,
    screen_height: int,
    rotation_degrees: int = 0,
    available_apps: Optional[List[str]] = None,
    trajectory: Optional[List[Any]] = None,
    app_skill_text: str = "",
    a11y_text: str = "",
    prior_actions_text: str = "",
    loop_warning: str = "",
    note: str = "",
    has_screenshot: bool = True,
    focus_hint: str = "",
    post_type_feedback: str = "",
    clipboard_text: str = "",
    previous_failure_reason: str = "",
    launched_apps: Optional[List[str]] = None,
    a11y_diff_text: str = "",
    unchanged_screen: bool = False,
    query: bool = False,
    max_history_images: int = MAX_SCREENSHOTS,
) -> List[Dict[str, Any]]:
    """Build the OpenAI message list for a Holo tool-calling step.

    The current screenshot becomes the final user turn, wrapped in
    ``<observation>`` tags and carrying the ``<__media__>`` placeholder that
    ``HoloOpenAiClient`` expands with the image — unless ``has_screenshot`` is
    ``False``, in which case the final ``<__media__>`` placeholder is omitted so
    the placeholder count stays aligned with the caller's image list. Prior
    trajectory steps are replayed as (user screenshot, assistant tool-call,
    tool-result) triples. ``max_history_images`` is clamped to
    ``1..MAX_SCREENSHOTS`` (default ``MAX_SCREENSHOTS``, i.e. 3) and caps the
    total number of screenshot user turns (current + replayed priors) to that
    value. At the clamped value ``== 1`` no prior step is replayed and only the
    current screenshot turn is emitted.
    """
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": build_holo_system_prompt(available_apps)}
    ]

    ctx: List[str] = []
    ctx.append(f"Goal: {goal}")
    ctx.append(f"Step: {step}")
    if fallback_reason:
        ctx.append(f"Fallback reason: {fallback_reason}")
    ctx.append(f"Screen size: {screen_width}x{screen_height}, rotation: {rotation_degrees} degrees")
    if app_skill_text:
        ctx.append(app_skill_text)
    if a11y_text:
        ctx.append(f"Visible UI elements:\n{a11y_text}")
    if prior_actions_text:
        ctx.append(f"Prior actions:\n{prior_actions_text}")
    if loop_warning:
        ctx.append(loop_warning)
    if note:
        ctx.append(f"Note: {note}")
    if focus_hint:
        ctx.append(f"Focus hint: {focus_hint}")
    if post_type_feedback:
        ctx.append(f"Type feedback: {post_type_feedback}")
    if clipboard_text:
        ctx.append(f"Clipboard: {clipboard_text}")
    if previous_failure_reason:
        ctx.append(f"Previous failure: {previous_failure_reason}")
    if launched_apps:
        ctx.append(f"Launched apps: {', '.join(launched_apps)}")
    if a11y_diff_text:
        ctx.append(f"UI changes:\n{a11y_diff_text}")
    if unchanged_screen:
        ctx.append("Screen unchanged from previous step.")
    if query:
        ctx.append(
            "Query mode: answer the user's question using the screen content; "
            "end with the answer tool."
        )

    # Clamp the history budget to 1..MAX_SCREENSHOTS. The controller pre-clamps
    # and passes `cap` in, but this re-clamps idempotently (defense-in-depth) so
    # direct callers passing N<=1 or N>MAX_SCREENSHOTS stay within budget.
    cap = max(1, min(MAX_SCREENSHOTS, max_history_images))
    # Replay at most (cap - 1) prior steps so the current screenshot keeps the
    # total number of screenshot turns <= cap.
    # Never use a [-(cap-1):] slice: at cap==1 it would evaluate to the full list.
    prior_entries: List[Any] = []
    if trajectory:
        start = max(0, len(trajectory) - (cap - 1))
        prior_entries = list(trajectory)[start:]

    for idx, entry in enumerate(prior_entries):
        if isinstance(entry, (tuple, list)) and len(entry) >= 2:
            _shot_hash, action = entry[0], entry[1]
        else:
            action = entry
        messages.append({"role": "user", "content": _observation("<__media__>")})
        messages.append(_action_to_assistant_tool_call(idx, action))
        # OpenAI/llama-server tool templates require a tool message after every
        # assistant tool_call. Emit a matching {"role": "tool", ...} turn with a
        # plain "ok" result (no <__media__>) so the replayed trajectory stays
        # schema-valid for the --jinja tool template.
        messages.append({
            "role": "tool",
            "tool_call_id": f"call_{idx}",
            "content": "ok",
        })

    media = "<__media__>\n" if has_screenshot else ""
    messages.append({"role": "user", "content": _observation(media + "\n".join(ctx))})
    return messages


# --------------------------------------------------------------------------- #
# Reply parsing
# --------------------------------------------------------------------------- #

_CURLY_QUOTES = str.maketrans({
    "\u201c": '"',  # "
    "\u201d": '"',  # "
    "\u201e": '"',  # "
    "\u2018": "'",  # '
    "\u2019": "'",  # '
    "\u201a": "'",  # '
})
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_UNQUOTED_KEY_RE = re.compile(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:")
_SINGLE_KEY_RE = re.compile(r"([{,]\s*)'([^'\\]+)'\s*:")
_SINGLE_VAL_RE = re.compile(r":\s*'([^'\\]*)'")
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S | re.I)
_STATUS_RE = re.compile(r"""["']?status["']?\s*[:=]\s*["']((?:\\.|[^"'\\])*)["']""")


def _scale_coord(v: Any) -> int:
    """Rescale a Holo [0, 1000] coordinate to the normalized [0, 999] space."""
    # NOTE: this 1000->999 rescale is the MAI-UI action-contract boundary and
    # stays in place on the reply side. The compressed a11y lines above emit
    # 0-1000 (HOLO_SCALE_MAX); only the model's *output* tool coordinates are
    # rescaled back to 0-999 here. Do not mention auto-rescaling in any VLM-facing
    # note — the model is always told it emits 0-1000.
    try:
        fv = float(v)
    except (TypeError, ValueError):
        fv = 0.0
    return max(0, min(SCALE_MAX, int(fv * SCALE_MAX / HOLO_SCALE_MAX)))


def _scale_point(raw: Any, warnings: List[str]) -> List[int]:
    """Rescale a [x, y] coordinate pair, warning when a value was out of range."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("coordinate must be a [x, y] list")
    out = [_scale_coord(raw[0]), _scale_coord(raw[1])]
    for v in (raw[0], raw[1]):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            fv = 0.0
        if fv < 0.0 or fv > HOLO_SCALE_MAX:
            warnings.append(f"clamped out-of-range coordinate {fv} to [0,{SCALE_MAX}]")
    return out


def _infer_direction(start: List[int], end: List[int]) -> str:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if abs(dy) >= abs(dx):
        return "down" if dy >= 0 else "up"
    return "right" if dx >= 0 else "left"


def _map_tool_action(name: str, args: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    """Map a Holo tool call (name + args) to the normalized action dict."""
    kind = (name or "").strip().lower()
    if kind == "answer":
        return {"action": "answer", "text": str(args.get("text", ""))}
    if kind == "ask_user":
        return {"action": "ask_user", "text": str(args.get("text", ""))}
    if kind == "terminate":
        return {"action": "terminate", "status": str(args.get("status") or "success")}
    if kind in ("click", "long_press"):
        return {"action": kind, "coordinate": _scale_point(args.get("coordinate"), warnings)}
    if kind in ("swipe", "drag"):
        start = _scale_point(args.get("start_coordinate"), warnings)
        end = _scale_point(args.get("end_coordinate"), warnings)
        action: Dict[str, Any] = {
            "action": kind, "start_coordinate": start, "end_coordinate": end,
        }
        if kind == "swipe":
            action["direction"] = _infer_direction(start, end)
        return action
    if kind == "type":
        return {"action": "type", "text": str(args.get("text", ""))}
    if kind == "open":
        # The tool parameter is `app`; the normalized contract stores it under `text`.
        app = args.get("app") or args.get("text") or ""
        return {"action": "open", "text": str(app)}
    if kind == "system_button":
        return {"action": "system_button", "button": str(args.get("button", ""))}
    if kind == "wait":
        try:
            seconds = float(args.get("seconds", 1))
        except (TypeError, ValueError):
            seconds = 1.0
        return {"action": "wait", "seconds": seconds}
    warnings.append(f"unknown Holo tool {name!r}; terminated")
    return {"action": "terminate", "status": "fail"}


def _extract_tool_call(tc: Any) -> Tuple[str, Dict[str, Any]]:
    """Normalize a single OpenAI tool-call entry to (name, args)."""
    if not isinstance(tc, dict):
        return "", {}
    name = str(tc.get("name") or "")
    arguments = tc.get("arguments", "{}")
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except Exception:
            args = {}
    elif isinstance(arguments, dict):
        args = arguments
    else:
        args = {}
    if not isinstance(args, dict):
        args = {}
    return name, args


def _extract_json_payload(text: str) -> Optional[str]:
    """Extract the first balanced ``{...}`` JSON object from tool-call-ish text."""
    t = text.strip()
    m = _TOOL_CALL_TAG_RE.search(t)
    if m:
        t = m.group(1).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    start = t.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return t[start:i + 1]
    return None


def _repair_json(payload: str) -> Any:
    """Parse JSON with the same lightweight repairs as the MAI-UI parser."""
    p = payload.strip().translate(_CURLY_QUOTES)
    try:
        return json.loads(p)
    except Exception:
        pass
    cand = p
    if cand.count("{") > cand.count("}"):
        cand += "}" * (cand.count("{") - cand.count("}"))
    cand = (
        cand.replace(": True", ": true")
        .replace(": False", ": false")
        .replace(": None", ": null")
    )
    cand = _SINGLE_KEY_RE.sub(r'\1"\2":', cand)
    cand = _SINGLE_VAL_RE.sub(r': "\1"', cand)
    cand = _UNQUOTED_KEY_RE.sub(r'\1"\2":', cand)
    cand = _TRAILING_COMMA_RE.sub(r"\1", cand)
    try:
        return json.loads(cand)
    except Exception:
        return None


def _fallback_parse_text(text: str, warnings: List[str]) -> Tuple[str, Dict[str, Any]]:
    """Attempt to recover a tool call from plain text; (name, args) or ("", {})."""
    payload = _extract_json_payload(text)
    if payload is None:
        return "", {}
    obj = _repair_json(payload)
    if not isinstance(obj, dict):
        return "", {}
    name = str(obj.get("name") or "")
    args: Any = obj.get("arguments", obj)
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = obj
    if not isinstance(args, dict):
        args = obj if isinstance(obj, dict) else {}
    if not name:
        name = str(args.get("action") or obj.get("action") or "")
    if name:
        warnings.append("recovered tool call from plain-text fallback")
    return name, args


def parse_holo_reply(completion: Any) -> Dict[str, Any]:
    """Parse a ``HoloCompletion`` (or duck-typed object) into the normalized reply.

    Returns exactly ``{"thinking", "action", "repaired", "warnings"}``, matching the
    ``parse_mai_ui_output`` 4-key shape. ``answer`` and ``terminate`` are ordinary
    actions with no ``stop`` flag anywhere in the reply; halt-vs-continue semantics
    are decided downstream by the controller, not encoded here. Never raises for
    empty input: an empty/indecipherable reply becomes a ``terminate`` action.
    """
    thinking = str(getattr(completion, "reasoning", None) or "")
    tool_calls = getattr(completion, "tool_calls", None) or []
    text = str(getattr(completion, "text", None) or "")

    warnings: List[str] = []
    repaired = False

    if tool_calls:
        name, args = _extract_tool_call(tool_calls[0])
        if name:
            before = len(warnings)
            try:
                action = _map_tool_action(name, args, warnings)
            except ValueError as exc:
                warnings.append(str(exc))
                action = {"action": "terminate", "status": "fail"}
            # A warning during mapping (e.g. out-of-range coordinate clamped) is a repair.
            if len(warnings) > before:
                repaired = True
        else:
            warnings.append("empty tool call; terminated")
            action = {"action": "terminate", "status": "fail"}
            repaired = True
    else:
        name, args = _fallback_parse_text(text, warnings)
        if name:
            repaired = True
            try:
                action = _map_tool_action(name, args, warnings)
            except ValueError as exc:
                warnings.append(str(exc))
                action = {"action": "terminate", "status": "fail"}
        else:
            m = _STATUS_RE.search(text)
            status = m.group(1) if m else "fail"
            warnings.append("no tool call; terminated")
            action = {"action": "terminate", "status": status}
            repaired = True

    return {
        "thinking": thinking,
        "action": action,
        "repaired": repaired,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Controller
# --------------------------------------------------------------------------- #

class HoloFallbackController(MaiUiFallbackController):
    """Holo3.1-4B tool-calling backend wired onto the MAI-UI fallback controller.

    Reuses ``MaiUiFallbackController.decide``/``answer_query`` end-to-end — stop,
    guard, confirmation, loop-detection, trajectory tracking, and coordinate
    mapping are all unchanged — and only swaps the three backend-neutral hooks
    introduced in the base class:

    - ``_build_decision_messages``: ``build_holo_messages`` + the aligned
      screenshot list (Holo's ``<__media__>`` placeholders are consumed from
      ``images`` in the same order the base controller builds them).
    - ``_invoke_vlm``: ``vlm_client.complete_tools(..., tool_choice="required")``.
    - ``_parse_vlm_reply``: ``parse_holo_reply``.

    The normalized action contract and the 4-key reply shape are identical to
    the MAI-UI backend, so the downstream executor is unchanged.
    """

    def __init__(
        self,
        vlm_client: Any,
        config: Optional[MaiUiConfig] = None,
        telemetry: Optional[Any] = None,
        confirmation_hook: Optional[Callable[[Dict[str, Any], str], bool]] = None,
        allow_ask_user: bool = True,
    ) -> None:
        super().__init__(
            vlm_client,
            config=config,
            telemetry=telemetry,
            confirmation_hook=confirmation_hook,
        )
        self.allow_ask_user = bool(allow_ask_user)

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
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Build Holo messages + an aligned screenshot list for one decision step.

        Only prior trajectory steps that still carry a screenshot are replayed so
        the number of ``<__media__>`` placeholders emitted by
        ``build_holo_messages`` matches the length of the returned ``images`` list
        exactly (``HoloOpenAiClient`` expands them in order).

        Action turns (``query=False``) compress ``elements`` to the top-K ranked
        a11y nodes (ordered by the additive ``_rank_score + element_scores``
        blend) and append the coordinate note; query turns and sparse screens
        (``<= DEFAULT_HOLO_COMPRESS_MIN_NODES`` rankable nodes) keep the full
        ``screen_text`` unchanged. When ``element_scores`` is ``None``/unrankable
        (all-equal) the full tree is kept instead of a blind top-K slice.
        """
        top_k = holo_top_k()
        rankable_count = (
            sum(1 for el in elements if _el_is_rankable_a11y(el))
            if elements is not None
            else 0
        )
        compress = bool(
            self.config.a11y_in_vlm
            and elements is not None
            and not query
            and top_k > 0
            and rankable_count > DEFAULT_HOLO_COMPRESS_MIN_NODES
        )
        if compress and not scores_unrankable(element_scores):
            effective_screen_text = format_compressed_a11y(
                elements, screen_width, screen_height, top_k, element_scores
            )
            effective_note = (
                f"{note}\n{COMPRESSED_COORD_NOTE}" if note else COMPRESSED_COORD_NOTE
            )
        else:
            effective_screen_text = screen_text
            effective_note = note

        prior = [
            item for item in self.trajectory if item.screenshot_b64
        ]
        cap = max(1, min(MAX_SCREENSHOTS, self.config.max_history_images))
        start = max(0, len(prior) - (cap - 1))
        prior = prior[start:]
        messages = build_holo_messages(
            goal=goal,
            step=step,
            fallback_reason=fallback_reason,
            screen_width=screen_width,
            screen_height=screen_height,
            rotation_degrees=rotation_degrees,
            available_apps=available_apps,
            trajectory=[item.action for item in prior],
            app_skill_text=app_skill_text,
            a11y_text=effective_screen_text,
            prior_actions_text=prior_actions_text,
            loop_warning=early_loop_warning,
            note=effective_note,
            has_screenshot=bool(current_b64),
            focus_hint=focus_hint,
            post_type_feedback=post_type_feedback,
            clipboard_text=clipboard_text,
            previous_failure_reason=previous_failure_reason,
            launched_apps=launched_apps,
            a11y_diff_text=a11y_diff_text,
            unchanged_screen=unchanged_screen,
            query=query,
            max_history_images=cap,
        )
        images = [item.screenshot_b64 for item in prior]
        if current_b64:
            images.append(current_b64)
        return messages, images

    def _invoke_vlm(
        self,
        messages: List[Dict[str, Any]],
        images: List[str],
        temperature: float,
        max_tokens: int,
    ) -> Any:
        tools = (
            HOLO_TOOLS
            if getattr(self, "allow_ask_user", True)
            else [t for t in HOLO_TOOLS if (t.get("function") or {}).get("name") != "ask_user"]
        )
        return self.vlm_client.complete_tools(
            messages=messages,
            images_b64=images,
            tools=tools,
            tool_choice="required",
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=self.config.top_p,
            top_k=self.config.top_k,
        )

    def _invoke_vlm_qa(
        self,
        messages: List[Dict[str, Any]],
        images: List[str],
        temperature: float,
        max_tokens: int,
    ) -> Any:
        """QA path: plain ``complete()``, never ``complete_tools()``.

        ``answer_query`` already built the plain-text QA messages (QA system
        prompt + ``<__media__>`` user turn) and the aligned screenshot list; they
        are forwarded straight to the text-completion endpoint so
        ``completion.text`` carries the answer (a tool-calling reply would leave
        ``completion.text`` empty).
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
        return parse_holo_reply(completion)
