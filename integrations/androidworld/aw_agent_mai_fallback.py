"""AndroidWorld agent extending HopaAWAgentP6 with 4-bit MAI-UI-2B fallback
and unified JSONL runtime telemetry across all models (`mmbert` + `MAI-UI-2B`).
"""
from __future__ import annotations

import inspect
import io
import json
import os
import re
import sys
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import answer_forward
import aw_agent_p6 as p6
import form_guard
import generic_guards
import goal_rules
import hopa_rpc
import mai_ui_fallback
import p4_set_toggle
import picker_rule
import query_goal
import skill_v0
import skill_v1
import slider_rule
try:
    import app_skills
except Exception:
    app_skills = None  # type: ignore
from mai_ui_client import MaiUiCompletion, MaiUiOpenAiClient, MaiUiServerClient
from holo_client import HoloConfig, HoloOpenAiClient, apply_holo_settings
from holo_fallback import (
    HoloFallbackController,
    candidate_node_text,
    goal_token_overlap_scores,
    holo_top_k,
    resolve_vlm_backend,
)
from mai_ui_fallback import (
    MaiUiConfig,
    MaiUiFallbackController,
    format_a11y_tree,
    format_prior_actions,
    select_type_target_ref,
)
from param_extractor import (
    ParamExtractor,
    _REL_DATE_RE,
    _WEEKDAY_MAP,
    is_value_used,
    resolve_relative_date_iso,
)
from runtime_logger import ModelRuntimeLogger, TimedScorer


def apply_holo_config(mai_config: MaiUiConfig, holo_config: HoloConfig) -> None:
    """Copy Holo3.1-4B runtime settings onto an env-seeded ``MaiUiConfig``.

    The Holo backend reuses the MAI-UI controller/telemetry/ParamExtractor shape,
    so only the Holo-specific fields are copied (delegating to
    ``holo_client.apply_holo_settings``). Every other ``MaiUiConfig`` field
    (top_p, top_k, pixel limits, history images, thresholds, ...) is seeded by
    ``MaiUiConfig.from_env()`` and left untouched so the mai_ui runtime behavior
    stays intact.
    """
    apply_holo_settings(mai_config, holo_config)


_TAP_ACTION_TYPES = frozenset(("click", "tap", "double_tap", "long_press"))


def _is_ping_pong_sigs(sigs: Any) -> bool:
    """True when the latest 4 screen signatures alternate A -> B -> A -> B."""
    return (
        bool(sigs)
        and len(sigs) >= 4
        and sigs[-4] == sigs[-2]
        and sigs[-3] == sigs[-1]
        and sigs[-1] != sigs[-2]
    )


def _is_ping_pong_taps(tap_trace: Any) -> bool:
    """True when the latest 4 actions are non-numeric taps alternating A -> B -> A -> B."""
    if not tap_trace or len(tap_trace) < 4:
        return False
    tail = tap_trace[-4:]
    if any(kind not in _TAP_ACTION_TYPES or not lbl or lbl.isdigit() for kind, lbl in tail):
        return False
    labels = [lbl for _, lbl in tail]
    return labels[0] == labels[2] and labels[1] == labels[3] and labels[0] != labels[1]


def _is_repeated_noop_tap(tap_trace: Any, sigs: Any) -> bool:
    """True when the same non-numeric control is tapped repeatedly without progress."""
    if not tap_trace:
        return False
    if len(tap_trace) >= 2:
        t2 = tap_trace[-2:]
        if (
            all(kind in _TAP_ACTION_TYPES and lbl and not lbl.isdigit() for kind, lbl in t2)
            and t2[0][1] == t2[1][1]
            and bool(sigs)
            and len(sigs) >= 2
            and sigs[-1] == sigs[-2]
        ):
            return True
    if len(tap_trace) >= 3:
        t3 = tap_trace[-3:]
        if (
            all(kind in _TAP_ACTION_TYPES and lbl and not lbl.isdigit() for kind, lbl in t3)
            and t3[0][1] == t3[1][1] == t3[2][1]
        ):
            return True
    return False


def _read_device_clipboard(env: Any) -> str:
    """Safely read device clipboard via `adb_utils` without crashing when unavailable."""
    ctrl = getattr(env, "controller", None)
    if ctrl is None:
        return ""
    try:
        from android_world.env import adb_utils  # type: ignore

        val = adb_utils.get_clipboard_contents(ctrl)
        if isinstance(val, str):
            val = val.strip()
            if val and val != "~~~RESET~~~":
                return val
    except Exception:
        pass
    return ""


def _read_device_date(env: Any) -> dict[str, str]:
    """Safely read device calendar date (`YYYY-MM-DD`, weekday) via `adb_utils`."""
    ctrl = getattr(env, "controller", None)
    if ctrl is None:
        return {}
    try:
        from android_world.env import adb_utils  # type: ignore

        resp = adb_utils.issue_generic_request(["shell", "date", "+%Y-%m-%d_%A"], ctrl)
        raw = getattr(getattr(resp, "generic", None), "output", b"")
        text = raw.decode("utf-8", errors="ignore").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
        m = re.search(r"(\d{4}-\d{2}-\d{2})_([A-Za-z]+)", text)
        if m:
            return {"current_date": m.group(1), "current_weekday": m.group(2)}
    except Exception:
        pass
    return {}


def _el_bbox_tuple(el: Any) -> Optional[tuple[int, int, int, int]]:
    if isinstance(el, dict):
        b = el.get("bounds")
        if isinstance(b, (list, tuple)) and len(b) == 4:
            return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        return None
    b = getattr(el, "bbox_pixels", None)
    if b is not None:
        return (int(b.x_min), int(b.y_min), int(b.x_max), int(b.y_max))
    return None


def _find_typed_element(els: Any, type_info: dict) -> Any:
    """Locate the target EditText in freshly observed `els` for post-type readback."""
    if not els:
        return None
    editable_els = []
    for idx, el in enumerate(els):
        is_ed = bool(el.get("editable", False)) if isinstance(el, dict) else bool(getattr(el, "is_editable", False))
        is_vis = (el.get("visible", True) is not False) if isinstance(el, dict) else (getattr(el, "is_visible", True) is not False)
        if is_ed and is_vis:
            editable_els.append((idx, el))
    if not editable_els:
        return None
    rid = (type_info.get("rid") or "").strip()
    if rid:
        rid_hits = [
            (idx, el) for idx, el in editable_els
            if ((el.get("resource_id") or el.get("rid") or "") if isinstance(el, dict) else (getattr(el, "resource_id", None) or "")) == rid
        ]
        if len(rid_hits) == 1:
            return rid_hits[0][1]
        if rid_hits:
            editable_els = rid_hits
    bbox = type_info.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        tcx = (int(bbox[0]) + int(bbox[2])) / 2.0
        tcy = (int(bbox[1]) + int(bbox[3])) / 2.0
        hits = []
        for _idx, el in editable_els:
            eb = _el_bbox_tuple(el)
            if eb is not None and eb[0] <= tcx <= eb[2] and eb[1] <= tcy <= eb[3]:
                area = max(1, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                hits.append((area, el))
        if hits:
            hits.sort(key=lambda t: t[0])
            return hits[0][1]
    ref = type_info.get("ref")
    if isinstance(ref, str) and ref.startswith("i") and ref[1:].isdigit():
        r_idx = int(ref[1:])
        for idx, el in editable_els:
            if idx == r_idx:
                return el
    if len(editable_els) == 1:
        return editable_els[0][1]
    focused = [
        el for _idx, el in editable_els
        if (bool(el.get("focused", False)) if isinstance(el, dict) else bool(getattr(el, "is_focused", False)))
    ]
    return focused[0] if len(focused) == 1 else None


def _is_point_in_focused_empty_editable(els: Any, xy: tuple[int, int]) -> bool:
    if not els:
        return False
    px, py = xy
    for el in els:
        is_ed = bool(el.get("editable", False)) if isinstance(el, dict) else bool(getattr(el, "is_editable", False))
        is_foc = bool(el.get("focused", False)) if isinstance(el, dict) else bool(getattr(el, "is_focused", False))
        is_vis = (el.get("visible", True) is not False) if isinstance(el, dict) else (getattr(el, "is_visible", True) is not False)
        txt = (el.get("text") if isinstance(el, dict) else getattr(el, "text", None)) or ""
        if not (is_ed and is_foc and is_vis and not str(txt).strip()):
            continue
        eb = _el_bbox_tuple(el)
        if eb is not None and eb[0] <= px <= eb[2] and eb[1] <= py <= eb[3]:
            return True
    return False


class AWDeviceWithScreenshot(p6.p5.p4.AWDeviceP4):
    """AWDevice that also retains the latest screenshot bytes for VLM fallback.

    Extends AWDeviceP4 (not the base AWDevice) so `last_forest` is populated,
    which the mmbert ranker's p4 guard requires (fail-closed otherwise)."""

    def _snap_tap_fn(self, elements: Any, pixel_coordinate: Any) -> Any:
        fn = getattr(mai_ui_fallback, "snap_point_to_element", None)
        if not callable(fn):
            return None
        w, h = getattr(self, "screen", (None, None)) or (None, None)
        try:
            params = inspect.signature(fn).parameters
            if "screen_width" in params and "screen_height" in params and w and h:
                return fn(elements, pixel_coordinate, screen_width=int(w), screen_height=int(h))
        except Exception:
            pass
        return fn(elements, pixel_coordinate)

    def observe(self):
        self._last_png_bytes = None  # invalidate the lazy cache for the new frame
        self._pending_vlm_type_coord = None
        self._pending_vlm_tap_xy = None
        obs = super().observe()
        return obs

    def type(self, text, ref):
        vlm_coord = getattr(self, "_pending_vlm_type_coord", None)
        self._pending_vlm_type_coord = None
        self._pending_vlm_tap_xy = None
        if ref is None:
            ref = select_type_target_ref(getattr(self, "els", None), pixel_coordinate=vlm_coord)
            if ref is None and vlm_coord is not None and len(vlm_coord) == 2:
                self._pending_vlm_tap_xy = (int(vlm_coord[0]), int(vlm_coord[1]))
        try:
            return super().type(text, ref)
        finally:
            self._pending_vlm_tap_xy = None

    def screenshot(self) -> Optional[bytes]:
        # Encode lazily, so mmbert-only steps never pay the PNG cost (the VLM path
        # decodes + resizes + re-encodes it anyway).
        if getattr(self, "_last_png_bytes", None) is None and getattr(self, "last_pixels", None) is not None:
            try:
                from PIL import Image  # type: ignore

                buf = io.BytesIO()
                Image.fromarray(self.last_pixels).save(buf, format="PNG")
                self._last_png_bytes = buf.getvalue()
            except Exception:
                self._last_png_bytes = None
        return getattr(self, "_last_png_bytes", None)


class _MockMaiUiVlm:
    """Fallback VLM used when `vlm_only` is set but no real MAI-UI-2B weights
    or `mai_ui_server` are configured. It only proves the fallback routing fires;
    it does not look at the screenshot or act on the task."""

    def complete(self, messages, images_b64, max_tokens=384, temperature=0.0, top_p=0.8, top_k=20):
        return MaiUiCompletion(
            text='<thinking>Mock MAI-UI-2B: no weights configured.</thinking>'
                 '<tool_call>{"name":"mobile_use","arguments":'
                 '{"action":"answer","text":"Mock VLM response (no MAI-UI-2B weights loaded)."}}</tool_call>',
        )


class HopaAWAgentWithMaiFallback(p6.HopaAWAgentP6):
    """Runs `mmbert` / `sef1` scorer as primary, falling back to MAI-UI-2B VLM."""

    def __init__(
        self,
        env: Any,
        bin_path: str,
        server: Optional[str] = None,
        gguf: Optional[str] = None,
        max_steps: int = 15,
        mai_ui_config: Optional[MaiUiConfig] = None,
        telemetry_logger: Optional[ModelRuntimeLogger] = None,
        vlm_client: Optional[Any] = None,
        confirmation_hook: Optional[Any] = None,
        vlm_only: bool = False,
        allow_mock_vlm: bool = False,
        auto_approve: bool = False,
    ) -> None:
        super().__init__(
            env, bin_path,
            None if vlm_only else server,
            None if vlm_only else gguf,
            max_steps=max_steps,
        )
        self.auto_approve = bool(auto_approve)
        self.vlm_only = vlm_only
        backend = resolve_vlm_backend()

        if backend == "holo":
            holo_config = HoloConfig.from_env()
            # The controller shares the MaiUiConfig shape; start from the MAI-UI
            # env-driven config (pixel budgets, a11y flag, redaction, history images)
            # so the Holo branch honors those runtime knobs, then copy the Holo
            # runtime settings on top so telemetry and ParamExtractor report the
            # right identifiers and Holo's temperature/max_tokens/context flow
            # through (instead of being silently ignored in favor of the MAI-UI
            # defaults).
            self.mai_config = MaiUiConfig.from_env()
            apply_holo_config(self.mai_config, holo_config)
            self.mai_config.max_steps = int(self.max_steps)
            if vlm_client is None:
                vlm_client = HoloOpenAiClient(
                    holo_config.openai_base_url,
                    model_name=holo_config.model_name,
                    timeout_s=holo_config.timeout_s,
                )
        else:
            self.mai_config = mai_ui_config or MaiUiConfig.from_env()
            self.mai_config.max_steps = int(self.max_steps)
            if vlm_client is None:
                if self.mai_config.openai_base_url:
                    vlm_client = MaiUiOpenAiClient(
                        self.mai_config.openai_base_url,
                        model_name=self.mai_config.model_name,
                    )
                elif self.mai_config.server_bin and self.mai_config.llm_gguf_path and self.mai_config.mmproj_gguf_path:
                    vlm_client = MaiUiServerClient(
                        server_bin=self.mai_config.server_bin,
                        llm_gguf_path=self.mai_config.llm_gguf_path,
                        mmproj_gguf_path=self.mai_config.mmproj_gguf_path,
                        threads=self.mai_config.threads,
                        context_size=self.mai_config.context_size,
                        gpu_layers=self.mai_config.gpu_layers,
                        preload=self.mai_config.preload,
                    )
        self.telemetry_logger = telemetry_logger or ModelRuntimeLogger(
            log_path=os.environ.get("HOPA_TELEMETRY_LOG") or None,
            redact_sensitive=self.mai_config.redact_logs,
        )
        self.scorer = TimedScorer(self.scorer, self.telemetry_logger) if self.scorer is not None else None
        if vlm_client is None and vlm_only:
            if not allow_mock_vlm:
                raise RuntimeError(
                    "--vlm-only requires a real MAI-UI-2B (set HOPA_MAI_UI_SERVER + "
                    "HOPA_MAI_UI_LLM_GGUF + HOPA_MAI_UI_MMPROJ_GGUF) or pass --allow-mock-vlm"
                )
            vlm_client = _MockMaiUiVlm()
        self.vlm_client = vlm_client
        if confirmation_hook is None and auto_approve:
            # benchmark mode: auto-approve destructive/commit actions; ask_user still
            # stops because no human input is available.
            confirmation_hook = lambda action, reason: reason != "ask_user"
        controller_cls = HoloFallbackController if backend == "holo" else MaiUiFallbackController
        ctrl_kwargs: dict[str, Any] = dict(
            vlm_client=vlm_client,
            config=self.mai_config,
            telemetry=self.telemetry_logger,
            confirmation_hook=confirmation_hook,
        )
        if backend == "holo":
            ctrl_kwargs["allow_ask_user"] = not auto_approve
        self.vlm_controller = controller_cls(**ctrl_kwargs) if vlm_client is not None else None
        self.param_extractor = (
            ParamExtractor(
                llm_client=vlm_client,
                telemetry_logger=self.telemetry_logger,
                model_name=self.mai_config.model_name,
                quantization=self.mai_config.quantization,
                max_tokens=384,
            )
            if vlm_client is not None and not isinstance(vlm_client, _MockMaiUiVlm)
            else None
        )
        self._extracted_params = None
        self.allow_commit = True
        self._clipboard_text = ""
        self._clipboard_loaded = False
        self._device_date_hints = {}
        self._device_date_loaded = False
        self._picker_session = picker_rule.TimePickerSession()
        self._date_picker_session = picker_rule.DatePickerSession()
        self._date_picker_session = picker_rule.DatePickerSession()
        self._tap_trace: list[tuple[str, str]] = []
        self._tap_trace_prior_len = 0
        self._last_step_was_vlm = False
        self._vlm_sticky = False
        self._vlm_sticky_reason = "unresolved_action"
        self._active_skill = None
        self._multi_queue = None
        self._query_buffer = generic_guards.QueryObservationBuffer()

    _CONTENT_SLOT_KEYS = frozenset({
        "body", "message", "content", "note", "notes", "text",
        "note_text", "note_body", "body_text", "message_body", "sms_body",
        "clipboard_content",
    })
    _DIALOG_OK_OR_CREATE_RE = re.compile(r"^(ok|confirm|add|create)\b", re.I)
    _GOAL_TRAILING_BODY_RE = re.compile(
        r"\bwith\s+(?:the\s+)?(?:following\s+)?(?:text|body|content|message|note)\s*[:\-]\s*(.+?)\s*$",
        re.I,
    )
    _PREPEND_HEADER_GOAL_RE = re.compile(r"\b(?:header|prepend|top|beginning)\b", re.I)
    _EXPLICIT_PHONE_LABEL_RE = re.compile(
        r"\b(?:label|type)\s+(?:as|to|is|=|:)?\s*(home|work|main|fax|other)\b|\b(home|work)\s+(?:phone|number)\b",
        re.I,
    )

    def set_max_steps(self, n: int) -> None:
        super().set_max_steps(n)
        if getattr(self, "mai_config", None) is not None:
            self.mai_config.max_steps = int(self.max_steps)

    @staticmethod
    def _sticky_vlm_mode() -> str:
        """Sticky-VLM latch mode: 'always' | 'trigger' | 'off'.

        trigger (default, "0"): latch only after a *structural* fallback (stuck/ping-pong
        via unresolved_action, or low_confidence on a non-form control screen), and let
        mmbert/form_guard resume after a transient form handoff (low_confidence on a
        screen with an editable field). This fixes mmbert hijacking the VLM mid-task on
        control-heavy apps (ClockStopWatchRunning) without regressing SMS/form flows."""
        raw = os.environ.get("HOPA_MAI_UI_STICKY_VLM", "0").strip().lower()
        if raw in ("1", "true", "yes", "on", "always"):
            return "always"
        if raw in ("never", "off", "none", "disable"):
            return "off"
        return "trigger"

    def _should_latch_sticky(self, req) -> bool:
        mode = self._sticky_vlm_mode()
        if mode == "off":
            return False
        if mode == "always":
            return True
        reason = (req.get("reason") or "").strip()
        if reason == "unresolved_action":
            return True  # stuck / ping-pong / empty-tree: mmbert has nothing to contribute
        if reason in ("low_confidence", "low_margin"):
            # Latch only on a non-form control screen (no real form editable field):
            # ignore unrelated search bars, date/time picker inputs, and dropdown/spinner
            # fields so mmbert does not hijack navigation/delete/draft flows.
            goal = req.get("goal", "")
            els = getattr(self.dev, "els", None) or ()
            from aw_policy_p3 import _PICKER_RID_RE
            is_dd_fn = getattr(form_guard, "is_dropdown_field", None)
            has_form_editable = any(
                getattr(e, "is_editable", False)
                and not form_guard.is_unrelated_search_field(goal, e)
                and not form_guard.is_picker_input(e)
                and not _PICKER_RID_RE.search(getattr(e, "resource_id", None) or "")
                and not (callable(is_dd_fn) and is_dd_fn(e))
                for e in els
            )
            return not has_form_editable
        return False

    def _resolve_active_skill(self, goal: str, req: Optional[dict] = None) -> Any:
        mod = app_skills
        if mod is None:
            self._active_skill = None
            return None
        enabled_fn = getattr(mod, "is_enabled", None)
        if callable(enabled_fn) and not enabled_fn():
            self._active_skill = None
            return None
        resolve_fn = getattr(mod, "resolve_skill", None)
        if not callable(resolve_fn):
            return None
        fg = ""
        dev = getattr(self, "dev", None)
        fg_fn = getattr(dev, "foreground", None) if dev is not None else None
        if callable(fg_fn):
            try:
                fg = fg_fn() or ""
            except Exception:
                fg = ""
        if not fg and req:
            fg = str(req.get("app") or "")
        app_hint = getattr(self, "app", None)
        try:
            skill = resolve_fn(goal=goal, foreground_pkg=fg, app_hint=app_hint)
        except Exception:
            skill = None
        if skill is not None:
            self._active_skill = skill
        return skill

    def _active_skill_card_text(self, goal: str, req: Optional[dict] = None) -> str:
        skill = self._resolve_active_skill(goal, req=req) or getattr(self, "_active_skill", None)
        if skill is None or app_skills is None:
            return ""
        fmt_fn = getattr(app_skills, "format_skill_card", None)
        if callable(fmt_fn):
            return fmt_fn(skill) or ""
        card = getattr(skill, "card_text", "") or ""
        return f"App guide ({getattr(skill, 'name', '')}): {card}" if card else ""

    @staticmethod
    def _skill_v0_owns_flow(goal: str, v0_dec: Optional[dict] = None) -> bool:
        if v0_dec:
            return v0_dec.get("status") == "active"
        seq = p4_set_toggle.parse_goal_sequence(goal or "")
        targets = [s.get("target") for s in (seq.get("subgoals") or ())]
        return (
            seq.get("status") == "ok"
            and not seq.get("has_non_toggle")
            and bool(targets)
            and all(t in skill_v0.LANDMARKS for t in targets)
        )

    def _slider_owns_flow(self, goal: str) -> bool:
        if getattr(self.dev, "slider_target", None) is not None:
            return True
        if slider_rule.parse_target(goal or "") is None:
            return False
        return any(
            slider_rule.is_slider(getattr(e, "class_name", None))
            for e in (getattr(self.dev, "els", None) or ())
        )

    @staticmethod
    def _form_guard_has_pending_fill(fg: Optional[dict] = None) -> bool:
        return bool((fg or {}).get("promote"))

    def _sync_tap_trace(self) -> list[tuple[str, str]]:
        if not hasattr(self, "_tap_trace"):
            self._tap_trace = []
            self._tap_trace_prior_len = 0
            self._last_step_was_vlm = False
        prior = getattr(self.dev, "prior", None) or []
        prev_len = self._tap_trace_prior_len
        if len(prior) < prev_len:
            self._tap_trace = []
            prev_len = 0
        if len(prior) > prev_len:
            last_tap = (getattr(self.dev, "last_tap", None) or "").strip().lower()
            prior_labels = getattr(self.dev, "prior_labels", None) or {}
            vlm_step = getattr(self, "_last_step_was_vlm", False)
            self._last_step_was_vlm = False
            for idx in range(prev_len, len(prior)):
                act = prior[idx]
                if not isinstance(act, dict):
                    self._tap_trace.append(("", ""))
                    continue
                kind = str(act.get("action_type") or act.get("action") or "")
                side_lbl = prior_labels.get(idx) if isinstance(prior_labels, dict) else ""
                lbl = str(act.get("label") or side_lbl or "").strip().lower()
                if not lbl and idx == len(prior) - 1 and not vlm_step and kind in _TAP_ACTION_TYPES:
                    lbl = last_tap
                self._tap_trace.append((kind, lbl))
            self._tap_trace_prior_len = len(prior)
        else:
            self._last_step_was_vlm = False
        return self._tap_trace

    def _ensure_clipboard(self, goal: str) -> str:
        if "clipboard" not in (goal or "").lower():
            return ""
        if not getattr(self, "_clipboard_loaded", False):
            self._clipboard_text = _read_device_clipboard(getattr(self, "env", None))
            self._clipboard_loaded = True
        return getattr(self, "_clipboard_text", "") or ""

    def _ensure_device_date_hints(self, goal: str) -> dict[str, str]:
        if not goal:
            return {}
        needs_date = bool(_REL_DATE_RE.search(goal)) or (
            query_goal.is_query_goal(goal)
            and bool(re.search(
                r"\b(?:today|tomorrow|yesterday|next|this|week|month|year|date|when|due|"
                r"mon(?:day)?|tues?(?:day)?|wed(?:nesday)?|thurs?(?:day)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?|"
                r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
                r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
                goal,
                re.I,
            ))
        )
        if not needs_date:
            return {}
        if not getattr(self, "_device_date_loaded", False):
            self._device_date_hints = _read_device_date(getattr(self, "env", None))
            self._device_date_loaded = True
        return dict(getattr(self, "_device_date_hints", None) or {})

    def _plan_picker_action(self) -> Optional[dict]:
        els = getattr(self.dev, "els", None)
        extracted = getattr(self, "_extracted_params", None)
        screen = tuple(getattr(self.dev, "screen", (1080, 2400)) or (1080, 2400))
        screen_pair = (int(screen[0]), int(screen[1]))
        session = getattr(self, "_picker_session", None)
        if session is not None:
            rep = session.plan_next_action(
                els,
                extracted,
                screen=screen_pair,
                last_tap_label=str(getattr(self.dev, "last_tap", None) or ""),
                last_tap_rid=str(getattr(self.dev, "last_tap_rid", None) or ""),
            )
            if rep is not None:
                return rep
        dsession = getattr(self, "_date_picker_session", None)
        if dsession is not None:
            return dsession.plan_next_action(
                els,
                extracted,
                screen=screen_pair,
            )
        return None

    @staticmethod
    def _derived_end_time_hint(
        extracted_params: Optional[dict],
        visible_blob: str,
        picker_open: bool = False,
    ) -> str:
        """Emit a generic start+duration -> end_time reminder when end time isn't visible yet."""
        targets = picker_rule.resolve_target_times(extracted_params)
        if not targets or not targets["end_24"]:
            return ""
        start_24 = targets["start_24"]
        end_24 = targets["end_24"]
        dur_mins = targets["duration_mins"]
        sh, sm = (int(p) for p in start_24.split(":"))
        eh, em = (int(p) for p in end_24.split(":"))
        start_12 = f"{sh % 12 or 12}:{sm:02d}"
        end_12 = f"{eh % 12 or 12}:{em:02d}"
        blob = (visible_blob or "").lower()
        start_vis = start_24 in blob or bool(re.search(rf"\b{re.escape(start_12)}\b", blob))
        end_vis = end_24 in blob or bool(re.search(rf"\b{re.escape(end_12)}\b", blob))
        if end_vis:
            return ""
        if picker_open:
            dur_note = f" ({dur_mins} mins after start)" if dur_mins else ""
            return f"Target times: start={start_24}, end={end_24}{dur_note}."
        if not start_vis:
            return ""
        if dur_mins:
            return (
                f"End time mismatch: {start_24} + {dur_mins} mins = {end_24}, "
                f"but '{end_24}' is not shown yet — set end time to {end_24} before saving."
            )
        return (
            f"End time mismatch: target end time is {end_24}, "
            f"but '{end_24}' is not shown yet — set end time to {end_24} before saving."
        )

    @staticmethod
    def _pending_repeat_hint(
        extracted_params: Optional[dict],
        visible_blob: str,
        picker_open: bool = False,
    ) -> str:
        """Emit a generic reminder when an extracted repeat/recurrence value isn't shown yet."""
        if picker_open or not extracted_params:
            return ""
        raw_rep = str(
            extracted_params.get("repeat")
            or extracted_params.get("recurrence")
            or extracted_params.get("repeats")
            or ""
        ).strip()
        if not raw_rep or raw_rep.lower() in ("none", "never", "no", "false", "once"):
            return ""
        rep_low = raw_rep.lower()
        blob = (visible_blob or "").lower()
        if re.search(rf"\b{re.escape(rep_low)}\b", blob):
            return ""
        return (
            f"Pending repeat setting: '{raw_rep}' is not shown yet — "
            f"set recurrence to {raw_rep} before saving."
        )

    @staticmethod
    def _extracted_category_values(extracted_params: Optional[dict]) -> list[str]:
        if not extracted_params:
            return []
        cats: list[str] = []
        seen: set[str] = set()
        for k, v in extracted_params.items():
            if "category" not in str(k).lower() or v is None:
                continue
            for part in str(v).split(","):
                item = part.strip()
                if item and item.lower() not in seen:
                    seen.add(item.lower())
                    cats.append(item)
        return cats

    @staticmethod
    def _dropdown_label_blob(els: Any, visible_blob: str) -> str:
        """Return text of visible dropdown/spinner selectors, falling back to `visible_blob`."""
        selector_texts: list[str] = []
        is_dd = getattr(form_guard, "is_dropdown_field", None)
        if callable(is_dd):
            for e in (els or ()):
                vis = (e.get("visible", True) is not False) if isinstance(e, dict) else (getattr(e, "is_visible", True) is not False)
                if not vis or not is_dd(e):
                    continue
                for attr in ("text", "content_description"):
                    val = e.get(attr) if isinstance(e, dict) else getattr(e, attr, None)
                    if val and str(val).strip():
                        selector_texts.append(str(val).strip().lower())
        return " | ".join(selector_texts) if selector_texts else visible_blob

    @staticmethod
    def _visible_text_blob(els: Any) -> str:
        visible_texts: list[str] = []
        for e in (els or ()):
            vis = (e.get("visible", True) is not False) if isinstance(e, dict) else (getattr(e, "is_visible", True) is not False)
            if not vis:
                continue
            vals = (
                (e.get("text"), e.get("description") or e.get("content_description"), e.get("hint") or e.get("hint_text"))
                if isinstance(e, dict)
                else (getattr(e, "text", None), getattr(e, "content_description", None), getattr(e, "hint_text", None))
            )
            for val in vals:
                if val and str(val).strip():
                    visible_texts.append(str(val).strip().lower())
        return " | ".join(visible_texts)

    def _date_context_hint(self, goal: str) -> str:
        """Return device 'Today: YYYY-MM-DD (Weekday).' plus resolved relative target date when applicable."""
        import datetime as _dt

        hints = self._ensure_device_date_hints(goal)
        cur = hints.get("current_date") or ""
        if not cur:
            return ""
        wk = hints.get("current_weekday") or ""
        msg = f"Today: {cur} ({wk})." if wk else f"Today: {cur}."
        try:
            ref = _dt.date.fromisoformat(cur)
        except ValueError:
            return msg
        rel_iso = resolve_relative_date_iso(goal, ref)
        if rel_iso:
            try:
                target = _dt.date.fromisoformat(rel_iso)
                msg += f" Target date: {target.isoformat()} ({target.strftime('%A')})."
            except ValueError:
                pass
        return msg

    def _build_vlm_turn_feedback(
        self,
        els: Any,
        prior: Any,
        last_tap: Optional[str],
        goal: str = "",
        skill: Any = None,
    ) -> tuple[str, str]:
        """Build read-only post-type readback, focus, selection, and target hints from `els`."""
        post_type_feedback = ""
        focus_hints: list[str] = []
        date_ctx = self._date_context_hint(goal)
        if date_ctx:
            focus_hints.append(date_ctx)
        last_act = prior[-1] if (prior and isinstance(prior[-1], dict)) else None
        last_kind = str(last_act.get("action_type") or last_act.get("action") or "") if last_act else ""

        if last_kind == "input_text":
            type_info = getattr(self.dev, "_last_type_info", None)
            if not isinstance(type_info, dict):
                type_info = {"text": last_act.get("text") or ""}
            target_el = _find_typed_element(els, type_info)
            if target_el is not None:
                actual_raw = target_el.get("text") if isinstance(target_el, dict) else getattr(target_el, "text", None)
                actual_text = " ".join(str(actual_raw or "").split())
                hint_val = (target_el.get("hint") or target_el.get("hint_text")) if isinstance(target_el, dict) else getattr(target_el, "hint_text", None)
                desc_val = (target_el.get("description") or target_el.get("content_description")) if isinstance(target_el, dict) else getattr(target_el, "content_description", None)
                label = (type_info.get("label") or "").strip() or str(hint_val or "").strip() or str(desc_val or "").strip() or "field"
                if len(actual_text) > 80:
                    actual_text = actual_text[:77] + "..."
                if actual_text:
                    post_type_feedback = f"Typed into '{label}'; field now reads {actual_text!r}."
                else:
                    post_type_feedback = (
                        f"Typed into '{label}', but the field still reads empty — "
                        "tap the field to focus it before typing."
                    )

        sigs = getattr(self.dev, "sigs", None) or ()
        if len(sigs) >= 2 and sigs[-1] == sigs[-2] and last_kind in _TAP_ACTION_TYPES and last_act is not None:
            focus_info = getattr(self.dev, "_last_tap_focus_info", None)
            if isinstance(focus_info, dict):
                if focus_info.get("was_focused_empty_editable"):
                    lbl = (focus_info.get("label") or "").strip() or "The input field"
                    focus_hints.append(f"'{lbl}' is already focused and empty — emit type(...) now instead of clicking it again.")
            else:
                px, py = last_act.get("x"), last_act.get("y")
                if px is not None and py is not None:
                    fn = getattr(mai_ui_fallback, "is_focused_empty_editable", None)
                    hit = fn(els, [int(px), int(py)]) if callable(fn) else _is_point_in_focused_empty_editable(els, (int(px), int(py)))
                    if hit:
                        prior_labels = getattr(self.dev, "prior_labels", None) or {}
                        side_lbl = prior_labels.get(len(prior) - 1, "") if isinstance(prior_labels, dict) else ""
                        lbl = hit if isinstance(hit, str) else ((side_lbl or last_act.get("label") or last_tap or "").strip() or "The input field")
                        focus_hints.append(f"'{lbl}' is already focused and empty — emit type(...) now instead of clicking it again.")

        extracted = getattr(self, "_extracted_params", None)
        pending_cats: list[str] = []
        tapped_labels: list[str] = []
        typed_used: set[Any] = set()
        visible_blob = ""
        if extracted and els:
            prior_labels = getattr(self.dev, "prior_labels", None) or {}
            tapped_labels = [str(v).strip() for v in prior_labels.values() if v]
            typed_used = set(getattr(self, "used", ()) or ()) | {
                a.get("text")
                for a in (prior or ())
                if isinstance(a, dict) and a.get("action_type") == "input_text" and a.get("text")
            }
            pending_sel: list[str] = []
            visible_blob = self._visible_text_blob(els)
            label_blob = self._dropdown_label_blob(els, visible_blob)
            for lk in ("phone_label", "label", "type"):
                lv = str(extracted.get(lk) or "").strip()
                if lv and not re.search(rf"\b{re.escape(lv.lower())}\b", label_blob):
                    pending_sel.append(lv)
            seen_sel = {s.lower() for s in pending_sel}
            mq_cur = getattr(self, "_multi_queue", None)
            cat_source = (mq_cur.active_item() if (mq_cur is not None and mq_cur.active_item()) else extracted)
            for cat in self._extracted_category_values(cat_source):
                if (
                    cat.lower() not in seen_sel
                    and not is_value_used(cat, tapped_labels)
                    and not is_value_used(cat, typed_used)
                ):
                    pending_cats.append(cat)
                    seen_sel.add(cat.lower())
            if pending_sel:
                focus_hints.append(f"Pending selection: tap/select '{pending_sel[0]}' before saving or finishing.")
            elif pending_cats:
                cat0 = pending_cats[0]
                if re.search(rf"\b{re.escape(cat0.lower())}\b", visible_blob):
                    focus_hints.append(f"Pending selection: tap/select '{cat0}' before saving or finishing.")
                else:
                    focus_hints.append(
                        f"Pending selection: '{cat0}' is not currently visible — scroll/swipe to reveal and tap it before saving or finishing."
                    )

        if goal and query_goal.is_query_goal(goal) and re.search(
            r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
            r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
            r"\d{4}-\d{2}-\d{2}|date|due|week|month)\b",
            goal,
            re.I,
        ):
            focus_hints.append(
                "Note: app search bars filter by title/text, not date — browse/scroll by date instead of typing a date into search."
            )

        if goal and skill_v1.goal_verb(goal) == "delete" and els:
            target = skill_v1.named_target(goal)
            if target:
                target_low = target.strip().lower()
                has_exact = False
                prefixed_example = None
                for e in els:
                    vis = (e.get("visible", True) is not False) if isinstance(e, dict) else (getattr(e, "is_visible", True) is not False)
                    if not vis:
                        continue
                    vals = (
                        (e.get("text"), e.get("description") or e.get("content_description"))
                        if isinstance(e, dict)
                        else (getattr(e, "text", None), getattr(e, "content_description", None))
                    )
                    for raw_val in vals:
                        if not raw_val:
                            continue
                        raw_str = " ".join(str(raw_val).split())
                        if skill_v1._target_in_text(target, raw_str):
                            has_exact = True
                        elif target_low in raw_str.lower() and prefixed_example is None:
                            prefixed_example = raw_str
                if has_exact and prefixed_example:
                    focus_hints.append(
                        f"Important: tap ONLY the exact target '{target}' — "
                        f"ignore prefixed variants like '{prefixed_example}'."
                    )

        if els:
            screen = tuple(getattr(self.dev, "screen", (1080, 2400)) or (1080, 2400))
            screen_pair = (int(screen[0]), int(screen[1]))
            mq = getattr(self, "_multi_queue", None)
            if mq is not None:
                mq_hint = mq.prompt_hint()
                if mq_hint:
                    focus_hints.append(mq_hint)
            sel_hint = generic_guards.selection_mode_hint(els, screen=screen_pair)
            if sel_hint:
                focus_hints.append(sel_hint)
            pk_hint = generic_guards.picker_mode_hint(els, screen=screen_pair)
            if pk_hint:
                focus_hints.append(pk_hint)
            if extracted:
                h_hint = ""
                missing_cat_offscreen = any(
                    not re.search(rf"\b{re.escape(c.lower())}\b", visible_blob)
                    for c in pending_cats
                )
                if missing_cat_offscreen:
                    h_hint = generic_guards.horizontal_scrollable_hint(els, screen=screen_pair)
                    if h_hint:
                        focus_hints.append(h_hint)
                used_scroll_vals = set(typed_used) | set(tapped_labels)
                cat_lows = {c.lower() for c in pending_cats} if h_hint else set()
                pending_scroll_vals = [
                    str(v)
                    for v in extracted.values()
                    if v is not None
                    and str(v).strip()
                    and not is_value_used(str(v), used_scroll_vals)
                    and str(v).strip().lower() not in cat_lows
                ]
                vis_editables = [
                    e for e in els
                    if (
                        (e.get("visible", True) is not False)
                        if isinstance(e, dict)
                        else (getattr(e, "is_visible", True) is not False)
                    )
                    and (
                        bool(e.get("editable", False))
                        if isinstance(e, dict)
                        else bool(getattr(e, "is_editable", False))
                    )
                ]
                et_hint = self._derived_end_time_hint(extracted, visible_blob, picker_open=bool(pk_hint))
                if et_hint:
                    focus_hints.append(et_hint)
                if not picker_rule.is_time_picker_open(els) and not picker_rule.is_date_picker_open(els):
                    time_targets = picker_rule.resolve_target_times(extracted)
                    unsat_msg = generic_guards.unsatisfied_datetime_summary(
                        els,
                        extracted,
                        start_24=(time_targets or {}).get("start_24", ""),
                        end_24=(time_targets or {}).get("end_24", ""),
                    )
                    if unsat_msg:
                        focus_hints.append(unsat_msg)
                rep_hint = self._pending_repeat_hint(extracted, visible_blob, picker_open=bool(pk_hint))
                if rep_hint:
                    focus_hints.append(rep_hint)
                if not pk_hint:
                    sc_hint = generic_guards.scrollable_unfilled_hint(
                        els, pending_scroll_vals, vis_editables, screen=screen_pair
                    )
                    if sc_hint:
                        focus_hints.append(sc_hint)
            tb_hint = generic_guards.toolbar_action_hints(els, screen=screen_pair)
            if tb_hint:
                focus_hints.append(tb_hint)

        return post_type_feedback, " ".join(focus_hints)

    def _holo_pre_rank_from_rank_log(
        self, els: Any, step_idx: int
    ) -> Optional[list[float]]:
        """Rebuild pre-rank ``element_scores`` from the current step's rank_log.

        The rank stage (``_timed_rank``/``_rank``) already scored this observation,
        so a hybrid Holo action turn reuses those scores instead of running the
        scorer a second time. ``rank_log[-1]`` carries ``step``, ``scores``
        (scored-node scores followed by 7 fixed rows) and ``refs`` (``"iN"``
        strings meaning els index N). Returns ``None`` when there is no usable
        current-step entry (e.g. ``_timed_rank`` early-returned), so the caller
        falls back to a single scorer call or goal-token overlap.
        """
        last_log = self.rank_log[-1] if getattr(self, "rank_log", None) else None
        if not isinstance(last_log, dict) or last_log.get("step") != step_idx:
            return None
        scores = last_log.get("scores")
        refs = last_log.get("refs")
        if not isinstance(scores, list) or not isinstance(refs, list):
            return None
        scored = scores[:-7]  # drop the trailing 7 fixed rows
        by_ref: dict[str, float] = {}
        for ref, sc in zip(refs, scored):
            try:
                by_ref[str(ref)] = float(sc)
            except (TypeError, ValueError):
                continue
        return [by_ref.get(f"i{idx}", 0.0) for idx in range(len(els))]

    def _vlm_decide(self, req: dict) -> dict:
        session = getattr(self, "_picker_session", None)
        dsession = getattr(self, "_date_picker_session", None)
        if session is not None or dsession is not None:
            picker_rep = session.consume_pending() if session is not None else None
            if picker_rep is None and dsession is not None:
                picker_rep = dsession.consume_pending()
            if picker_rep is None:
                picker_rep = self._plan_picker_action()
                if picker_rep is not None:
                    if session is not None:
                        session.consume_pending()
                    if dsession is not None:
                        dsession.consume_pending()
            if picker_rep is not None:
                self._last_step_was_vlm = True
                return picker_rep
        if self.vlm_controller is None:
            return {"raw_response": ""}
        self._last_step_was_vlm = True
        shot = self.dev.screenshot() or b""
        w = int(req.get("width") or self.dev.screen[0])
        h = int(req.get("height") or self.dev.screen[1])
        goal = req["goal"]
        els = getattr(self.dev, "els", None)
        prior = getattr(self.dev, "prior", None)
        prior_labels = getattr(self.dev, "prior_labels", None)
        last_tap = getattr(self.dev, "last_tap", None)
        screen_text = format_a11y_tree(els, w, h)
        prior_actions_text = format_prior_actions(prior, last_tap=last_tap, prior_labels=prior_labels)
        clipboard_text = self._ensure_clipboard(goal)
        skill = self._resolve_active_skill(goal, req=req) or getattr(self, "_active_skill", None)
        is_q = query_goal.is_query_goal(goal)
        qbuf = getattr(self, "_query_buffer", None)
        if is_q and qbuf is not None and els:
            qbuf.record(req.get("screen_hash", ""), els)
        post_type_feedback, focus_hint = self._build_vlm_turn_feedback(
            els, prior, last_tap, goal=goal, skill=skill
        )
        if is_q and qbuf is not None:
            qh = qbuf.format_hint(current_hash=req.get("screen_hash", ""))
            if qh:
                focus_hint = f"{focus_hint}\n{qh}".strip() if focus_hint else qh
        app_skill_text = self._active_skill_card_text(goal, req=req)
        extra_kw: dict[str, Any] = {}
        fg = ""
        fg_fn = getattr(self.dev, "foreground", None)
        if callable(fg_fn):
            try:
                fg = fg_fn() or ""
            except Exception:
                fg = ""
        try:
            params = inspect.signature(self.vlm_controller.decide).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if post_type_feedback and (has_varkw or "post_type_feedback" in params):
                extra_kw["post_type_feedback"] = post_type_feedback
            if focus_hint and (has_varkw or "focus_hint" in params):
                extra_kw["focus_hint"] = focus_hint
            if fg and (has_varkw or "foreground_pkg" in params):
                extra_kw["foreground_pkg"] = fg
            if app_skill_text and (has_varkw or "app_skill_text" in params):
                extra_kw["app_skill_text"] = app_skill_text
        except Exception:
            pass
        # Pre-rank the a11y nodes so the Holo top-K compressor slices by decision
        # relevance. This only runs on hybrid Holo action turns (Holo controller +
        # non-query + a11y enabled + top-K > 0): MAI-UI, query, and disabled-
        # compression turns skip the scorer entirely. On the dedupe path the
        # rank-stage mmbert scores are reused instead of re-scoring the same
        # observation (<=1 primary_scorer call per hybrid step).
        step_idx = int(req.get("step", 0))
        element_scores: Optional[list[float]] = None
        if (
            els
            and isinstance(self.vlm_controller, HoloFallbackController)
            and not is_q
            and self.mai_config.a11y_in_vlm
            and holo_top_k() > 0
        ):
            plain_texts = [candidate_node_text(el) for el in els]
            reused = self._holo_pre_rank_from_rank_log(els, step_idx)
            if reused is not None:
                element_scores = reused
            elif self.scorer is not None:
                cand_texts = ["candidate: " + t for t in plain_texts]
                self.scorer.set_context(self._current_run_id, step_idx)
                goal_text = "task: " + goal
                hist_text = " | prior_actions: " + (
                    " ; ".join(
                        json.dumps(a, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                        for a in list(prior)[-6:]
                    )
                    if prior
                    else ""
                )
                scorer_screen_text = " | screen: " + " ; ".join(t for t in plain_texts if t)
                try:
                    element_scores = self.scorer.score(goal_text, hist_text, scorer_screen_text, cand_texts)
                except Exception:
                    element_scores = None
            else:
                element_scores = goal_token_overlap_scores(goal, plain_texts)
        # For read-only query goals, use a query-specific system prompt so the VLM emits
        # the "answer" action (which maps to Decision.Say -> done.answer) once the answer
        # is visible, instead of tapping around or "terminate" (whose text is thinking prose).
        res = self.vlm_controller.decide(
            request_id=self._current_run_id,
            goal=goal,
            step=step_idx,
            screenshot_bytes=shot,
            screen_width=w,
            screen_height=h,
            rotation_degrees=int(req.get("rotation", 0)) * 90,
            screen_hash=req.get("screen_hash", ""),
            fallback_reason=req.get("reason", "low_confidence"),
            screen_text=screen_text,
            query=query_goal.is_query_goal(goal),
            elements=els,
            element_scores=element_scores,
            prior_actions_text=prior_actions_text,
            last_tap=last_tap,
            clipboard_text=clipboard_text,
            previous_failure_reason=req.get("previous_failure_reason", ""),
            launched_apps=req.get("launched_apps") or None,
            note=req.get("note", ""),
            **extra_kw,
        )
        res = generic_guards.redirect_vlm_result_if_needed(
            res,
            els=els,
            prior=prior,
            goal=goal,
            allow_commit=bool(getattr(self, "allow_commit", True)),
            prohibited_verbs_fn=skill_v1.prohibited_commit_verbs,
            goal_verb_fn=skill_v1.goal_verb,
            screen=(w, h),
        )
        if not res.get("stop"):
            act = res.get("action") or {}
            if act.get("action") == "type":
                self.dev._pending_vlm_type_coord = act.get("pixel_coordinate")
        if not getattr(self, "vlm_only", False):
            last_log = self.rank_log[-1] if getattr(self, "rank_log", None) else {}
            v0_dec = last_log.get("skill_v0") or {}
            fg = last_log.get("form_guard") or {}
            if (
                not self._skill_v0_owns_flow(goal, v0_dec)
                and not self._slider_owns_flow(goal)
                and not self._form_guard_has_pending_fill(fg)
                and self._should_latch_sticky(req)
            ):
                self._vlm_sticky = True
                raw_reason = req.get("reason")
                self._vlm_sticky_reason = (
                    raw_reason
                    if raw_reason in ("low_confidence", "low_margin", "unresolved_action")
                    else "unresolved_action"
                )
        return res

    def _text(self, goal: str, ref: str):
        if skill_v1.goal_verb(goal) == "delete":
            self.unsupported.append(dict(kind="text", ref=ref, label="delete_goal_no_type"))
            return None
        idx = int(ref[1:]) if ref and ref.startswith("i") else None
        if idx is not None and 0 <= idx < len(self.dev.els) and form_guard.is_unrelated_search_field(goal, self.dev.els[idx]):
            self.unsupported.append(dict(kind="text", ref=ref, label="unrelated_search_field"))
            return None
        return super()._text(goal, ref)

    def _qa_answer(self, goal: str) -> str:
        """Run single-shot QA on the current screenshot + compact A11y/action context."""
        if self.vlm_controller is None:
            return ""
        shot = self.dev.screenshot() or b""
        if not shot:
            return ""
        w, h = getattr(self.dev, "screen", (1080, 2400))
        els = getattr(self.dev, "els", None)
        prior = getattr(self.dev, "prior", None)
        prior_labels = getattr(self.dev, "prior_labels", None)
        last_tap = getattr(self.dev, "last_tap", None)
        qa_screen_text = format_a11y_tree(els, int(w), int(h))
        prior_actions_text = format_prior_actions(prior, last_tap=last_tap, prior_labels=prior_labels)
        qbuf = getattr(self, "_query_buffer", None)
        qa_extra_hint = qbuf.format_hint() if qbuf is not None else ""
        qa_kw = {"qa_extra_hint": qa_extra_hint} if qa_extra_hint else {}
        return self.vlm_controller.answer_query(
            self._current_run_id,
            goal,
            shot,
            step=len(prior or ()),
            qa_screen_text=qa_screen_text,
            prior_actions_text=prior_actions_text,
            **qa_kw,
        )

    def _answer_source(self, goal: str) -> str:
        """Screenshot QA answer for mmbert-finish on query goals (answer.propose path).

        Only query goals get a QA call; UI-action goals end with an empty answer (the
        grader checks app state, not interaction_cache, so no QA is needed)."""
        if self.vlm_controller is None or not query_goal.is_query_goal(goal):
            return ""
        return self._qa_answer(goal)

    def close(self) -> None:
        """Close the MAI-UI-2B server child process when the run ends."""
        if self.vlm_client is not None and hasattr(self.vlm_client, "close"):
            try:
                self.vlm_client.close()
            except Exception:
                pass

    def _is_prepend_header_on_nonempty_editor(self, goal: str) -> bool:
        if not self._PREPEND_HEADER_GOAL_RE.search(goal or ""):
            return False
        els = getattr(self.dev, "els", None) or ()
        is_ml = getattr(self.dev, "_is_multiline_editor", None) or p6.p5.p4.base.AWDevice._is_multiline_editor
        for e in els:
            if not getattr(e, "is_editable", False):
                continue
            cur = (getattr(e, "text", None) or "").strip()
            hint = (getattr(e, "hint_text", None) or "").strip()
            if cur and cur.lower() != hint.lower() and is_ml(e):
                return True
        return False

    def _is_in_skill_foreground(self, skill: Any, req: Optional[dict] = None) -> bool:
        if skill is None:
            return False
        pkgs = tuple(p.lower() for p in (getattr(skill, "packages", None) or ()) if p)
        if not pkgs:
            return True
        fg = ""
        fg_fn = getattr(self.dev, "foreground", None)
        if callable(fg_fn):
            try:
                fg = (fg_fn() or "").split("/")[0].strip().lower()
            except Exception:
                fg = ""
        if not fg and req:
            fg = str(req.get("app") or "").split("/")[0].strip().lower()
        return fg in pkgs

    def _prepare_param_slots(self, req: dict) -> None:
        from aw_policy_p3 import COMMIT

        goal = req["goal"]
        neg_verbs = skill_v1.prohibited_commit_verbs(goal)
        self.allow_commit = not bool(neg_verbs)
        # Delete goals must never extract or fill form parameters (prevents typing
        # target filenames into note bodies on e.g. MarkorDeleteNote).
        if skill_v1.goal_verb(goal) == "delete":
            self._extracted_params = None
            return
        # Read-only query goals have nothing to type; extracting slots would only
        # waste latency and can mis-fire on e.g. a calendar search bar.
        if query_goal.is_query_goal(goal):
            return
        # External-source / resend / forward goals do not contain the literal data
        # to enter in the goal text; extracting slots causes hallucinated values
        # (e.g. using a source filename like 'recipes.txt' as a new item title).
        if re.search(
            r"(?i)(?:\bfrom\s+(?:the\s+)?(?:gallery|markor|images?|videos?)\b|"
            r"\bfrom\s+[\w.\-]+\.(?:txt|md|csv|json|png|jpg|jpeg|mp4)\b|"
            r"\bthat\s+.+?\s+just\s+sent\b|\bresend\b)",
            goal or "",
        ):
            self._extracted_params = None
            return
        # Picker rules drive Material TimePicker / DatePicker dialogs deterministically;
        # skip redundant ParamExtractor calls while a picker dialog is open.
        if self._extracted_params:
            cur_els_pe = getattr(self.dev, "els", None)
            if (
                picker_rule.is_time_picker_open(cur_els_pe)
                and picker_rule.resolve_target_times(self._extracted_params) is not None
            ) or (
                picker_rule.is_date_picker_open(cur_els_pe)
                and bool(picker_rule.resolve_target_date_iso(self._extracted_params))
            ):
                return
        clipboard_text = self._ensure_clipboard(goal)
        date_hints = self._ensure_device_date_hints(goal)
        hint_kwargs: dict[str, Any] = {"context_hints": date_hints} if date_hints else {}
        run_id = getattr(self, "_current_run_id", "aw-ep-0")
        step_idx = int(req.get("step", 0))
        editables = [
            e for e in self.dev.els
            if getattr(e, "is_editable", False)
            and not form_guard.is_unrelated_search_field(goal, e)
        ]
        typed_used = set(self.used) | {
            a.get("text")
            for a in self.dev.prior
            if a.get("action_type") == "input_text" and a.get("text")
        }
        labels = [form_guard._field_label(e) for e in editables]
        regex_missed = any(
            lab and goal_rules.value_for_field(goal, lab, typed_used) is None
            for lab in labels
        )
        typed_any = self.state.typed_any or any(
            a.get("action_type") == "input_text" for a in self.dev.prior
        )
        last_act = self.dev.prior[-1]["action_type"] if self.dev.prior else ""
        would_commit = typed_any and last_act == "click" and bool(COMMIT.match(self.dev.last_tap or ""))
        if self.param_extractor is not None:
            if regex_missed:
                self._extracted_params = self.param_extractor.map_fields(
                    goal,
                    labels,
                    typed_used,
                    request_id=run_id,
                    step_index=step_idx,
                    **hint_kwargs,
                )
            elif editables or would_commit:
                self._extracted_params = self.param_extractor.ensure_goal_values(
                    goal,
                    request_id=run_id,
                    step_index=step_idx,
                    **hint_kwargs,
                )
            if getattr(self, "_multi_queue", None) is None:
                raw_lists = getattr(self.param_extractor, "_multi_item_slots", None)
                self._multi_queue = (
                    generic_guards.MultiItemQueue.from_raw_lists(raw_lists)
                    or generic_guards.MultiItemQueue.from_numbered_dict(self._extracted_params)
                )
            mq = getattr(self, "_multi_queue", None)
            if mq is not None:
                prior_labels = getattr(self.dev, "prior_labels", None) or {}
                if mq.advance_if_saved(
                    prior=getattr(self.dev, "prior", None),
                    prior_labels=prior_labels,
                    screen_hash=req.get("screen_hash", ""),
                    els=getattr(self.dev, "els", None),
                ):
                    # Reset single-item bindings cleanly when transitioning to next item.
                    self.used = set()
                    typed_used = set()
                active_row = mq.active_item()
                if active_row:
                    merged_multi = dict(self._extracted_params or {})
                    merged_multi.update(active_row)
                    self._extracted_params = merged_multi
            else:
                next_fn = getattr(self.param_extractor, "next_multi_slot_values", None)
                if callable(next_fn) and self._extracted_params is not None:
                    prior_labels = getattr(self.dev, "prior_labels", None) or {}
                    used_all = set(typed_used) | {str(v).strip() for v in prior_labels.values() if v}
                    nxt = next_fn(used_all, goal=goal, request_id=run_id, step_index=step_idx, **hint_kwargs)
                    if nxt:
                        merged_multi = dict(self._extracted_params)
                        merged_multi.update(nxt)
                        self._extracted_params = merged_multi
        if clipboard_text:
            merged = dict(self._extracted_params or {})
            merged.setdefault("clipboard_content", clipboard_text)
            self._extracted_params = merged
        if would_commit:
            if self.param_extractor is not None and self._extracted_params:
                pending = self.param_extractor.pending_values(
                    goal,
                    typed_used,
                    request_id=run_id,
                    step_index=step_idx,
                    **hint_kwargs,
                )
            elif self._extracted_params:
                pending = [
                    str(v)
                    for v in self._extracted_params.values()
                    if v is not None and str(v).strip() and not is_value_used(str(v), typed_used)
                ]
            else:
                pending = []
            if clipboard_text and not is_value_used(clipboard_text, typed_used) and clipboard_text not in pending:
                pending.append(clipboard_text)
            untyped_content = []
            if self._extracted_params:
                for sk, sv in self._extracted_params.items():
                    if sv is None or not str(sv).strip():
                        continue
                    if str(sk).strip().lower() in self._CONTENT_SLOT_KEYS and not is_value_used(str(sv), typed_used):
                        untyped_content.append(str(sv))
            if not untyped_content:
                m_body = self._GOAL_TRAILING_BODY_RE.search(goal or "")
                if m_body:
                    body_val = m_body.group(1).strip()
                    if body_val and not is_value_used(body_val, typed_used):
                        untyped_content.append(body_val)
            is_dialog_ok = bool(self._DIALOG_OK_OR_CREATE_RE.match((self.dev.last_tap or "").strip()))
            # Suppress COMMIT when editable inputs remain on screen with pending values,
            # OR when a dialog OK/Create was tapped while pending values remain, OR
            # whenever a body/message/content/note value is still untyped (e.g. Markor
            # New File dialog OK before typing note body).
            if (pending and editables) or untyped_content or (is_dialog_ok and pending):
                self.allow_commit = False
            skill = self._resolve_active_skill(goal, req=req) or getattr(self, "_active_skill", None)
            if skill is not None and (getattr(skill, "multi_item", False) or getattr(skill, "suppress_early_commit", False)):
                has_multi_fn = getattr(self.param_extractor, "has_unfilled_multi_items", None)
                if callable(has_multi_fn) and has_multi_fn(
                    goal, typed_used, request_id=run_id, step_index=step_idx, **hint_kwargs
                ):
                    self.allow_commit = False
                prior_labels = getattr(self.dev, "prior_labels", None) or {}
                tapped_labels = [str(v).strip() for v in prior_labels.values() if v]
                last_tap_low = (getattr(self.dev, "last_tap", None) or "").strip().lower()
                multi_cnt = getattr(self.param_extractor, "_multi_item_count", 0) or 0
                if getattr(skill, "multi_item", False) and multi_cnt >= 2:
                    save_idxs = {
                        idx for idx, lbl in prior_labels.items()
                        if lbl and (
                            re.match(r"^(?:save|done|ok)\b", str(lbl).strip(), re.I)
                            or "add to playlist" in str(lbl).lower()
                        )
                    }
                    if last_act == "click" and (len(self.dev.prior) - 1) not in prior_labels:
                        if re.match(r"^(?:save|done|ok)\b", last_tap_low) or "add to playlist" in last_tap_low:
                            save_idxs.add(len(self.dev.prior) - 1)
                    if len(save_idxs) < multi_cnt:
                        self.allow_commit = False
                cats = self._extracted_category_values(self._extracted_params)
                if cats and any(
                    not is_value_used(c, tapped_labels) and not is_value_used(c, typed_used)
                    for c in cats
                ):
                    self.allow_commit = False
            if self._is_prepend_header_on_nonempty_editor(goal) and (not typed_any or pending):
                self.allow_commit = False

    def _is_negative_commit_draft_satisfied(self, goal: str, fg: dict, step_idx: int = 0) -> bool:
        """True when a prohibited-commit form task has all visible/extracted fields filled."""
        if not skill_v1.prohibited_commit_verbs(goal) or skill_v1.goal_verb(goal) == "delete":
            return False
        typed_any = self.state.typed_any or any(
            a.get("action_type") == "input_text" for a in self.dev.prior
        )
        if not typed_any:
            return False
        editables = [
            e for e in self.dev.els
            if getattr(e, "is_editable", False)
            and not form_guard.is_unrelated_search_field(goal, e)
        ]
        if not editables:
            return False
        typed_used = set(self.used) | {
            a.get("text")
            for a in self.dev.prior
            if a.get("action_type") == "input_text" and a.get("text")
        }
        if fg.get("promote") or form_guard.pending_fields(
            goal, editables, typed_used, extra_slots=self._extracted_params
        ):
            return False
        els = getattr(self.dev, "els", None) or ()
        visible_blob = self._visible_text_blob(els)
        label_blob = self._dropdown_label_blob(els, visible_blob)
        satisfied_label_vals = set()
        if self._extracted_params:
            for lk in ("phone_label", "label", "type"):
                lv = self._extracted_params.get(lk)
                if lv and str(lv).strip():
                    lv_str = str(lv).strip()
                    if not re.search(rf"\b{re.escape(lv_str.lower())}\b", label_blob):
                        return False
                    satisfied_label_vals.add(lv_str)
        else:
            m_lbl = self._EXPLICIT_PHONE_LABEL_RE.search(goal or "")
            if m_lbl:
                req_lbl = (m_lbl.group(1) or m_lbl.group(2) or "").strip().lower()
                if req_lbl and not re.search(rf"\b{re.escape(req_lbl)}\b", label_blob):
                    return False
        if self.param_extractor is not None and self._extracted_params:
            run_id = getattr(self, "_current_run_id", "aw-ep-0")
            date_hints = self._ensure_device_date_hints(goal)
            hint_kwargs: dict[str, Any] = {"context_hints": date_hints} if date_hints else {}
            if self.param_extractor.pending_values(
                goal, typed_used | satisfied_label_vals, request_id=run_id, step_index=step_idx, **hint_kwargs
            ):
                return False
        clip = (self._extracted_params or {}).get("clipboard_content")
        if clip and not is_value_used(clip, typed_used):
            return False
        return True

    def _sync_vlm_external_step(self, req: dict) -> None:
        ctrl = getattr(self, "vlm_controller", None)
        if ctrl is None:
            return
        sync_fn = getattr(ctrl, "sync_external_step", None)
        if not callable(sync_fn):
            return
        fg = ""
        fg_fn = getattr(self.dev, "foreground", None)
        if callable(fg_fn):
            try:
                fg = fg_fn() or ""
            except Exception:
                fg = ""
        if not fg:
            fg = req.get("app") or ""
        screen_hash = req.get("screen_hash") or ""
        if not screen_hash:
            sigs = getattr(self.dev, "sigs", None) or ()
            if sigs:
                screen_hash = str(sigs[-1])
        try:
            sync_fn(
                screen_hash=screen_hash,
                elements=getattr(self.dev, "els", None),
                foreground_pkg=fg,
            )
        except Exception:
            pass

    def _return_external_scores(self, req: dict, scores):
        self._sync_vlm_external_step(req)
        return scores

    def _return_vlm_fallback(self, reason: str) -> dict:
        if getattr(self, "state", None) is not None:
            self.state.last_max_node_score = None
        return {"fallback": True, "fallback_reason": reason}

    def _timed_rank(self, req: dict):
        if self.vlm_only:
            return self._return_vlm_fallback("scorer_unavailable")
        # Read-only query goals: mmbert has no "answer" candidate, so once the app
        # is open (step 0 open_app is handled by mmbert/goal_rules) hand control to
        # MAI-UI-2B, which can navigate and emit the "answer" action. "unresolved_action"
        # is an existing FallbackReason wire value.
        if query_goal.is_query_goal(req["goal"]) and int(req.get("step", 0)) >= 1:
            return self._return_vlm_fallback("unresolved_action")
        # Stuck-scroll -> VLM: the previous action was a scroll (executed as a swipe)
        # and the screen signature is unchanged since, i.e. the scroll had no effect
        # (empty list / already at the edge). Route to the VLM before mmbert scrolls
        # again or the p3 no-change tier hard-finishes. A scroll that reveals content
        # changes the signature, so this never blocks a useful scroll.
        prior = self.dev.prior
        if prior and prior[-1].get("action_type") == "swipe":
            sigs = self.dev.sigs
            if len(sigs) >= 2 and sigs[-1] == sigs[-2]:
                return self._return_vlm_fallback("unresolved_action")
        run_id = getattr(self, "_current_run_id", "aw-ep-0")
        step_idx = int(req.get("step", 0))
        if self.scorer is not None:
            self.scorer.set_context(run_id, step_idx)
        self._prepare_param_slots(req)
        if self.vlm_controller is not None and self._plan_picker_action() is not None:
            return self._return_vlm_fallback("unresolved_action")
        scores = self._rank(req)
        cur_els_rank = getattr(self.dev, "els", None) or ()
        if not picker_rule.is_time_picker_open(cur_els_rank) and not picker_rule.is_date_picker_open(cur_els_rank):
            cands = req.get("candidates") or ()
            ext_params = getattr(self, "_extracted_params", None)
            sat_idxs = generic_guards.satisfied_date_row_indices(cands, cur_els_rank, ext_params)
            unsat_idxs = generic_guards.unsatisfied_date_row_indices(cands, cur_els_rank, ext_params)
            time_targets = picker_rule.resolve_target_times(ext_params)
            if time_targets:
                s24 = time_targets.get("start_24", "")
                e24 = time_targets.get("end_24", "")
                sat_idxs.extend(
                    generic_guards.satisfied_time_row_indices(
                        cands, cur_els_rank, start_24=s24, end_24=e24
                    )
                )
                unsat_idxs.extend(
                    generic_guards.unsatisfied_time_row_indices(
                        cands, cur_els_rank, start_24=s24, end_24=e24
                    )
                )
            for sk in sat_idxs:
                if 0 <= sk < len(scores):
                    scores[sk] = -1e30
            if unsat_idxs and scores:
                save_idxs = set(generic_guards.form_save_button_indices(cands, cur_els_rank))
                if save_idxs:
                    raw_argmax = max(range(len(scores)), key=lambda i: scores[i])
                    for sk in save_idxs:
                        if 0 <= sk < len(scores):
                            scores[sk] = -1e30
                    post_argmax = max(range(len(scores)), key=lambda i: scores[i])
                    if (
                        raw_argmax in save_idxs
                        and post_argmax not in set(unsat_idxs)
                        and self.vlm_controller is not None
                    ):
                        return self._return_vlm_fallback("unresolved_action")
        cov = self.state.coverage[-1] if getattr(self.state, "coverage", None) else {}
        fin_idx = next((k for k, c in enumerate(req["candidates"]) if c["kind"] == "finish"), None)
        # Preserve valid rule-level finishes (cap, commit) and post-action completion
        # tiers (skill_v0, slider_rule) before stuck routing.
        if cov.get("stop") in ("cap", "commit"):
            return self._return_external_scores(req, scores)
        # An empty / invalid a11y tree is not a reason to hard-finish: the screenshot
        # may still show the UI (e.g. the Android brightness dialog, whose SeekBar the
        # forwarder does not expose). Route it to the VLM, which reads pixels.
        if cov.get("stop") in ("empty_tree", "observation_invalid"):
            return self._return_vlm_fallback("unresolved_action")
        if fin_idx is not None and scores[fin_idx] >= 1e6:
            return self._return_external_scores(req, scores)
        last_log = self.rank_log[-1] if self.rank_log else {}
        fg = last_log.get("form_guard", {}) or {}
        v0_dec = last_log.get("skill_v0") or {}
        v0_overrides = v0_dec.get("overrides") or {}
        fg_overrides = fg.get("overrides") or {}
        fin_vetoed = fin_idx is None or fin_idx in v0_overrides or fin_idx in fg_overrides
        # Negative-commit draft satisfied (e.g. ContactsNewContactDraft with all
        # fields filled and Save vetoed): finish safely without tapping Save.
        if not fin_vetoed and self._is_negative_commit_draft_satisfied(req["goal"], fg, step_idx=step_idx):
            scores[fin_idx] = max(scores[fin_idx], p6.v1.FINISH_PROMOTE)
            return self._return_external_scores(req, scores)
        del_holds = ((last_log.get("skill_v1") or {}).get("delete_probe") or {}).get("state") == "holds"
        if del_holds and not fin_vetoed:
            scores[fin_idx] = max(scores[fin_idx], p6.v1.FINISH_PROMOTE)
            return self._return_external_scores(req, scores)
        # Sticky VLM handoff: once MAI-UI-2B activates on a non-Settings-toggle task
        # (and neither slider_rule nor form_guard pending fill owns this step), keep
        # routing subsequent steps to VLM so mmbert cannot hijack mid-flow.
        if (
            getattr(self, "_vlm_sticky", False)
            and self.vlm_controller is not None
            and not self._skill_v0_owns_flow(req["goal"], v0_dec)
            and not self._slider_owns_flow(req["goal"])
            and not self._form_guard_has_pending_fill(fg)
        ):
            return self._return_vlm_fallback(
                getattr(self, "_vlm_sticky_reason", None) or "unresolved_action"
            )
        if query_goal.is_query_goal(req["goal"]):
            qbuf = getattr(self, "_query_buffer", None)
            els_cur = getattr(self.dev, "els", None)
            if qbuf is not None and els_cur:
                qbuf.record(req.get("screen_hash", ""), els_cur)
        skill = self._resolve_active_skill(req["goal"], req=req) or getattr(self, "_active_skill", None)
        if (
            self.vlm_controller is not None
            and not self._skill_v0_owns_flow(req["goal"], v0_dec)
            and not self._slider_owns_flow(req["goal"])
        ):
            if app_skills is not None and app_skills.is_enabled() and (
                step_idx >= 1
                and skill is not None
                and generic_guards.goal_requires_vlm_first(
                    req["goal"], skill, base_verb=skill_v1.goal_verb(req["goal"])
                )
                and self._is_in_skill_foreground(skill, req=req)
            ):
                return self._return_vlm_fallback("unresolved_action")
            if self._is_prepend_header_on_nonempty_editor(req["goal"]):
                return self._return_vlm_fallback("unresolved_action")
            if (
                getattr(self.state, "last_max_node_score", None) is not None
                and float(self.state.last_max_node_score) < -15.0
                and max(scores or [0.0]) < 1e6
            ):
                return self._return_vlm_fallback("unresolved_action")
        # Stuck (3 identical sigs / no_change) or 2-state A-B-A-B ping-pong oscillation
        # (signature alternation OR alternating Start <-> Pause tap labels even when live
        # timer digits mutate sig every step): route to VLM before looping until step cap,
        # unless a completion tier holds.
        sigs = getattr(self.dev, "sigs", None) or []
        tap_trace = self._sync_tap_trace()
        is_stuck = bool(cov.get("stuck") or cov.get("stop") == "no_change")
        is_ping_pong = _is_ping_pong_sigs(sigs) or _is_ping_pong_taps(tap_trace)
        is_repeat_tap = _is_repeated_noop_tap(tap_trace, sigs)
        if is_stuck or is_ping_pong or is_repeat_tap:
            if self.vlm_controller is not None:
                return self._return_vlm_fallback("unresolved_action")
            return self._return_external_scores(req, scores)
        # If the form guard vetoed a commit control (editable fields still
        # unfilled), fall back to the VLM so it can locate and fill the field.
        if fg.get("vetoed_commit"):
            return self._return_vlm_fallback("form_unfilled")
        # When mmbert cannot confidently distinguish any node (flat/thin node-only
        # softmax), route to the VLM instead of executing its raw fixed-row pick.
        # max(scores) < 1e6 skips when a rule tier (skill_v0/form_guard/slider_rule/
        # open_app) already owns the step.
        if scores and max(scores) < 1e6 and p6.hook._node_low_confidence(
            scores, req["candidates"],
            conf=self.mai_config.confidence_threshold,
            margin=self.mai_config.min_margin,
        ):
            return self._return_vlm_fallback("low_confidence")
        return self._return_external_scores(req, scores)

    def step(self, goal: str):
        self.ep = getattr(self, "ep", -1) + 1
        self._current_run_id = f"aw-ep-{self.ep}"
        self.env.hide_automation_ui()
        self.dev = AWDeviceWithScreenshot(self.env)
        self.state = p6.p5.PolicyState() if hasattr(p6.p5, "PolicyState") else __import__("aw_policy_p3").PolicyState()
        self.state.allow_stuck_finish = (self.vlm_controller is None)
        self.rank_log = []
        self.used = set()
        self.unsupported = []
        # P6 setup that _rank's skill_v1 hook depends on (self.tracker), plus the
        # app hint patch. HopaAWAgentP6.step() normally does this; we override
        # step(), so replicate it here.
        self.tracker = p6.v1.Tracker()
        if p6.hook.enabled():
            orig = goal_rules.app_for_goal
            try:
                goal_rules.app_for_goal = p6.v1.with_hint(orig, getattr(goal_rules, '_vocab', None))
                self.app = goal_rules.app_for_goal(goal)
            finally:
                goal_rules.app_for_goal = orig
        else:
            self.app = goal_rules.app_for_goal(goal)
        if self.vlm_controller is not None:
            self.vlm_controller.reset()
        if self.param_extractor is not None:
            self.param_extractor.reset()
        self._extracted_params = None
        self.allow_commit = True
        self._clipboard_text = ""
        self._clipboard_loaded = False
        self._device_date_hints = {}
        self._device_date_loaded = False
        self._picker_session = picker_rule.TimePickerSession()
        self._date_picker_session = picker_rule.DatePickerSession()
        self._date_picker_session = picker_rule.DatePickerSession()
        self._tap_trace = []
        self._tap_trace_prior_len = 0
        self._last_step_was_vlm = False
        self._vlm_sticky = False
        self._vlm_sticky_reason = "unresolved_action"
        self._active_skill = self._resolve_active_skill(goal)
        self._multi_queue = None
        self._query_buffer = generic_guards.QueryObservationBuffer()
        if getattr(self, "mai_config", None) is not None:
            self.mai_config.max_steps = int(self.max_steps)
        self._ensure_clipboard(goal)

        r = hopa_rpc.run(
            self.bin,
            goal,
            self.dev,
            self._timed_rank,
            self._text,
            self._answer_source,
            self._app,
            max_steps=self.max_steps,
            run_id=self._current_run_id,
            vlm_source=self._vlm_decide,
            vlm_fallback=self.vlm_controller is not None,
            confidence_threshold=self.mai_config.confidence_threshold,
            min_margin=self.mai_config.min_margin,
            auto_approve=bool(getattr(self, "auto_approve", False)),
        )
        # Forward the final answer into the env's interaction_cache: AndroidWorld's
        # information-retrieval / QA graders read env.interaction_cache, which is only
        # set by execute_action(JSONAction(action_type="answer", text=...)).
        # Prefer a real answer from done.answer (the VLM's "answer" action); when there is
        # none (the VLM loop ends with a status message), read a query goal's final screen
        # directly via a QA call.
        ans = answer_forward.answer_to_forward(r.get("done"))
        if not ans and query_goal.is_query_goal(goal) and self.vlm_controller is not None:
            ans = self._qa_answer(goal)
        if ans:
            try:
                from android_world.env import json_action
                self.env.execute_action(json_action.JSONAction(action_type=json_action.ANSWER, text=ans))
            except Exception:
                pass
        if os.environ.get("HOPA_TIMING") == "1":
            mm = sum(x.get("total_runtime_ms", 0.0) for x in self.telemetry_logger.records if x.get("model_role") == "primary_scorer")
            vlm = sum(x.get("total_runtime_ms", 0.0) for x in self.telemetry_logger.records if x.get("model_role") == "fallback_vlm")
            d = self.dev
            print(f"TIMING obs_total={d.obs_total:.2f}s n_obs={d.n_obs} exec_total={d.exec_total:.2f}s "
                  f"mmbert={mm / 1000.0:.2f}s vlm={vlm / 1000.0:.2f}s", flush=True)
        return __import__("android_world.agents.base_agent", fromlist=["AgentInteractionResult"]).AgentInteractionResult(
            True,
            {
                "hopa": r["done"],
                "events": r["events"],
                "rc": r["rc"],
                "telemetry": self.telemetry_logger.records,
            },
        )
