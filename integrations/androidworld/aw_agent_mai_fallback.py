"""AndroidWorld agent extending HopaAWAgentP6 with 4-bit MAI-UI-2B fallback
and unified JSONL runtime telemetry across all models (`mmbert` + `MAI-UI-2B`).
"""
from __future__ import annotations

import io
import os
import sys
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import answer_forward
import aw_agent_p6 as p6
import form_guard
import goal_rules
import hopa_rpc
import query_goal
import skill_v1
from mai_ui_client import MaiUiCompletion, MaiUiOpenAiClient, MaiUiServerClient
from mai_ui_fallback import MaiUiConfig, MaiUiFallbackController, select_type_target_ref
from param_extractor import ParamExtractor
from runtime_logger import ModelRuntimeLogger, TimedScorer


class AWDeviceWithScreenshot(p6.p5.p4.AWDeviceP4):
    """AWDevice that also retains the latest screenshot bytes for VLM fallback.

    Extends AWDeviceP4 (not the base AWDevice) so `last_forest` is populated,
    which the mmbert ranker's p4 guard requires (fail-closed otherwise)."""

    def observe(self):
        self._last_png_bytes = None  # invalidate the lazy cache for the new frame
        self._pending_vlm_type_coord = None
        obs = super().observe()
        return obs

    def type(self, text, ref):
        vlm_coord = getattr(self, "_pending_vlm_type_coord", None)
        self._pending_vlm_type_coord = None
        if ref is None:
            ref = select_type_target_ref(getattr(self, "els", None), pixel_coordinate=vlm_coord)
        return super().type(text, ref)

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
    """Placeholder VLM used when `vlm_only` is set but no real MAI-UI-2B weights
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
        self.mai_config = mai_ui_config or MaiUiConfig.from_env()
        self.telemetry_logger = telemetry_logger or ModelRuntimeLogger(
            log_path=os.environ.get("HOPA_TELEMETRY_LOG") or None,
            redact_sensitive=self.mai_config.redact_logs,
        )
        self.scorer = TimedScorer(self.scorer, self.telemetry_logger) if self.scorer is not None else None
        self.vlm_only = vlm_only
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
        self.vlm_controller = (
            MaiUiFallbackController(
                vlm_client=vlm_client,
                config=self.mai_config,
                telemetry=self.telemetry_logger,
                confirmation_hook=confirmation_hook,
            )
            if vlm_client is not None
            else None
        )
        self.param_extractor = (
            ParamExtractor(
                llm_client=vlm_client,
                telemetry_logger=self.telemetry_logger,
                model_name=self.mai_config.model_name,
                quantization=self.mai_config.quantization,
            )
            if vlm_client is not None and not isinstance(vlm_client, _MockMaiUiVlm)
            else None
        )
        self._extracted_params = None
        self.allow_commit = True

    def _vlm_decide(self, req: dict) -> dict:
        if self.vlm_controller is None:
            return {"raw_response": ""}
        shot = self.dev.screenshot() or b""
        w = int(req.get("width") or self.dev.screen[0])
        h = int(req.get("height") or self.dev.screen[1])
        goal = req["goal"]
        # For read-only query goals, use a query-specific system prompt so the VLM emits
        # the "answer" action (which maps to Decision.Say -> done.answer) once the answer
        # is visible, instead of tapping around or "terminate" (whose text is thinking prose).
        res = self.vlm_controller.decide(
            request_id=self._current_run_id,
            goal=goal,
            step=int(req.get("step", 0)),
            screenshot_bytes=shot,
            screen_width=w,
            screen_height=h,
            rotation_degrees=int(req.get("rotation", 0)) * 90,
            screen_hash=req.get("screen_hash", ""),
            fallback_reason=req.get("reason", "low_confidence"),
            query=query_goal.is_query_goal(goal),
            elements=getattr(self.dev, "els", None),
        )
        if not res.get("stop"):
            act = res.get("action") or {}
            if act.get("action") == "type":
                self.dev._pending_vlm_type_coord = act.get("pixel_coordinate")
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

    def _answer_source(self, goal: str) -> str:
        """Screenshot QA answer for mmbert-finish on query goals (answer.propose path).

        Only query goals get a QA call; UI-action goals end with an empty answer (the
        grader checks app state, not interaction_cache, so no QA is needed)."""
        if self.vlm_controller is None or not query_goal.is_query_goal(goal):
            return ""
        shot = self.dev.screenshot() or b""
        if not shot:
            return ""
        return self.vlm_controller.answer_query(self._current_run_id, goal, shot)

    def close(self) -> None:
        """Close the MAI-UI-2B server child process when the run ends."""
        if self.vlm_client is not None and hasattr(self.vlm_client, "close"):
            try:
                self.vlm_client.close()
            except Exception:
                pass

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
        if self.param_extractor is None or query_goal.is_query_goal(goal):
            return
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
        if regex_missed:
            self._extracted_params = self.param_extractor.map_fields(
                goal,
                labels,
                typed_used,
                request_id=run_id,
                step_index=step_idx,
            )
        elif editables or would_commit:
            self._extracted_params = self.param_extractor.ensure_goal_values(
                goal,
                request_id=run_id,
                step_index=step_idx,
            )
        if would_commit and self._extracted_params:
            pending = self.param_extractor.pending_values(
                goal,
                typed_used,
                request_id=run_id,
                step_index=step_idx,
            )
            # Suppress COMMIT only when the resulting screen still presents editable
            # inputs (e.g. Markor OK opening the note body editor) and goal text
            # remains untyped; if no EditText is on screen (e.g. Save -> view),
            # non-typed slots like date/time pickers shouldn't block completion.
            if pending and editables:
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
        if self.param_extractor is not None and self._extracted_params:
            run_id = getattr(self, "_current_run_id", "aw-ep-0")
            if self.param_extractor.pending_values(
                goal, typed_used, request_id=run_id, step_index=step_idx
            ):
                return False
        return True

    def _timed_rank(self, req: dict):
        if self.vlm_only:
            return {"fallback": True, "fallback_reason": "scorer_unavailable"}
        # Read-only query goals: mmbert has no "answer" candidate, so once the app
        # is open (step 0 open_app is handled by mmbert/goal_rules) hand control to
        # MAI-UI-2B, which can navigate and emit the "answer" action. "unresolved_action"
        # is an existing FallbackReason wire value.
        if query_goal.is_query_goal(req["goal"]) and int(req.get("step", 0)) >= 1:
            return {"fallback": True, "fallback_reason": "unresolved_action"}
        # Stuck-scroll -> VLM: the previous action was a scroll (executed as a swipe)
        # and the screen signature is unchanged since, i.e. the scroll had no effect
        # (empty list / already at the edge). Route to the VLM before mmbert scrolls
        # again or the p3 no-change tier hard-finishes. A scroll that reveals content
        # changes the signature, so this never blocks a useful scroll.
        prior = self.dev.prior
        if prior and prior[-1].get("action_type") == "swipe":
            sigs = self.dev.sigs
            if len(sigs) >= 2 and sigs[-1] == sigs[-2]:
                return {"fallback": True, "fallback_reason": "unresolved_action"}
        run_id = getattr(self, "_current_run_id", "aw-ep-0")
        step_idx = int(req.get("step", 0))
        if self.scorer is not None:
            self.scorer.set_context(run_id, step_idx)
        self._prepare_param_slots(req)
        scores = self._rank(req)
        cov = self.state.coverage[-1] if getattr(self.state, "coverage", None) else {}
        fin_idx = next((k for k, c in enumerate(req["candidates"]) if c["kind"] == "finish"), None)
        # Preserve valid rule-level finishes (cap, commit) and post-action completion
        # tiers (skill_v0, slider_rule) before stuck routing.
        if cov.get("stop") in ("cap", "commit"):
            return scores
        # An empty / invalid a11y tree is not a reason to hard-finish: the screenshot
        # may still show the UI (e.g. the Android brightness dialog, whose SeekBar the
        # forwarder does not expose). Route it to the VLM, which reads pixels.
        if cov.get("stop") in ("empty_tree", "observation_invalid"):
            return {"fallback": True, "fallback_reason": "unresolved_action"}
        if fin_idx is not None and scores[fin_idx] >= 1e6:
            return scores
        last_log = self.rank_log[-1] if self.rank_log else {}
        fg = last_log.get("form_guard", {}) or {}
        v0_overrides = (last_log.get("skill_v0") or {}).get("overrides") or {}
        fg_overrides = fg.get("overrides") or {}
        fin_vetoed = fin_idx is None or fin_idx in v0_overrides or fin_idx in fg_overrides
        # Negative-commit draft satisfied (e.g. ContactsNewContactDraft with all
        # fields filled and Save vetoed): finish safely without tapping Save.
        if not fin_vetoed and self._is_negative_commit_draft_satisfied(req["goal"], fg, step_idx=step_idx):
            scores[fin_idx] = max(scores[fin_idx], p6.v1.FINISH_PROMOTE)
            return scores
        # Stuck (3 identical sigs / no_change): route to VLM fallback before forcing
        # finish=1e9, unless a real completion tier (e.g. delete_verify) holds.
        if cov.get("stuck") or cov.get("stop") == "no_change":
            del_holds = ((last_log.get("skill_v1") or {}).get("delete_probe") or {}).get("state") == "holds"
            if del_holds and not fin_vetoed:
                scores[fin_idx] = max(scores[fin_idx], p6.v1.FINISH_PROMOTE)
                return scores
            if self.vlm_controller is not None:
                return {"fallback": True, "fallback_reason": "unresolved_action"}
            return scores
        # If the form guard vetoed a commit control (editable fields still
        # unfilled), fall back to the VLM so it can locate and fill the field.
        if fg.get("vetoed_commit"):
            return {"fallback": True, "fallback_reason": "form_unfilled"}
        # When mmbert cannot confidently distinguish any node (flat/thin node-only
        # softmax), route to the VLM instead of executing its raw fixed-row pick.
        if scores and max(scores) < 1e6 and p6.hook._node_low_confidence(
            scores, req["candidates"],
            conf=self.mai_config.confidence_threshold,
            margin=self.mai_config.min_margin,
        ):
            return {"fallback": True, "fallback_reason": "low_confidence"}
        return scores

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
        )
        # Forward the final answer into the env's interaction_cache: AndroidWorld's
        # information-retrieval / QA graders read env.interaction_cache, which is only
        # set by execute_action(JSONAction(action_type="answer", text=...)).
        # Prefer a real answer from done.answer (the VLM's "answer" action); when there is
        # none (the VLM loop ends with a status message), read a query goal's final screen
        # directly via a QA call.
        ans = answer_forward.answer_to_forward(r.get("done"))
        if not ans and query_goal.is_query_goal(goal) and self.vlm_controller is not None:
            shot = self.dev.screenshot() or b""
            ans = self.vlm_controller.answer_query(self._current_run_id, goal, shot) if shot else ""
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
