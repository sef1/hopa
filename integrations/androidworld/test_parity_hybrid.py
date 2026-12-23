"""Unit tests for H2-H3 parity fixes and MarkorCreateNote dialog-OK suppression."""
from __future__ import annotations

import io
import json
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import aw_agent_mai_fallback as amf
import aw_policy_p3 as p3
import hopa_rpc
import run_task
import skill_v1
from mai_ui_client import MaiUiCompletion
from mai_ui_fallback import MaiUiConfig, MaiUiFallbackController


class _BBox:
    def __init__(self, x_min, y_min, x_max, y_max):
        self.x_min = x_min
        self.y_min = y_min
        self.x_max = x_max
        self.y_max = y_max

    @property
    def center(self):
        return ((self.x_min + self.x_max) // 2, (self.y_min + self.y_max) // 2)


class _Elem:
    def __init__(
        self,
        text=None,
        desc=None,
        hint=None,
        rid=None,
        cls="android.widget.TextView",
        bbox=None,
        editable=False,
        visible=True,
        enabled=True,
    ):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.tooltip = None
        self.resource_id = rid
        self.class_name = cls
        self.bbox_pixels = _BBox(*bbox) if bbox is not None else None
        self.is_editable = editable
        self.is_visible = visible
        self.is_enabled = enabled
        self.is_clickable = True
        self.is_long_clickable = False
        self.is_scrollable = False
        self.is_checked = False
        self.is_focused = False
        self.package_name = "com.example.app"


class _StubVlm:
    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=512, temperature=0.0, top_p=0.8, top_k=20):
        self.calls.append({"messages": messages, "images_b64": list(images_b64)})
        txt = (
            self.replies.pop(0)
            if self.replies
            else '<thinking>tap</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,500]}}</tool_call>'
        )
        return MaiUiCompletion(text=txt)


class _FakeParamExtractor:
    def __init__(self, slots):
        self.slots = dict(slots)

    def reset(self):
        pass

    def ensure_goal_values(self, goal, **kw):
        return dict(self.slots)

    def map_fields(self, goal, visible_labels, used, **kw):
        return dict(self.slots)

    def pending_values(self, goal, used, **kw):
        from param_extractor import is_value_used

        return [v for v in self.slots.values() if not is_value_used(v, used)]


def _make_stub_agent(
    els,
    goal,
    sigs,
    prior=None,
    last_tap="",
    vlm_replies=None,
    rank_fn=None,
    param_extractor=None,
    max_steps=15,
):
    agent = amf.HopaAWAgentWithMaiFallback.__new__(amf.HopaAWAgentWithMaiFallback)
    agent.env = types.SimpleNamespace(hide_automation_ui=lambda: None)
    agent.bin = "unused"
    agent.max_steps = max_steps
    agent._max_steps = max_steps
    agent.auto_approve = False
    agent.scorer = None
    agent.mai_config = MaiUiConfig(confidence_threshold=0.30, min_margin=0.10, max_steps=max_steps)
    agent.telemetry_logger = None
    agent.vlm_only = False
    agent.vlm_client = _StubVlm(vlm_replies)
    agent.vlm_controller = MaiUiFallbackController(agent.vlm_client, config=agent.mai_config)
    agent.param_extractor = param_extractor
    agent._extracted_params = None
    agent.allow_commit = True
    agent._clipboard_text = ""
    agent._clipboard_loaded = False
    agent._tap_trace = []
    agent._tap_trace_prior_len = 0
    agent._last_step_was_vlm = False
    agent._vlm_sticky = False
    agent._vlm_sticky_reason = "unresolved_action"
    agent._current_run_id = "test-parity-hybrid"
    agent.state = p3.PolicyState()
    agent.state.allow_stuck_finish = False
    agent.tracker = skill_v1.Tracker()
    agent.rank_log = []
    agent.used = set()
    agent.unsupported = []
    agent.app = "example"

    dev = types.SimpleNamespace()
    dev.els = els
    dev.sigs = list(sigs)
    dev.prior = list(prior or [])
    dev.last_tap = last_tap
    dev.screen = (1080, 2400)
    dev._pending_vlm_type_coord = None
    dev.slider_target = None
    dev.screenshot = lambda: b"\x89PNG\r\n\x1a\n"
    dev.foreground = lambda: "com.example.app"
    dev.CAND_MODE = "raw"
    agent.dev = dev

    if rank_fn is not None:
        agent._rank = rank_fn
    return agent


class _CaptureStdin:
    def __init__(self):
        self.lines = []

    def write(self, s):
        self.lines.append(s)

    def flush(self):
        pass

    def close(self):
        pass


class AutoApproveRpcTests(unittest.TestCase):
    def test_hopa_rpc_run_sends_auto_approve_flag(self):
        for flag in (False, True):
            stdin_buf = _CaptureStdin()
            stdout_buf = io.StringIO(json.dumps({"event": "done", "body": {"answer": ""}}) + "\n")
            fake_proc = types.SimpleNamespace(
                stdin=stdin_buf,
                stdout=stdout_buf,
                stderr=io.StringIO(""),
                returncode=0,
                wait=lambda timeout=30: 0,
            )
            with mock.patch("hopa_rpc.subprocess.Popen", return_value=fake_proc):
                hopa_rpc.run(
                    "awbridge",
                    "Add expense",
                    device=object(),
                    scorer=lambda req: [],
                    text_source=lambda g, r: None,
                    answer_source=lambda g: "",
                    auto_approve=flag,
                )
            cmd = json.loads("".join(stdin_buf.lines).splitlines()[0])
            self.assertEqual(cmd["cmd"], "run")
            self.assertIn("auto_approve", cmd)
            self.assertIs(cmd["auto_approve"], flag)

    def test_agent_step_propagates_auto_approve_to_hopa_rpc(self):
        env = types.SimpleNamespace(hide_automation_ui=lambda: None, execute_action=lambda a: None)
        for flag in (False, True):
            agent = amf.HopaAWAgentWithMaiFallback(
                env,
                "awbridge",
                vlm_only=True,
                allow_mock_vlm=True,
                auto_approve=flag,
            )
            self.assertIs(agent.auto_approve, flag)
            with mock.patch("hopa_rpc.run", return_value={"done": {}, "events": [], "rc": 0}) as m_run:
                agent.step("Add expense")
            self.assertIs(m_run.call_args.kwargs["auto_approve"], flag)


class MaxStepsSyncTests(unittest.TestCase):
    def test_init_and_set_max_steps_sync_mai_config(self):
        env = types.SimpleNamespace(hide_automation_ui=lambda: None)
        agent = amf.HopaAWAgentWithMaiFallback(
            env,
            "awbridge",
            max_steps=25,
            vlm_only=True,
            allow_mock_vlm=True,
        )
        self.assertEqual(agent.max_steps, 25)
        self.assertEqual(agent.mai_config.max_steps, 25)

        agent.set_max_steps(42)
        self.assertEqual(agent.max_steps, 42)
        self.assertEqual(agent._max_steps, 42)
        self.assertEqual(agent.mai_config.max_steps, 42)

        run_task.bind_step_budget(agent, explicit_max_steps=None, default_min=15)
        agent.set_max_steps(60)
        self.assertEqual(agent.max_steps, 60)
        self.assertEqual(agent.mai_config.max_steps, 60)

        # VLM controller honors synced max_steps (does not cap at 15).
        dec_20 = agent.vlm_controller.decide(
            request_id="r1",
            goal="Create a timer",
            step=20,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
        )
        self.assertFalse(dec_20.get("stop"))

        dec_60 = agent.vlm_controller.decide(
            request_id="r1",
            goal="Create a timer",
            step=60,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
        )
        self.assertTrue(dec_60.get("stop"))
        self.assertEqual(dec_60.get("reason"), "max_steps_reached")


class StickyVlmHandoffTests(unittest.TestCase):
    def test_sticky_vlm_trigger_scoped_default(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        def build(els, goal):
            holder = {}

            def rank(req):
                a = holder["a"]
                a.state.coverage.append({"step": req["step"]})
                a.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v0": {}, "skill_v1": {}})
                return [9.0, p3.NEG]

            a = _make_stub_agent(els, goal, ["S0", "S1"], rank_fn=rank)
            holder["a"] = a
            return a

        # Default (unset): trigger-scoped. low_confidence on a non-form control screen
        # latches (ClockStopWatchRunning re-pause fix), but low_confidence on a form
        # screen (EditText) does NOT (SimpleSmsSend/Reply keep mmbert arbitration).
        clean_env = {k: v for k, v in os.environ.items() if k != "HOPA_MAI_UI_STICKY_VLM"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            agent = build([_Elem(text="Pause", bbox=[400, 1800, 680, 2000])], "Run the stopwatch.")
            self.assertEqual(agent._sticky_vlm_mode(), "trigger")
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "low_confidence"})
            self.assertTrue(agent._vlm_sticky)
            self.assertEqual(
                agent._timed_rank({"goal": "Run the stopwatch.", "step": 3, "candidates": cands}),
                {"fallback": True, "fallback_reason": "low_confidence"},
            )

            agent_form = build(
                [_Elem(hint="Message", cls="android.widget.EditText", editable=True)], "Send a text"
            )
            agent_form._vlm_decide({"goal": "Send a text", "step": 2, "reason": "low_confidence"})
            self.assertFalse(agent_form._vlm_sticky)

            # low_margin on a non-form control screen latches and preserves "low_margin"
            # as _vlm_sticky_reason, and _timed_rank clears last_max_node_score on fallback.
            agent_margin = build([_Elem(text="Pause", bbox=[400, 1800, 680, 2000])], "Run the stopwatch.")
            agent_margin.state.last_max_node_score = -12.0
            agent_margin._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "low_margin"})
            self.assertTrue(agent_margin._vlm_sticky)
            self.assertEqual(agent_margin._vlm_sticky_reason, "low_margin")
            self.assertEqual(
                agent_margin._timed_rank({"goal": "Run the stopwatch.", "step": 3, "candidates": cands}),
                {"fallback": True, "fallback_reason": "low_margin"},
            )
            self.assertIsNone(agent_margin.state.last_max_node_score)

        # "always": latch on any VLM invocation, even a form low_confidence.
        with mock.patch.dict(os.environ, {"HOPA_MAI_UI_STICKY_VLM": "1"}):
            self.assertEqual(agent._sticky_vlm_mode(), "always")
            agent_form._vlm_decide({"goal": "Send a text", "step": 3, "reason": "low_confidence"})
            self.assertTrue(agent_form._vlm_sticky)

        # "off": never latch, even on unresolved_action.
        with mock.patch.dict(os.environ, {"HOPA_MAI_UI_STICKY_VLM": "never"}):
            agent_off = build([_Elem(text="Pause", bbox=[400, 1800, 680, 2000])], "Run the stopwatch.")
            self.assertEqual(agent_off._sticky_vlm_mode(), "off")
            agent_off._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action"})
            self.assertFalse(agent_off._vlm_sticky)

    def test_step_resets_sticky_vlm_on_new_episode(self):
        env = types.SimpleNamespace(hide_automation_ui=lambda: None, execute_action=lambda a: None)
        agent = amf.HopaAWAgentWithMaiFallback(env, "awbridge", vlm_only=True, allow_mock_vlm=True)
        agent._vlm_sticky = True
        with mock.patch("hopa_rpc.run", return_value={"done": {}, "events": [], "rc": 0}):
            agent.step("Run the stopwatch.")
        self.assertFalse(agent._vlm_sticky)

    def test_sticky_vlm_preserves_skill_v0_slider_and_form_guard_pending_fills(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        with mock.patch.dict(os.environ, {"HOPA_MAI_UI_STICKY_VLM": "1"}):
            # 1. skill_v0 Settings toggle: _vlm_decide does not stick and _timed_rank yields to skill_v0.
            def rank_v0(req):
                agent_v0.state.coverage.append({"step": req["step"]})
                agent_v0.rank_log.append({
                    "step": req["step"],
                    "skill_v0": {"status": "active", "target": "bluetooth"},
                    "form_guard": {},
                    "skill_v1": {},
                })
                return [8.0, p3.NEG]

            agent_v0 = _make_stub_agent([_Elem(text="Bluetooth")], "Turn on Bluetooth.", ["S0"], rank_fn=rank_v0)
            agent_v0._timed_rank({"goal": "Turn on Bluetooth.", "step": 1, "candidates": cands})
            agent_v0._vlm_decide({"goal": "Turn on Bluetooth.", "step": 1, "reason": "low_confidence"})
            self.assertFalse(agent_v0._vlm_sticky)
            agent_v0._vlm_sticky = True  # even if set earlier (e.g. on launcher), active skill_v0 takes over
            self.assertEqual(agent_v0._timed_rank({"goal": "Turn on Bluetooth.", "step": 2, "candidates": cands}), [8.0, p3.NEG])

            # 2. slider_rule: while no SeekBar on screen, VLM stays sticky; once SeekBar appears, slider_rule takes over.
            seek = _Elem(cls="android.widget.SeekBar", bbox=[100, 400, 900, 500])

            def rank_slider(req):
                agent_sl.state.coverage.append({"step": req["step"]})
                agent_sl.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {}, "skill_v1": {}})
                return [1e6, p3.NEG]

            agent_sl = _make_stub_agent([_Elem(text="Display")], "Set brightness to min.", ["S0"], rank_fn=rank_slider)
            agent_sl._vlm_decide({"goal": "Set brightness to min.", "step": 1, "reason": "unresolved_action"})
            self.assertTrue(agent_sl._vlm_sticky)
            self.assertEqual(
                agent_sl._timed_rank({"goal": "Set brightness to min.", "step": 2, "candidates": cands}),
                {"fallback": True, "fallback_reason": "unresolved_action"},
            )
            agent_sl.dev.els = [seek]
            agent_sl.dev.slider_target = {"ref": "i0", "level": 0.0}
            self.assertEqual(agent_sl._timed_rank({"goal": "Set brightness to min.", "step": 3, "candidates": cands}), [1e6, p3.NEG])

            # 3. form_guard pending deterministic fill: yields when promote is non-empty, resumes sticky once filled.
            promote_map = {0: "Quarterly review"}

            def rank_fg(req):
                agent_fg.state.coverage.append({"step": req["step"]})
                agent_fg.rank_log.append({
                    "step": req["step"],
                    "skill_v0": {},
                    "form_guard": {"promote": dict(promote_map)},
                    "skill_v1": {},
                })
                return [1e6 if promote_map else 4.0, p3.NEG]

            agent_fg = _make_stub_agent(
                [_Elem(hint="Description", cls="android.widget.EditText", editable=True)],
                "Create event 'Team Sync' with description 'Quarterly review'.",
                ["S0"],
                rank_fn=rank_fg,
            )
            agent_fg._vlm_sticky = True
            self.assertEqual(
                agent_fg._timed_rank({"goal": "Create event 'Team Sync' with description 'Quarterly review'.", "step": 5, "candidates": cands}),
                [1e6, p3.NEG],
            )
            promote_map.clear()
            self.assertEqual(
                agent_fg._timed_rank({"goal": "Create event 'Team Sync' with description 'Quarterly review'.", "step": 6, "candidates": cands}),
                {"fallback": True, "fallback_reason": "unresolved_action"},
            )

    def test_sticky_vlm_preserves_cap_and_delete_verify_finish_gates(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        with mock.patch.dict(os.environ, {"HOPA_MAI_UI_STICKY_VLM": "1"}):
            # cap finish gate intact
            def rank_cap(req):
                agent.state.coverage.append({"step": req["step"], "stop": "cap"})
                agent.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {}, "skill_v1": {}})
                return [p3.NEG, 1e9]

            agent = _make_stub_agent([_Elem(text="1")], "Create a timer", ["S0"], rank_fn=rank_cap, max_steps=20)
            agent._vlm_sticky = True
            self.assertEqual(agent._timed_rank({"goal": "Create a timer", "step": 19, "candidates": cands}), [p3.NEG, 1e9])

            # delete_verify finish gate intact (both score>=1e6 and delete_probe holds)
            def rank_del(req):
                agent.state.coverage.append({"step": req["step"]})
                agent.rank_log.append({
                    "step": req["step"],
                    "skill_v0": {},
                    "form_guard": {},
                    "skill_v1": {"delete_probe": {"state": "holds"}},
                })
                return [1.0, 2.0]

            agent._rank = rank_del
            out_del = agent._timed_rank({"goal": "Delete the note foo.md", "step": 6, "candidates": cands})
            self.assertEqual(out_del[1], skill_v1.FINISH_PROMOTE)


class MarkorCreateNoteDialogOkTests(unittest.TestCase):
    def test_prepare_param_slots_suppresses_ok_commit_until_body_typed(self):
        goal = "Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: Ignorance is bliss."
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]
        pe = _FakeParamExtractor({"filename": "2023_01_26_wise_yacht.md", "body": "Ignorance is bliss."})

        # Case 1: Filename typed, tapped OK, editor EditText visible -> allow_commit suppressed.
        editor = _Elem(rid="net.gsantner.markor:id/document__fragment__edit__content_editor__highlighting_editor", editable=True)
        agent = _make_stub_agent(
            [editor],
            goal,
            ["S1", "S2"],
            prior=[
                {"action_type": "input_text", "text": "2023_01_26_wise_yacht.md"},
                {"action_type": "click", "x": 800, "y": 1400},
            ],
            last_tap="OK",
            param_extractor=pe,
        )
        agent.used = {"2023_01_26_wise_yacht.md"}
        agent._prepare_param_slots({"goal": goal, "step": 4, "candidates": cands})
        self.assertFalse(agent.allow_commit)

        # Case 2: Filename typed, tapped OK, editables temporarily empty -> STILL suppressed.
        agent.dev.els = [_Elem(text="Markor", editable=False)]
        agent._prepare_param_slots({"goal": goal, "step": 4, "candidates": cands})
        self.assertFalse(agent.allow_commit)

        # Case 3: Even without ParamExtractor (fallback goal trailing body), OK still suppressed before body typed.
        agent_no_pe = _make_stub_agent(
            [],
            goal,
            ["S1", "S2"],
            prior=[
                {"action_type": "input_text", "text": "2023_01_26_wise_yacht.md"},
                {"action_type": "click", "x": 800, "y": 1400},
            ],
            last_tap="OK",
            param_extractor=None,
        )
        agent_no_pe.used = {"2023_01_26_wise_yacht.md"}
        agent_no_pe._prepare_param_slots({"goal": goal, "step": 4, "candidates": cands})
        self.assertFalse(agent_no_pe.allow_commit)

        # Case 4: Once body IS typed, allow_commit is restored and commit finishes cleanly.
        agent.dev.prior.append({"action_type": "input_text", "text": "Ignorance is bliss."})
        agent.dev.prior.append({"action_type": "click", "x": 900, "y": 120})
        agent.dev.last_tap = "Save"
        agent.used.add("Ignorance is bliss.")
        agent._prepare_param_slots({"goal": goal, "step": 6, "candidates": cands})
        self.assertTrue(agent.allow_commit)

    def test_aw_policy_p3_blocks_ok_commit_when_markor_editor_visible(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish"}]
        ranker = lambda cs: {"node": [-1.0], "fixed": [p3.NEG] * 7}

        st = p3.PolicyState()
        st.typed_any = True
        st.last_action_kind = "tap"
        st.last_tap_label = "OK"

        # Markor editor node present -> OK is a dialog confirm, NOT a final commit.
        sc_editor = p3.rank_scores(
            {"candidates": cands, "step": 5},
            st,
            {"i0": {"node_text": "document__fragment__edit__content_editor__highlighting_editor", "tap_ok": True}},
            ranker,
            15,
            "markor",
        )
        self.assertEqual(sc_editor[1], p3.NEG)

        # Markor folder creation (list screen, no editor/Save) -> OK still commits.
        sc_folder = p3.rank_scores(
            {"candidates": cands, "step": 5},
            st,
            {"i0": {"node_text": "my_folder", "tap_ok": True}},
            ranker,
            15,
            "markor",
        )
        self.assertEqual(sc_folder[1], 1e9)


class HarnessSkillUpgradesTests(unittest.TestCase):
    def test_vlm_coordinate_tap_snaps_labels_prior_and_preserves_seekbar(self):
        import aw_agent_p3_fix1 as aw_dev
        from mai_ui_fallback import format_prior_actions, snap_point_to_element

        drawer_btn = _Elem(
            desc="Open navigation drawer",
            rid="com.example.app:id/nav_drawer",
            cls="android.widget.ImageButton",
            bbox=[10, 40, 118, 130],
        )
        seekbar = _Elem(
            rid="com.example.app:id/seek",
            cls="android.widget.SeekBar",
            bbox=[100, 500, 900, 600],
        )
        env = types.SimpleNamespace(
            logical_screen_size=(1080, 2400),
            controller=object(),
            foreground_activity_name="com.example.app/.MainActivity",
            hide_automation_ui=lambda: None,
        )
        dev = amf.AWDeviceWithScreenshot(env)
        dev.sigs = ["S0"]
        dev.els = [drawer_btn, seekbar]

        # 1. Ref tap records label in side-channel prior_labels without polluting dev.prior (mmbert schema).
        with mock.patch("aw_agent_p3_fix1.actuation.execute_adb_action"):
            dev.tap("i0", None, None)
        self.assertEqual(dev.last_tap, "Open navigation drawer")
        self.assertNotIn("label", dev.prior[-1])
        self.assertEqual(dev.prior_labels[len(dev.prior) - 1], "Open navigation drawer")

        # 2. VLM coordinate tap near drawer button snaps to center (64, 85), sets last_tap & prior_labels.
        dev.last_tap = ""
        with mock.patch("aw_agent_p3_fix1.actuation.execute_adb_action") as m_act:
            dev.tap(None, 55, 75)
        self.assertEqual(m_act.call_args[0][0].x, 64)
        self.assertEqual(m_act.call_args[0][0].y, 85)
        self.assertEqual(dev.last_tap, "Open navigation drawer")
        self.assertEqual(dev.last_tap_rid, "com.example.app:id/nav_drawer")
        self.assertNotIn("label", dev.prior[-1])
        self.assertEqual(dev.prior_labels[len(dev.prior) - 1], "Open navigation drawer")
        self.assertIn("click(64,85) 'Open navigation drawer'", format_prior_actions(dev.prior, prior_labels=dev.prior_labels))

        # 3. Coordinate tap on SeekBar preserves exact coordinates and clears stale last_tap.
        with mock.patch("aw_agent_p3_fix1.actuation.execute_adb_action") as m_seek:
            dev.tap(None, 220, 550)
        self.assertEqual(m_seek.call_args[0][0].x, 220)
        self.assertEqual(m_seek.call_args[0][0].y, 550)
        self.assertIsNone(dev.last_tap)
        self.assertNotIn("label", dev.prior[-1])
        self.assertNotIn(len(dev.prior) - 1, dev.prior_labels)

        # 4. Coordinate tap on empty background clears last_tap and omits label.
        dev.last_tap = "OK"
        with mock.patch("aw_agent_p3_fix1.actuation.execute_adb_action"):
            dev.tap(None, 950, 2200)
        self.assertIsNone(dev.last_tap)
        self.assertNotIn("label", dev.prior[-1])
        self.assertNotIn(len(dev.prior) - 1, dev.prior_labels)
        self.assertTrue(callable(snap_point_to_element))

    def test_device_type_verifies_clear_and_taps_pending_vlm_coord(self):
        import aw_agent_p3_fix1 as aw_dev

        # 1. Residual text left after Ctrl+A+DEL triggers MOVE_END + DEL before type_text.
        fname = _Elem(
            text="Untitled.md",
            hint="Name",
            rid="net.gsantner.markor:id/file_name",
            cls="android.widget.EditText",
            bbox=[100, 900, 980, 1020],
            editable=True,
        )
        leftover_el = _Elem(
            text=".md",
            hint="Name",
            rid="net.gsantner.markor:id/file_name",
            cls="android.widget.EditText",
            bbox=[100, 900, 980, 1020],
            editable=True,
        )
        env = types.SimpleNamespace(
            logical_screen_size=(1080, 2400),
            controller=object(),
            get_state=mock.Mock(return_value=types.SimpleNamespace(ui_elements=[leftover_el])),
        )
        dev = aw_dev.AWDevice(env)
        dev.sigs = ["S0"]
        dev.els = [fname]
        with mock.patch("aw_agent_p3_fix1.adb_utils.tap_screen") as m_tap, \
             mock.patch("aw_agent_p3_fix1.adb_utils.issue_generic_request") as m_req, \
             mock.patch("aw_agent_p3_fix1.adb_utils.type_text") as m_type, \
             mock.patch("aw_agent_p3_fix1.time.sleep"):
            dev.type("todo.md", "i0")

        m_tap.assert_called_once_with(540, 960, env.controller)
        self.assertEqual(m_req.call_count, 2)
        self.assertEqual(m_req.call_args_list[0][0][0], ["shell", "input", "keycombination", "113", "29", "&&", "input", "keyevent", "67"])
        followup_cmd = m_req.call_args_list[1][0][0]
        self.assertEqual(followup_cmd[:4], ["shell", "input", "keyevent", "123"])
        self.assertEqual(followup_cmd.count("67"), 3)  # len(".md") == 3
        m_type.assert_called_once_with("todo.md", env.controller, timeout_sec=10)
        self.assertEqual(dev._last_type_info["ref"], "i0")
        self.assertEqual(dev._last_type_info["label"], "Name")
        self.assertEqual(dev._last_type_info["text"], "todo.md")

        # 2. AWDeviceWithScreenshot.type taps _pending_vlm_type_coord when no EditText ref resolves.
        env_no_state = types.SimpleNamespace(logical_screen_size=(1080, 2400), controller=object())
        dev_ws = amf.AWDeviceWithScreenshot(env_no_state)
        dev_ws.sigs = ["S0"]
        dev_ws.els = []
        dev_ws._pending_vlm_type_coord = [320, 480]
        with mock.patch("aw_agent_p3_fix1.adb_utils.tap_screen") as m_tap2, \
             mock.patch("aw_agent_p3_fix1.adb_utils.type_text") as m_type2, \
             mock.patch("aw_agent_p3_fix1.time.sleep"):
            dev_ws.type("hello", None)
        m_tap2.assert_called_once_with(320, 480, env_no_state.controller)
        m_type2.assert_called_once_with("hello", env_no_state.controller, timeout_sec=10)
        self.assertIsNone(dev_ws._pending_vlm_tap_xy)

    def test_vlm_decide_passes_post_type_feedback_focus_hint_and_sync_external_step(self):
        # 1. post_type_feedback when previous step was type (reads freshly observed dev.els).
        title_box = _Elem(
            text="wrong.md",
            hint="Title",
            rid="com.example.app:id/title",
            cls="android.widget.EditText",
            bbox=[50, 200, 900, 320],
            editable=True,
        )
        title_box.is_focused = True
        agent = _make_stub_agent(
            [title_box],
            "Create a note",
            ["S0", "S1"],
            prior=[{"action_type": "input_text", "text": "todo.md"}],
        )
        agent.dev._last_type_info = {
            "ref": "i0",
            "label": "Title",
            "text": "todo.md",
            "rid": "com.example.app:id/title",
            "bbox": [50, 200, 900, 320],
        }
        seen_decide = []
        orig_decide = agent.vlm_controller.decide

        def spy_decide(*args, **kwargs):
            seen_decide.append(dict(kwargs))
            return orig_decide(*args, **kwargs)

        agent.vlm_controller.decide = spy_decide
        agent._vlm_decide({"goal": "Create a note", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertIn("Typed into 'Title'; field now reads 'wrong.md'.", seen_decide[-1]["post_type_feedback"])
        self.assertNotIn("focus_hint", seen_decide[-1])
        self.assertIn(
            "Typed into 'Title'; field now reads 'wrong.md'.",
            agent.vlm_client.calls[-1]["messages"][-1]["content"],
        )

        # 2. focus_hint when previous click hit an already-focused empty EditText & sigs unchanged.
        empty_box = _Elem(
            text="",
            hint="Title",
            rid="com.example.app:id/title",
            cls="android.widget.EditText",
            bbox=[50, 200, 900, 320],
            editable=True,
        )
        empty_box.is_focused = True
        agent.dev.els = [empty_box]
        agent.dev.sigs = ["S1", "S1"]
        agent.dev.prior = [{"action_type": "click", "x": 475, "y": 260}]
        agent.dev._last_tap_focus_info = {
            "ref": "i0",
            "label": "Title",
            "was_focused_empty_editable": True,
        }
        agent._vlm_decide({"goal": "Create a note", "step": 3, "reason": "unresolved_action", "screen_hash": "H2"})
        self.assertIn("'Title' is already focused and empty", seen_decide[-1]["focus_hint"])
        self.assertIn(
            "'Title' is already focused and empty",
            agent.vlm_client.calls[-1]["messages"][-1]["content"],
        )

        # 3. _timed_rank calls sync_external_step on non-fallback return and clears last_max_node_score on fallback.
        agent2 = _make_stub_agent([empty_box], "Create a note", ["S1"])
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        def rank_ok(req):
            cov = {"step": req["step"]}
            if len(agent2.dev.sigs) >= 3 and len(set(agent2.dev.sigs[-3:])) == 1:
                cov["stuck"] = True
            agent2.state.coverage.append(cov)
            agent2.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {}, "skill_v1": {}})
            agent2.state.last_max_node_score = -1.5
            return [5.0, p3.NEG]

        agent2._rank = rank_ok
        agent2.vlm_controller._last_screen_hash = "H1"
        orig_sync = agent2.vlm_controller.sync_external_step
        sync_calls = []

        def spy_sync(**kw):
            sync_calls.append(kw)
            return orig_sync(**kw)

        agent2.vlm_controller.sync_external_step = spy_sync
        out = agent2._timed_rank({"goal": "Create a note", "step": 4, "candidates": cands, "app": "com.example.app"})
        self.assertEqual(out, [5.0, p3.NEG])
        self.assertEqual(
            sync_calls,
            [{"screen_hash": "S1", "elements": agent2.dev.els, "foreground_pkg": "com.example.app"}],
        )
        self.assertEqual(agent2.vlm_controller._last_screen_hash, "S1")
        self.assertEqual(agent2.state.last_max_node_score, -1.5)

        # Returning to VLM on H1 after external mmbert step must NOT trigger false unchanged_screen.
        agent2._vlm_decide({"goal": "Create a note", "step": 5, "reason": "low_confidence", "screen_hash": "H1"})
        self.assertNotIn("The screen did not change", agent2.vlm_client.calls[-1]["messages"][-1]["content"])

        # Fallback path clears last_max_node_score.
        agent2.dev.sigs = ["S1", "S1", "S1"]
        fb = agent2._timed_rank({"goal": "Create a note", "step": 6, "candidates": cands})
        self.assertTrue(fb["fallback"])
        self.assertIsNone(agent2.state.last_max_node_score)


class Phase1AppSkillHybridHooksTests(unittest.TestCase):
    def setUp(self):
        # These tests exercise app-specific hint/veto/routing branches, which are now
        # gated on the non-generic flag (default OFF). Enable it so they keep testing
        # the flag-ON behavior; NonGenericFlagGatingTests covers the OFF path.
        self._orig_env = {
            k: os.environ.get(k) for k in ("HOPA_NON_GENERIC", "HOPA_APP_SKILLS")
        }
        os.environ["HOPA_NON_GENERIC"] = "1"
        os.environ.pop("HOPA_APP_SKILLS", None)

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_app_skill_card_passed_to_vlm_and_disabled_by_env(self):
        goal = "Run the stopwatch."
        pause_btn = _Elem(text="Start", bbox=[400, 1800, 680, 2000])
        agent = _make_stub_agent([pause_btn], goal, ["S0", "S1"])
        agent.dev.foreground = lambda: "com.google.android.deskclock"

        with mock.patch.dict(os.environ, {"HOPA_APP_SKILLS": "1"}):
            sys_before = agent.vlm_controller.build_messages(goal, "")[0][0]["content"]
            agent._vlm_decide({"goal": goal, "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
            msgs = agent.vlm_client.calls[-1]["messages"]
            self.assertEqual(msgs[0]["content"], sys_before)
            self.assertIn("App guide (clock):", msgs[-1]["content"])

        with mock.patch.dict(os.environ, {"HOPA_APP_SKILLS": "0"}):
            agent._vlm_decide({"goal": goal, "step": 3, "reason": "unresolved_action", "screen_hash": "H2"})
            msgs_off = agent.vlm_client.calls[-1]["messages"]
            self.assertNotIn("App guide (", msgs_off[-1]["content"])

    def test_vlm_first_clock_and_markor_delete_routing(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "open_app", "id": "open_app"}, {"kind": "finish", "id": "finish"}]

        # 1. Clock (vlm_first=True): step 0 stays on open_app; step 1 routes to VLM.
        def rank_clock(req):
            a = agent_clk
            a.state.coverage.append({"step": req["step"]})
            a.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {}, "skill_v1": {}})
            return [p3.NEG, 1e8, p3.NEG] if req["step"] == 0 else [8.0, p3.NEG, p3.NEG]

        agent_clk = _make_stub_agent([_Elem(text="Start")], "Create a timer for 5 minutes.", ["S0"], rank_fn=rank_clock)
        agent_clk.app = "clock"
        agent_clk.dev.foreground = lambda: "com.google.android.deskclock"
        with mock.patch.dict(os.environ, {"HOPA_APP_SKILLS": "1"}):
            out0 = agent_clk._timed_rank({"goal": "Create a timer for 5 minutes.", "step": 0, "candidates": cands})
            self.assertEqual(out0[1], 1e8)
            out1 = agent_clk._timed_rank({"goal": "Create a timer for 5 minutes.", "step": 1, "candidates": cands})
            self.assertEqual(out1, {"fallback": True, "fallback_reason": "unresolved_action"})

        # 2. Markor delete stalled at step >= 3 without dialog/delete tap -> routes to VLM.
        def rank_mk(req):
            agent_mk.state.coverage.append({"step": req["step"]})
            agent_mk.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {}, "skill_v1": {"dialog": {"active": False}}})
            return [6.0, p3.NEG, p3.NEG]

        agent_mk = _make_stub_agent([_Elem(text="foo.md")], "Delete the note named foo.md in Markor", ["S1"], rank_fn=rank_mk)
        agent_mk.app = "markor"
        agent_mk.dev.foreground = lambda: "net.gsantner.markor"
        self.assertEqual(
            agent_mk._timed_rank({"goal": "Delete the note named foo.md in Markor", "step": 3, "candidates": cands}),
            {"fallback": True, "fallback_reason": "unresolved_action"},
        )

    def test_sticky_vlm_ignores_search_and_picker_editables(self):
        goal = "Delete the event 'Team Sync' in Simple Calendar Pro"
        search_bar = _Elem(
            hint="Search",
            rid="com.simplemobiletools.calendar.pro:id/top_toolbar_search",
            cls="android.widget.EditText",
            editable=True,
        )
        picker_input = _Elem(
            hint="Hour",
            rid="com.simplemobiletools.calendar.pro:id/material_timepicker_hour",
            cls="android.widget.EditText",
            editable=True,
        )
        agent = _make_stub_agent([search_bar, picker_input], goal, ["S0", "S1"])
        clean_env = {k: v for k, v in os.environ.items() if k != "HOPA_MAI_UI_STICKY_VLM"}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            agent._vlm_decide({"goal": goal, "step": 3, "reason": "low_confidence"})
            self.assertTrue(agent._vlm_sticky)

    def test_prepare_param_slots_guards_multi_item_category_playlist_and_calendar_end_time(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        # 1. ExpenseAddMultiple: multi-item array not all typed -> allow_commit=False on SAVE.
        from param_extractor import ParamExtractor

        class _PeLlm:
            def __init__(self, reply):
                self.reply = reply
            def complete(self, messages, images_b64, max_tokens=128, temperature=0.0):
                return MaiUiCompletion(text=self.reply)

        exp_goal = "Add expenses: Coffee $67.41 (Health Care), Lunch $10.14 (Food)."
        pe_multi = ParamExtractor(_PeLlm('{"name": ["Coffee", "Lunch"], "amount_dollars": ["67.41", "10.14"], "category": ["Health Care", "Food"]}'))
        agent_exp = _make_stub_agent(
            [],
            exp_goal,
            ["S1", "S2"],
            prior=[{"action_type": "input_text", "text": "Coffee"}, {"action_type": "input_text", "text": "67.41"}, {"action_type": "click", "x": 500, "y": 900}],
            last_tap="SAVE",
            param_extractor=pe_multi,
        )
        agent_exp.app = "pro expense"
        agent_exp.dev.foreground = lambda: "com.arduia.expense"
        agent_exp.dev.prior_labels = {2: "SAVE"}
        agent_exp.used = {"Coffee", "67.41"}
        agent_exp._prepare_param_slots({"goal": exp_goal, "step": 4, "candidates": cands})
        self.assertFalse(agent_exp.allow_commit)

        # 2. ExpenseAddSingle: category chip not tapped -> allow_commit=False; once tapped -> True.
        single_goal = "Add an expense Coffee for $12.50 under Health Care in Pro Expense."
        pe_single = _FakeParamExtractor({"name": "Coffee", "amount": "12.50", "category": "Health Care"})
        agent_single = _make_stub_agent(
            [],
            single_goal,
            ["S1", "S2"],
            prior=[{"action_type": "input_text", "text": "Coffee"}, {"action_type": "input_text", "text": "12.50"}, {"action_type": "click", "x": 500, "y": 900}],
            last_tap="SAVE",
            param_extractor=pe_single,
        )
        agent_single.app = "pro expense"
        agent_single.dev.foreground = lambda: "com.arduia.expense"
        agent_single.dev.prior_labels = {2: "SAVE"}
        agent_single.used = {"Coffee", "12.50"}
        agent_single._prepare_param_slots({"goal": single_goal, "step": 4, "candidates": cands})
        self.assertFalse(agent_single.allow_commit)
        agent_single.dev.prior_labels = {2: "Health Care", 3: "SAVE"}
        agent_single._prepare_param_slots({"goal": single_goal, "step": 4, "candidates": cands})
        self.assertTrue(agent_single.allow_commit)

        # 3. RetroCreatePlaylist: "Create" tapped before adding songs -> allow_commit=False.
        retro_goal = "Create a playlist named Chill Mix and add songs Song A, Song B, Song C in Retro Music."
        agent_retro = _make_stub_agent(
            [],
            retro_goal,
            ["S1", "S2"],
            prior=[{"action_type": "input_text", "text": "Chill Mix"}, {"action_type": "click", "x": 700, "y": 1300}],
            last_tap="Create",
            param_extractor=_FakeParamExtractor({"name": "Chill Mix"}),
        )
        agent_retro.app = "retro music"
        agent_retro.dev.foreground = lambda: "code.name.monkey.retromusic"
        agent_retro.dev.prior_labels = {1: "Create"}
        agent_retro.used = {"Chill Mix"}
        agent_retro._prepare_param_slots({"goal": retro_goal, "step": 5, "candidates": cands})
        self.assertFalse(agent_retro.allow_commit)

        # 4. SimpleCalendarAddOneEvent: end_time (14:00) not reflected -> allow_commit=False; reflected -> True.
        cal_goal = "Create a calendar event Team Sync at 13:00 lasting 60 mins."
        agent_cal = _make_stub_agent(
            [_Elem(text="13:00"), _Elem(text="13:30")],
            cal_goal,
            ["S1", "S2"],
            prior=[{"action_type": "input_text", "text": "Team Sync"}, {"action_type": "click", "x": 900, "y": 120}],
            last_tap="Save",
            param_extractor=_FakeParamExtractor({"title": "Team Sync", "start_time": "13:00", "duration": "60 mins"}),
        )
        agent_cal.app = "simple calendar pro"
        agent_cal.dev.foreground = lambda: "com.simplemobiletools.calendar.pro"
        agent_cal.used = {"Team Sync"}
        agent_cal._prepare_param_slots({"goal": cal_goal, "step": 6, "candidates": cands})
        self.assertFalse(agent_cal.allow_commit)
        agent_cal.dev.els = [_Elem(text="13:00"), _Elem(text="14:00")]
        agent_cal._prepare_param_slots({"goal": cal_goal, "step": 6, "candidates": cands})
        self.assertTrue(agent_cal.allow_commit)

    def test_markor_add_note_header_routes_to_vlm_and_negative_commit_checks_phone_label(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        # 1. MarkorAddNoteHeader: non-empty multiline editor routes to VLM instead of form_guard overwrite.
        editor = _Elem(
            text="Existing line 1\nExisting line 2",
            rid="net.gsantner.markor:id/document__fragment__edit__content_editor",
            cls="android.widget.EditText",
            bbox=[0, 200, 1080, 1800],
            editable=True,
        )
        def rank_hdr(req):
            agent_hdr.state.coverage.append({"step": req["step"]})
            agent_hdr.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {"promote": {0: "# Header"}}, "skill_v1": {}})
            return [1e6, p3.NEG]

        agent_hdr = _make_stub_agent([editor], "Add the header '# Top' to the top of note.md in Markor", ["S1"], rank_fn=rank_hdr)
        agent_hdr.app = "markor"
        agent_hdr.dev.foreground = lambda: "net.gsantner.markor"
        self.assertEqual(
            agent_hdr._timed_rank({"goal": "Add the header '# Top' to the top of note.md in Markor", "step": 3, "candidates": cands}),
            {"fallback": True, "fallback_reason": "unresolved_action"},
        )

        # 2. ContactsNewContactDraft: extracted phone_label ("Work") must appear in els before finishing.
        goal_c = "Create a new contact for Hugo Pereira. Work phone +13920741751. Do NOT hit save."
        fn = _Elem(text="Hugo", hint="First name", editable=True)
        ln = _Elem(text="Pereira", hint="Last name", editable=True)
        ph = _Elem(text="+13920741751", hint="Phone", editable=True)
        lbl_mobile = _Elem(text="Mobile", editable=False)
        agent_c = _make_stub_agent(
            [fn, ln, ph, lbl_mobile],
            goal_c,
            ["S1"],
            prior=[{"action_type": "input_text", "text": t} for t in ("Hugo", "Pereira", "+13920741751")],
            param_extractor=_FakeParamExtractor({"first_name": "Hugo", "last_name": "Pereira", "phone": "+13920741751", "phone_label": "Work"}),
        )
        agent_c.used = {"Hugo", "Pereira", "+13920741751"}
        agent_c._extracted_params = {"first_name": "Hugo", "last_name": "Pereira", "phone": "+13920741751", "phone_label": "Work"}
        self.assertFalse(agent_c._is_negative_commit_draft_satisfied(goal_c, {}))

        agent_c.dev.els = [fn, ln, ph, _Elem(text="Work", editable=False)]
        self.assertTrue(agent_c._is_negative_commit_draft_satisfied(goal_c, {}))

    def test_round2_category_name_multi_save_clock_stopwatch_contacts_and_files_hints(self):
        import form_guard
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        # 1. "category_name" blocks commit until tapped in prior_labels (ExpenseAddSingle).
        goal_single = "Add an expense Coffee for $12.50 under Health Care in Pro Expense."
        agent_s = _make_stub_agent(
            [],
            goal_single,
            ["S1", "S2"],
            prior=[{"action_type": "input_text", "text": "Coffee"}, {"action_type": "input_text", "text": "12.50"}, {"action_type": "click", "x": 500, "y": 900}],
            last_tap="SAVE",
            param_extractor=_FakeParamExtractor({"name": "Coffee", "amount": "12.50", "category_name": "Health Care"}),
        )
        agent_s.app = "pro expense"
        agent_s.dev.foreground = lambda: "com.arduia.expense"
        agent_s.dev.prior_labels = {2: "SAVE"}
        agent_s.used = {"Coffee", "12.50"}
        agent_s._prepare_param_slots({"goal": goal_single, "step": 4, "candidates": cands})
        self.assertFalse(agent_s.allow_commit)

        # VLM on form screen sees strong Category NOT-selected hint + chip coords when "Health Care" is off-screen.
        agent_s.dev.els = [
            _Elem(text="Coffee", hint="Name", editable=True),
            _Elem(text="Food", rid="com.arduia.expense:id/cd_category", bbox=(450, 750, 630, 850)),
            _Elem(text="SAVE"),
        ]
        agent_s._vlm_decide({"goal": goal_single, "step": 4, "reason": "unresolved_action", "screen_hash": "H1"})
        vlm_prompt = agent_s.vlm_client.calls[-1]["messages"][-1]["content"]
        self.assertIn("Category 'Health Care' is NOT selected yet", vlm_prompt)
        self.assertIn("swipe left horizontally on the category chip row around [500, 333]", vlm_prompt)

        agent_s.dev.els = [_Elem(text="Coffee", editable=False)]
        agent_s.dev.prior_labels = {2: "Health Care", 3: "SAVE"}
        agent_s._prepare_param_slots({"goal": goal_single, "step": 5, "candidates": cands})
        self.assertTrue(agent_s.allow_commit)

        # 2. Multi-save guard: even when items are in used, < multi_count SAVE clicks keeps allow_commit=False.
        goal_multi = "Add expenses: Coffee $67.41, Lunch $10.14, Flight $118.93 in Pro Expense."
        pe_multi = _FakeParamExtractor({"name": "Coffee", "amount": "67.41"})
        pe_multi._multi_item_count = 3
        agent_m = _make_stub_agent(
            [],
            goal_multi,
            ["S1", "S2"],
            prior=[
                {"action_type": "input_text", "text": "Coffee"},
                {"action_type": "click", "x": 500, "y": 900},
                {"action_type": "input_text", "text": "Lunch"},
                {"action_type": "click", "x": 500, "y": 900},
            ],
            last_tap="SAVE",
            param_extractor=pe_multi,
        )
        agent_m.app = "pro expense"
        agent_m.dev.foreground = lambda: "com.arduia.expense"
        agent_m.used = {"Coffee", "67.41"}
        agent_m.dev.prior_labels = {1: "SAVE", 3: "SAVE"}  # only 2 saves < 3
        agent_m._prepare_param_slots({"goal": goal_multi, "step": 6, "candidates": cands})
        self.assertFalse(agent_m.allow_commit)

        agent_m.dev.prior.append({"action_type": "click", "x": 500, "y": 900})
        agent_m.dev.prior_labels[4] = "SAVE"  # 3 saves == 3
        agent_m._prepare_param_slots({"goal": goal_multi, "step": 8, "candidates": cands})
        self.assertTrue(agent_m.allow_commit)

        # 3. Clock Stopwatch focus_hint: Pause (running) vs Start (paused).
        goal_sw = "Run the stopwatch."
        agent_sw = _make_stub_agent([_Elem(text="Pause", bbox=[400, 1800, 680, 2000])], goal_sw, ["S0", "S1"])
        agent_sw.dev.foreground = lambda: "com.google.android.deskclock"
        agent_sw._vlm_decide({"goal": goal_sw, "step": 2, "reason": "unresolved_action", "screen_hash": "H_SW1"})
        sw_msg_running = agent_sw.vlm_client.calls[-1]["messages"][-1]["content"]
        self.assertIn("Stopwatch button currently reads 'Pause', meaning it IS RUNNING right now", sw_msg_running)

        agent_sw.dev.els = [_Elem(text="Start", bbox=[400, 1800, 680, 2000])]
        agent_sw._vlm_decide({"goal": goal_sw, "step": 3, "reason": "unresolved_action", "screen_hash": "H_SW2"})
        sw_msg_paused = agent_sw.vlm_client.calls[-1]["messages"][-1]["content"]
        self.assertIn("Stopwatch button currently reads 'Start' (PAUSED)", sw_msg_paused)

        # 4. Contacts dropdown field excluded from sticky check + Pending selection hint for Work.
        goal_c = "Create a new contact for Hugo Pereira. Work phone +13920741751. Do NOT hit save."
        dropdown = _Elem(
            text="Mobile",
            hint="Mobile Phone Label",
            cls="android.widget.Spinner",
            editable=True,
        )
        agent_dd = _make_stub_agent([dropdown], goal_c, ["S0", "S1"])
        agent_dd._extracted_params = {"phone_label": "Work"}
        self.assertTrue(agent_dd._should_latch_sticky({"goal": goal_c, "reason": "low_confidence"}))
        agent_dd._vlm_decide({"goal": goal_c, "step": 3, "reason": "low_confidence", "screen_hash": "H_DD"})
        self.assertIn("Pending selection: tap/select 'Work'", agent_dd.vlm_client.calls[-1]["messages"][-1]["content"])

        # 5. FilesDeleteFile prefix disambiguation hint when both exact & edited_<target> appear.
        goal_del = "Delete the file q2a8_fancy_banana.mp3 from Files"
        agent_del = _make_stub_agent(
            [
                _Elem(text="edited_q2a8_fancy_banana.mp3", bbox=[50, 400, 900, 500]),
                _Elem(text="q2a8_fancy_banana.mp3", bbox=[50, 520, 900, 620]),
            ],
            goal_del,
            ["S0", "S1"],
        )
        agent_del._vlm_decide({"goal": goal_del, "step": 4, "reason": "unresolved_action", "screen_hash": "H_DEL"})
        del_msg = agent_del.vlm_client.calls[-1]["messages"][-1]["content"]
        self.assertIn("Important: tap ONLY the exact target 'q2a8_fancy_banana.mp3'", del_msg)
        self.assertIn("edited_q2a8_fancy_banana.mp3", del_msg)

    def test_contacts_draft_requires_selected_dropdown_not_open_popup_and_markor_ood(self):
        # 1. Open dropdown popup ("Work" option visible in list) while Spinner still says "Mobile"
        # must NOT satisfy _is_negative_commit_draft_satisfied.
        goal_c = "Create a new contact for Hugo Pereira, phone +13920741751, label Work. Do not save."
        fn = _Elem(text="Hugo", hint="First name", editable=True)
        spinner_mobile = _Elem(text="Mobile", hint="Mobile Phone Label", cls="android.widget.Spinner", editable=True)
        popup_work = _Elem(text="Work", cls="android.widget.TextView", editable=False)
        agent_dd = _make_stub_agent(
            [fn, spinner_mobile, popup_work],
            goal_c,
            ["S0", "S1"],
            prior=[{"action_type": "input_text", "text": "Hugo"}],
            param_extractor=_FakeParamExtractor({"first_name": "Hugo", "phone_label": "Work"}),
        )
        agent_dd.used = {"Hugo"}
        self.assertFalse(agent_dd._is_negative_commit_draft_satisfied(goal_c, {"promote": {}}, step_idx=5))

        # Once Spinner text updates to "Work", draft is satisfied cleanly.
        spinner_work = _Elem(text="Work", hint="Mobile Phone Label", cls="android.widget.Spinner", editable=True)
        agent_dd.dev.els = [fn, spinner_work]
        self.assertTrue(agent_dd._is_negative_commit_draft_satisfied(goal_c, {"promote": {}}, step_idx=6))

        # 2. Markor editor with OOD last_max_node_score (-16.17 < -15.0) and no pending fill routes to VLM.
        goal_mk = "Create a new note in Markor named a.md with text: hello"
        agent_mk = _make_stub_agent(
            [_Elem(text="hello", editable=True), _Elem(text="Save", rid="net.gsantner.markor:id/action_save")],
            goal_mk,
            ["S0", "S1"],
            param_extractor=_FakeParamExtractor({"filename": "a.md", "body": "hello"}),
        )
        agent_mk.dev.foreground = lambda: "net.gsantner.markor"
        agent_mk.state.last_max_node_score = -16.17
        agent_mk._rank = lambda req: [-16.17, -18.2, -19.0] + [-19.5] * 8
        agent_mk.rank_log.append({"form_guard": {"promote": {}}, "skill_v0": {}, "skill_v1": {}})
        res_mk = agent_mk._timed_rank({
            "goal": goal_mk, "step": 5,
            "candidates": [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish", "id": "finish"}],
        })
        self.assertEqual(res_mk, {"fallback": True, "fallback_reason": "unresolved_action"})


class NonGenericFlagGatingTests(unittest.TestCase):
    """HOPA_NON_GENERIC (default OFF) gates the app-specific hint/veto/routing branches."""

    @staticmethod
    def _flag_clean_env():
        return {k: v for k, v in os.environ.items() if k not in ("HOPA_NON_GENERIC", "HOPA_APP_SKILLS")}

    def test_resolve_active_skill_transitively_gated_by_flag(self):
        goal = "Run the stopwatch."

        def build():
            agent = _make_stub_agent([_Elem(text="Start", bbox=[400, 1800, 680, 2000])], goal, ["S0", "S1"])
            agent.dev.foreground = lambda: "com.google.android.deskclock"
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            self.assertIsNone(build()._resolve_active_skill(goal))

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            skill = build()._resolve_active_skill(goal)
            self.assertIsNotNone(skill)
            self.assertEqual(skill.name, "clock")

    def test_clock_stopwatch_hint_gated_by_flag(self):
        goal = "Run the stopwatch."
        pause_btn = _Elem(text="Pause", bbox=[400, 1800, 680, 2000])

        def build():
            agent = _make_stub_agent([pause_btn], goal, ["S0", "S1"])
            agent.dev.foreground = lambda: "com.google.android.deskclock"
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            agent = build()
            agent._vlm_decide({"goal": goal, "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
            content = agent.vlm_client.calls[-1]["messages"][-1]["content"]
            self.assertNotIn("Stopwatch button currently reads", content)

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            agent = build()
            agent._vlm_decide({"goal": goal, "step": 2, "reason": "unresolved_action", "screen_hash": "H2"})
            content = agent.vlm_client.calls[-1]["messages"][-1]["content"]
            self.assertIn("Stopwatch button currently reads 'Pause', meaning it IS RUNNING right now", content)

    def test_pro_expense_category_chip_hint_gated_by_flag(self):
        goal = "Add an expense Coffee for $12.50 under Health Care in Pro Expense."

        def build():
            agent = _make_stub_agent(
                [_Elem(text="Coffee", hint="Name", editable=True), _Elem(text="SAVE")],
                goal,
                ["S1", "S2"],
            )
            agent.app = "pro expense"
            agent.dev.foreground = lambda: "com.arduia.expense"
            agent._extracted_params = {"category_name": "Health Care"}
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            agent = build()
            agent._vlm_decide({"goal": goal, "step": 4, "reason": "unresolved_action", "screen_hash": "H1"})
            content = agent.vlm_client.calls[-1]["messages"][-1]["content"]
            self.assertNotIn("Category 'Health Care' is NOT selected yet", content)

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            agent = build()
            agent._vlm_decide({"goal": goal, "step": 4, "reason": "unresolved_action", "screen_hash": "H2"})
            content = agent.vlm_client.calls[-1]["messages"][-1]["content"]
            self.assertIn("Category 'Health Care' is NOT selected yet", content)

    def test_playlist_create_veto_gated_by_flag(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]
        retro_goal = "Create a playlist named Chill Mix and add songs Song A, Song B, Song C in Retro Music."

        def build():
            agent = _make_stub_agent(
                [],
                retro_goal,
                ["S1", "S2"],
                prior=[{"action_type": "input_text", "text": "Chill Mix"}, {"action_type": "click", "x": 700, "y": 1300}],
                last_tap="Create",
                param_extractor=_FakeParamExtractor({"name": "Chill Mix"}),
            )
            agent.app = "retro music"
            agent.dev.foreground = lambda: "code.name.monkey.retromusic"
            agent.dev.prior_labels = {1: "Create"}
            agent.used = {"Chill Mix"}
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            agent = build()
            agent._prepare_param_slots({"goal": retro_goal, "step": 5, "candidates": cands})
            self.assertTrue(agent.allow_commit)

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            agent = build()
            agent._prepare_param_slots({"goal": retro_goal, "step": 5, "candidates": cands})
            self.assertFalse(agent.allow_commit)

    def test_calendar_end_time_guard_gated_by_flag(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]
        cal_goal = "Create a calendar event Team Sync at 13:00 lasting 60 mins."

        def build():
            agent = _make_stub_agent(
                [_Elem(text="13:00"), _Elem(text="13:30")],
                cal_goal,
                ["S1", "S2"],
                prior=[{"action_type": "input_text", "text": "Team Sync"}, {"action_type": "click", "x": 900, "y": 120}],
                last_tap="Save",
                param_extractor=_FakeParamExtractor({"title": "Team Sync", "start_time": "13:00", "duration": "60 mins"}),
            )
            agent.app = "simple calendar pro"
            agent.dev.foreground = lambda: "com.simplemobiletools.calendar.pro"
            agent.used = {"Team Sync"}
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            agent = build()
            agent._prepare_param_slots({"goal": cal_goal, "step": 6, "candidates": cands})
            self.assertTrue(agent.allow_commit)

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            agent = build()
            agent._prepare_param_slots({"goal": cal_goal, "step": 6, "candidates": cands})
            self.assertFalse(agent.allow_commit)

    def test_vlm_first_routing_gated_by_flag(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "open_app", "id": "open_app"}, {"kind": "finish", "id": "finish"}]

        def build():
            def rank(req):
                a = agent
                a.state.coverage.append({"step": req["step"]})
                a.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {}, "skill_v1": {}})
                return [p3.NEG, 1e8, p3.NEG] if req["step"] == 0 else [8.0, p3.NEG, p3.NEG]

            agent = _make_stub_agent([_Elem(text="Start")], "Create a timer for 5 minutes.", ["S0"], rank_fn=rank)
            agent.app = "clock"
            agent.dev.foreground = lambda: "com.google.android.deskclock"
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            agent = build()
            out1 = agent._timed_rank({"goal": "Create a timer for 5 minutes.", "step": 1, "candidates": cands})
            self.assertEqual(out1, [8.0, p3.NEG, p3.NEG])

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            agent = build()
            out1 = agent._timed_rank({"goal": "Create a timer for 5 minutes.", "step": 1, "candidates": cands})
            self.assertEqual(out1, {"fallback": True, "fallback_reason": "unresolved_action"})

    def test_markor_delete_stalled_gated_by_flag(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "open_app", "id": "open_app"}, {"kind": "finish", "id": "finish"}]
        goal = "Delete the note named foo.md in Markor"

        def build():
            def rank(req):
                a = agent
                a.state.coverage.append({"step": req["step"]})
                a.rank_log.append({"step": req["step"], "skill_v0": {}, "form_guard": {}, "skill_v1": {"dialog": {"active": False}}})
                return [6.0, p3.NEG, p3.NEG]

            agent = _make_stub_agent([_Elem(text="foo.md")], goal, ["S1"], rank_fn=rank)
            agent.app = "markor"
            # Leave dev.foreground at the stub default ("com.example.app") so
            # _is_in_skill_foreground(skill) is False: the vlm_first intent branch
            # (L1452) returns the same {"fallback": "unresolved_action"} dict and
            # would otherwise fire first and mask the delete-stalled branch. Markor
            # is still resolved via agent.app / skill.name, so the delete-stalled
            # branch (L1461) is what genuinely fires in the ON case.
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            agent = build()
            out = agent._timed_rank({"goal": goal, "step": 3, "candidates": cands})
            self.assertEqual(out, [6.0, p3.NEG, p3.NEG])

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            agent = build()
            with mock.patch.object(
                agent, "_is_markor_delete_stalled", wraps=agent._is_markor_delete_stalled
            ) as stalled_spy:
                out = agent._timed_rank({"goal": goal, "step": 3, "candidates": cands})
            self.assertEqual(out, {"fallback": True, "fallback_reason": "unresolved_action"})
            self.assertTrue(stalled_spy.called, "_is_markor_delete_stalled must be reached")
            self.assertTrue(stalled_spy.return_value, "delete-stalled branch must fire")

    def test_markor_ood_handoff_gated_by_flag(self):
        goal_mk = "Create a new note in Markor named a.md with text: hello"
        cands = [
            {"kind": "node", "ref": "i0"},
            {"kind": "node", "ref": "i1"},
            {"kind": "node", "ref": "i2"},
            {"kind": "scroll", "id": "scroll:up"},
            {"kind": "scroll", "id": "scroll:down"},
            {"kind": "scroll", "id": "scroll:left"},
            {"kind": "scroll", "id": "scroll:right"},
            {"kind": "back", "id": "back"},
            {"kind": "home", "id": "home"},
            {"kind": "open_app", "id": "open_app"},
            {"kind": "finish", "id": "finish"},
        ]

        def build():
            agent = _make_stub_agent(
                [_Elem(text="hello", editable=True), _Elem(text="Save", rid="net.gsantner.markor:id/action_save")],
                goal_mk,
                ["S0", "S1"],
                param_extractor=_FakeParamExtractor({"filename": "a.md", "body": "hello"}),
            )
            agent.dev.foreground = lambda: "net.gsantner.markor"
            agent.state.last_max_node_score = -16.17
            agent._rank = lambda req: [-16.17, -18.2, -19.0] + [-19.5] * 8
            agent.rank_log.append({"form_guard": {"promote": {}}, "skill_v0": {}, "skill_v1": {}})
            return agent

        with mock.patch.dict(os.environ, self._flag_clean_env(), clear=True):
            agent = build()
            res = agent._timed_rank({"goal": goal_mk, "step": 5, "candidates": cands})
            self.assertIsInstance(res, list)
            self.assertEqual(res[:3], [-16.17, -18.2, -19.0])

        enabled = self._flag_clean_env()
        enabled["HOPA_NON_GENERIC"] = "1"
        with mock.patch.dict(os.environ, enabled, clear=True):
            agent = build()
            res = agent._timed_rank({"goal": goal_mk, "step": 5, "candidates": cands})
            self.assertEqual(res, {"fallback": True, "fallback_reason": "unresolved_action"})


class HoloConfigWiringTests(unittest.TestCase):
    """The holo branch in ``HopaAWAgentWithMaiFallback.__init__`` wires
    ``HOPA_MAI_UI_HISTORY_IMAGES`` (clamped 1..3, default 3) onto
    ``agent.mai_config.max_history_images``. This proves the env -> config wiring
    end-to-end through the real constructor (not the ``_make_stub_agent`` shortcut).
    """

    @staticmethod
    def _holo_env():
        return types.SimpleNamespace(hide_automation_ui=lambda: None)

    def test_holo_history_images_env_wired_to_config(self):
        with mock.patch.dict(
            os.environ,
            {
                "HOPA_VLM_BACKEND": "holo",
                "HOPA_MAI_UI_HISTORY_IMAGES": "1",
                "HOPA_HOLO_OPENAI_URL": "http://127.0.0.1:8080/v1",
            },
        ):
            agent = amf.HopaAWAgentWithMaiFallback(
                self._holo_env(), "awbridge", vlm_only=True, allow_mock_vlm=True,
            )
        self.assertEqual(agent.mai_config.max_history_images, 1)

    def test_holo_history_images_defaults_to_three(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k != "HOPA_MAI_UI_HISTORY_IMAGES"
        }
        clean_env["HOPA_VLM_BACKEND"] = "holo"
        clean_env["HOPA_HOLO_OPENAI_URL"] = "http://127.0.0.1:8080/v1"
        with mock.patch.dict(os.environ, clean_env, clear=True):
            agent = amf.HopaAWAgentWithMaiFallback(
                self._holo_env(), "awbridge", vlm_only=True, allow_mock_vlm=True,
            )
        self.assertEqual(agent.mai_config.max_history_images, 3)

    def test_holo_pixel_budget_a11y_and_redaction_env_reach_config(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in (
                "HOPA_MAI_UI_MAX_PIXELS",
                "HOPA_MAI_UI_QA_MAX_PIXELS",
                "HOPA_MAI_UI_A11Y_IN_VLM",
                "HOPA_MAI_UI_REDACT_LOGS",
            )
        }
        clean_env["HOPA_VLM_BACKEND"] = "holo"
        clean_env["HOPA_HOLO_OPENAI_URL"] = "http://127.0.0.1:8080/v1"
        clean_env["HOPA_MAI_UI_MAX_PIXELS"] = "262144"
        clean_env["HOPA_MAI_UI_QA_MAX_PIXELS"] = "524288"
        clean_env["HOPA_MAI_UI_A11Y_IN_VLM"] = "0"
        clean_env["HOPA_MAI_UI_REDACT_LOGS"] = "1"
        with mock.patch.dict(os.environ, clean_env, clear=True):
            agent = amf.HopaAWAgentWithMaiFallback(
                self._holo_env(), "awbridge", vlm_only=True, allow_mock_vlm=True,
            )
        self.assertEqual(agent.mai_config.max_image_pixels, 262144)
        self.assertEqual(agent.mai_config.qa_max_image_pixels, 524288)
        self.assertIs(agent.mai_config.a11y_in_vlm, False)
        self.assertTrue(agent.mai_config.redact_logs)


class _CountingScorer:
    """Minimal scorer test double that counts ``score()`` calls and returns fixed scores."""

    def __init__(self, scores=None):
        self.scores = list(scores or [])
        self.calls = 0
        self.score_args = []
        self.set_context_args = []

    def set_context(self, run_id, step_idx):
        self.set_context_args.append((run_id, step_idx))

    def score(self, goal_text, hist_text, screen_text, cand_texts):
        self.calls += 1
        self.score_args.append((goal_text, hist_text, screen_text, cand_texts))
        return list(self.scores)


def _make_holo_agent(els, goal, scores=None, rank_log=None, a11y_in_vlm=True):
    """Build a minimal test agent whose VLM controller is a HoloFallbackController."""
    agent = _make_stub_agent(els, goal, ["S0", "S1"])
    agent.vlm_controller = amf.HoloFallbackController(agent.vlm_client, config=agent.mai_config)
    agent.mai_config.a11y_in_vlm = a11y_in_vlm
    agent.scorer = _CountingScorer(scores)
    agent.rank_log = list(rank_log or [])
    return agent


def _spy_decide(agent):
    """Replace ``decide`` with a kwargs-capturing spy that short-circuits the VLM."""
    captured = {}

    def decide(**kwargs):
        captured.update(kwargs)
        return {"stop": True, "action": {}}

    agent.vlm_controller.decide = decide
    return captured


class VlmPreRankGatingTests(unittest.TestCase):
    """The pre-rank block in ``_vlm_decide`` is gated to hybrid Holo action turns
    and dedupes against the rank-stage mmbert scores (<=1 scorer call per step)."""

    def test_mai_ui_controller_turn_scores_zero_times(self):
        agent = _make_stub_agent([_Elem(text="Button")], "Run the stopwatch.", ["S0"])
        agent.scorer = _CountingScorer([0.5])
        captured = _spy_decide(agent)
        agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertIsNone(captured["element_scores"])

    def test_query_goal_turn_scores_zero_times(self):
        goal = "What is the title of the note?"
        agent = _make_holo_agent([_Elem(text="hello")], goal, scores=[0.5])
        captured = _spy_decide(agent)
        agent._vlm_decide({"goal": goal, "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertTrue(amf.query_goal.is_query_goal(goal))
        self.assertEqual(agent.scorer.calls, 0)
        self.assertIsNone(captured["element_scores"])

    def test_a11y_off_scores_zero_times(self):
        agent = _make_holo_agent([_Elem(text="Button")], "Run the stopwatch.", scores=[0.5], a11y_in_vlm=False)
        captured = _spy_decide(agent)
        agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertIsNone(captured["element_scores"])

    def test_top_k_zero_scores_zero_times(self):
        agent = _make_holo_agent([_Elem(text="Button")], "Run the stopwatch.", scores=[0.5])
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, {"HOPA_HOLO_TOP_K": "0"}):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertIsNone(captured["element_scores"])

    def test_reuse_rank_log_entry_no_extra_scorer_calls(self):
        els = [_Elem(text="A"), _Elem(text="B"), _Elem(text="C")]
        rank_log = [{
            "step": 2,
            "scores": [0.9, 0.4, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],  # 2 scored + 7 fixed
            "refs": ["i0", "i1"],
        }]
        agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.1, 0.2, 0.3], rank_log=rank_log)
        captured = _spy_decide(agent)
        agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertEqual(captured["element_scores"], [0.9, 0.4, 0.0])

    def test_no_rank_log_entry_fallback_scores_once(self):
        agent = _make_holo_agent([_Elem(text="A"), _Elem(text="B")], "Run the stopwatch.", scores=[0.5, 0.7])
        captured = _spy_decide(agent)
        agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 1)
        self.assertEqual(captured["element_scores"], [0.5, 0.7])

    def test_overlap_fallback_receives_plain_texts(self):
        els = [_Elem(text="Button"), _Elem(text="Save")]
        agent = _make_holo_agent(els, "Run the stopwatch.")
        agent.scorer = None  # force the goal-token overlap fallback
        captured = _spy_decide(agent)
        overlap_calls = []

        def fake_overlap(goal, texts):
            overlap_calls.append((goal, list(texts)))
            return [0.0] * len(texts)

        with mock.patch.object(amf, "goal_token_overlap_scores", side_effect=fake_overlap):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(len(overlap_calls), 1)
        texts = overlap_calls[0][1]
        self.assertTrue(texts)
        self.assertTrue(all(not t.startswith("candidate: ") for t in texts))
        self.assertEqual(texts, [amf.candidate_node_text(e) for e in agent.dev.els])


class _RaisingScorer(_CountingScorer):
    """Counting scorer whose ``score()`` raises, to exercise the pre-rank guard."""

    def score(self, goal_text, hist_text, screen_text, cand_texts):
        self.calls += 1
        self.score_args.append((goal_text, hist_text, screen_text, cand_texts))
        raise RuntimeError("scorer process died")


class VlmPreRankAdversarialTests(unittest.TestCase):
    """Adversarial scorer-call accounting for the gated Holo pre-rank block."""

    _TOP_K_ON = {"HOPA_HOLO_TOP_K": "8"}

    def test_step_mismatch_falls_back_to_exactly_one_scorer_call(self):
        els = [_Elem(text="A"), _Elem(text="B")]
        rank_log = [{"step": 1, "scores": [0.9, 0.4] + [5.0] * 7, "refs": ["i0", "i1"]}]
        agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.5, 0.7], rank_log=rank_log)
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 1)
        self.assertEqual(captured["element_scores"], [0.5, 0.7])
        self.assertEqual(agent.scorer.set_context_args, [("test-parity-hybrid", 2)])

    def test_empty_els_short_circuits_gate_without_scorer_call(self):
        agent = _make_holo_agent([], "Run the stopwatch.", scores=[0.5])
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertEqual(agent.scorer.set_context_args, [])
        self.assertIsNone(captured["element_scores"])

    def test_reuse_path_leaves_scorer_untouched(self):
        els = [_Elem(text="A"), _Elem(text="B")]
        rank_log = [{"step": 2, "scores": [0.9, 0.4] + [5.0] * 7, "refs": ["i0", "i1"]}]
        agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.5, 0.7], rank_log=rank_log)
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertEqual(agent.scorer.set_context_args, [])
        self.assertEqual(captured["element_scores"], [0.9, 0.4])

    def test_missing_rank_log_lists_falls_back_to_one_scorer_call(self):
        els = [_Elem(text="A")]
        rank_log = [{"step": 2, "scores": "corrupted", "refs": ["i0"]}]
        agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.42], rank_log=rank_log)
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 1)
        self.assertEqual(captured["element_scores"], [0.42])

    def test_rank_log_non_numeric_scores_become_zero_without_scorer_call(self):
        els = [_Elem(text="A"), _Elem(text="B")]
        rank_log = [{"step": 2, "scores": [None, "nope"] + [4.0] * 7, "refs": ["i0", "i1"]}]
        agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.5, 0.7], rank_log=rank_log)
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertEqual(captured["element_scores"], [0.0, 0.0])

    def test_refs_and_scored_rows_length_mismatch_truncates_to_shorter(self):
        els = [_Elem(text="A"), _Elem(text="B"), _Elem(text="C")]
        with self.subTest("refs shorter than scored rows"):
            rank_log = [{"step": 2, "scores": [0.9, 0.4, 0.8] + [3.0] * 7, "refs": ["i0", "i1"]}]
            agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.1], rank_log=rank_log)
            self.assertEqual(agent._holo_pre_rank_from_rank_log(els, 2), [0.9, 0.4, 0.0])
        with self.subTest("refs longer than scored rows"):
            rank_log = [{"step": 2, "scores": [0.9, 0.4] + [3.0] * 7, "refs": ["i0", "i1", "i2"]}]
            agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.1], rank_log=rank_log)
            self.assertEqual(agent._holo_pre_rank_from_rank_log(els, 2), [0.9, 0.4, 0.0])

    def test_scorer_exception_yields_none_and_still_reaches_decide(self):
        agent = _make_holo_agent([_Elem(text="A")], "Run the stopwatch.")
        agent.scorer = _RaisingScorer([0.5])
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            res = agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 1)
        self.assertIsNone(captured["element_scores"])
        self.assertEqual(res, {"stop": True, "action": {}})

    def test_step_scores_at_most_once_across_reuse_and_fallback(self):
        els = [_Elem(text="A"), _Elem(text="B")]
        reuse_agent = _make_holo_agent(
            els, "Run the stopwatch.", scores=[0.5, 0.7],
            rank_log=[{"step": 2, "scores": [0.9, 0.4] + [5.0] * 7, "refs": ["i0", "i1"]}],
        )
        reuse_cap = _spy_decide(reuse_agent)
        fresh_agent = _make_holo_agent(els, "Run the stopwatch.", scores=[0.5, 0.7])
        fresh_cap = _spy_decide(fresh_agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            reuse_agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
            fresh_agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual((reuse_agent.scorer.calls, fresh_agent.scorer.calls), (0, 1))
        self.assertEqual(fresh_cap["element_scores"], [0.5, 0.7])
        self.assertNotEqual(reuse_cap["element_scores"], fresh_cap["element_scores"])

    def test_round_trip_rank_log_entry_built_from_shared_policy_step_view(self):
        """Producer (shared_policy.step_view -> p4 rank_log shape) -> consumer
        (_holo_pre_rank_from_rank_log / _vlm_decide): scores come back aligned to
        els order with the 7 fixed rows dropped and unscored nodes at 0.0."""
        import shared_policy as sp

        recs = [
            ["Close", "o", "Button", [0, 0, 10, 10], 1, 2, 1, -1, 1],     # non-app window, scored
            ["Save", "o", "Button", [0, 0, 10, 10], 1, 1, 2, -1, 1],      # app window, scored
            ["", "o", "TextView", [0, 0, 10, 10], 0, 1, 3, -1, 1],        # empty + not tap-eligible
            ["Backdrop", "o", "Frame", [0, 0, 10, 10], 8, 1, 4, -1, 1],   # scroll-only
            ["Notes", "o", "TextView", [0, 0, 10, 10], 1, 1, 5, -1, 1],   # app window, scored
        ]
        view = sp.step_view(recs)
        self.assertEqual(view["scored"], [1, 4, 0])
        self.assertEqual(len(view["rows"]), 3 + 7)
        scored_scores = [0.75, -2.5, 3.25]
        fixed = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0]
        rank_log = [{
            "step": 2,
            "scores": scored_scores + fixed,
            "refs": ["i%d" % idx for idx in view["scored"]],
            "offered_refs": ["i%d" % idx for idx in view["scored"]],
        }]
        els = [_Elem(text=r[0]) for r in recs]
        agent = _make_holo_agent(els, "Run the stopwatch.", scores=[9.0], rank_log=rank_log)
        captured = _spy_decide(agent)
        with mock.patch.dict(os.environ, self._TOP_K_ON):
            agent._vlm_decide({"goal": "Run the stopwatch.", "step": 2, "reason": "unresolved_action", "screen_hash": "H1"})
        self.assertEqual(agent.scorer.calls, 0)
        self.assertEqual(captured["element_scores"], [3.25, 0.75, 0.0, 0.0, -2.5])


if __name__ == "__main__":
    unittest.main()
