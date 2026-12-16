"""Offline unit tests for Phase 2 VLM context, config tuning, ping-pong detection, and clipboard."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app_guides as ag
import aw_agent_mai_fallback as amf
import aw_policy_p3 as p3
import form_guard
import goal_rules
import skill_v1
from mai_ui_client import MaiUiCompletion
from mai_ui_fallback import (
    QA_SYSTEM_PROMPT,
    MaiUiConfig,
    MaiUiFallbackController,
    build_system_prompt,
    format_a11y_tree,
    format_prior_actions,
)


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
        focused=False,
        visible=True,
        enabled=True,
        clickable=True,
        scrollable=False,
        checked=False,
        ref=None,
    ):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.tooltip = None
        self.resource_id = rid
        self.class_name = cls
        self.bbox_pixels = _BBox(*bbox) if bbox is not None else None
        self.is_editable = editable
        self.is_focused = focused
        self.is_visible = visible
        self.is_enabled = enabled
        self.is_clickable = clickable
        self.is_long_clickable = False
        self.is_scrollable = scrollable
        self.is_checked = checked
        self.package_name = "com.example.app"
        if ref is not None:
            self.ref = ref


class _StubVlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=512, temperature=0.0, top_p=0.8, top_k=20):
        self.calls.append({"messages": messages, "images_b64": list(images_b64), "max_tokens": max_tokens})
        txt = self.replies.pop(0) if self.replies else '<tool_call>{"name":"mobile_use","arguments":{"action":"wait"}}</tool_call>'
        return MaiUiCompletion(text=txt)


def _make_png_bytes(width=1440, height=3120) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(20, 40, 60)).save(buf, format="PNG")
    return buf.getvalue()


def _decoded_image_size(b64_str: str) -> tuple[int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(b64_str))) as img:
        return img.size


def _make_stub_agent(els, goal, sigs, prior=None, last_tap="", vlm_replies=None, rank_fn=None, env=None):
    agent = amf.HopaAWAgentWithMaiFallback.__new__(amf.HopaAWAgentWithMaiFallback)
    agent.env = env or types.SimpleNamespace()
    agent.bin = "unused"
    agent.max_steps = 15
    agent.scorer = None
    agent.mai_config = MaiUiConfig(confidence_threshold=0.30, min_margin=0.10)
    agent.telemetry_logger = None
    agent.vlm_only = False
    agent.vlm_client = _StubVlm(vlm_replies or [])
    agent.vlm_controller = MaiUiFallbackController(agent.vlm_client, config=agent.mai_config)
    agent.param_extractor = None
    agent._extracted_params = None
    agent.allow_commit = True
    agent._clipboard_text = ""
    agent._clipboard_loaded = False
    agent._last_app_guide = ""
    agent._last_app_guide_pkg = ""
    agent._current_run_id = "test-p2"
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
    dev.screenshot = lambda: b"\x89PNG\r\n\x1a\n"
    dev.foreground = lambda: "com.example.app"
    dev.CAND_MODE = "raw"
    agent.dev = dev

    if rank_fn is not None:
        agent._rank = rank_fn
    return agent


class Phase2ConfigAndResolutionTests(unittest.TestCase):
    def test_phase2_config_defaults_and_env_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = MaiUiConfig.from_env()
        self.assertEqual(cfg.max_history_images, 1)
        self.assertEqual(cfg.max_image_pixels, 512 * 32 * 32)
        self.assertEqual(cfg.qa_max_image_pixels, 768 * 32 * 32)
        self.assertEqual(cfg.max_tokens, 512)
        self.assertEqual(cfg.context_size, 6144)

        overrides = {
            "HOPA_MAI_UI_HISTORY_IMAGES": "2",
            "HOPA_MAI_UI_MAX_PIXELS": "262144",
            "HOPA_MAI_UI_QA_MAX_PIXELS": "1048576",
            "HOPA_MAI_UI_MAX_TOKENS": "768",
            "HOPA_MAI_UI_CTX": "8192",
        }
        with mock.patch.dict(os.environ, overrides, clear=False):
            cfg_ov = MaiUiConfig.from_env()
        self.assertEqual(cfg_ov.max_history_images, 2)
        self.assertEqual(cfg_ov.max_image_pixels, 262144)
        self.assertEqual(cfg_ov.qa_max_image_pixels, 1048576)
        self.assertEqual(cfg_ov.max_tokens, 768)
        self.assertEqual(cfg_ov.context_size, 8192)

    def test_navigation_uses_512_tiles_and_answer_query_uses_768_tiles(self):
        shot = _make_png_bytes(1440, 3120)
        vlm = _StubVlm([
            '<thinking>step 0</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,500]}}</tool_call>',
            '<thinking>step 1</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"wait"}}</tool_call>',
            "42",
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig())
        ctrl.decide(
            request_id="r1",
            goal="Open settings",
            step=0,
            screenshot_bytes=shot,
            screen_width=1440,
            screen_height=3120,
            screen_hash="h0",
        )
        ctrl.decide(
            request_id="r1",
            goal="Open settings",
            step=1,
            screenshot_bytes=shot,
            screen_width=1440,
            screen_height=3120,
            screen_hash="h1",
        )
        # Default max_history_images=1 keeps only current frame in decide.
        self.assertEqual(len(vlm.calls[1]["images_b64"]), 1)
        self.assertEqual(vlm.calls[1]["max_tokens"], 512)
        nav_w, nav_h = _decoded_image_size(vlm.calls[0]["images_b64"][0])
        self.assertLessEqual(nav_w * nav_h, 512 * 32 * 32)

        ans = ctrl.answer_query("r1", "How many items?", shot, qa_screen_text="[i0] (500,500) TextView: 42")
        self.assertEqual(ans, "42")
        qa_w, qa_h = _decoded_image_size(vlm.calls[2]["images_b64"][0])
        self.assertLessEqual(qa_w * qa_h, 768 * 32 * 32)
        self.assertGreater(qa_w * qa_h, nav_w * nav_h)


class Phase2FormattingTests(unittest.TestCase):
    def test_format_a11y_tree_normalizes_coords_flags_and_enforces_max_chars(self):
        els = [
            _Elem(text="Save", desc="Save", cls="android.widget.Button", bbox=[880, 100, 1079, 200]),
            _Elem(text=None, hint="Title", cls="android.widget.EditText", bbox=[0, 200, 1079, 400], editable=True),
            _Elem(text="Wi-Fi", desc="Network switch", cls="android.widget.Switch", bbox=[100, 500, 900, 700], checked=True, scrollable=True),
            _Elem(text="Hidden", visible=False, bbox=[0, 0, 500, 500]),
            _Elem(text=None, desc=None, cls="android.widget.FrameLayout", bbox=[0, 0, 1079, 2399]),
            {"ref": "d9", "type": "TextView", "text": "Dict Item", "bounds": [0, 2200, 1079, 2399], "visible": True},
        ]
        txt = format_a11y_tree(els, 1080, 2400, max_chars=1500)
        lines = txt.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0], "[i0] (907,62) Button: Save")
        self.assertEqual(lines[1], "[i1] (500,125) EditText: Title [editable]")
        self.assertEqual(lines[2], "[i2] (463,250) Switch: Wi-Fi | Network switch [checked/scrollable]")
        self.assertTrue(lines[3].startswith("[d9] (500,958) TextView: Dict Item"))

        many = [_Elem(text=f"Item number {i} in long list", bbox=[0, 100, 1000, 200]) for i in range(100)]
        capped = format_a11y_tree(many, 1080, 2400, max_chars=200)
        self.assertLessEqual(len(capped), 200)
        self.assertIn("[i0]", capped)

    def test_format_prior_actions_limits_to_6_and_formats_all_types(self):
        prior = [
            {"action_type": "open_app", "app_name": "Markor"},
            {"action_type": "click", "x": 100, "y": 200},
            {"action_type": "input_text", "text": "todo.md"},
            {"action_type": "keyboard_enter", "key": "enter"},
            {"action_type": "swipe", "x1": 540, "y1": 1800, "x2": 540, "y2": 600},
            {"action_type": "navigate_back"},
            {"action_type": "long_press", "x": 300, "y": 900},
        ]
        formatted = format_prior_actions(prior, last_tap="Note 1", limit=6)
        lines = formatted.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertTrue(lines[0].startswith("2. click(100,200)"))
        self.assertEqual(lines[1], "3. type('todo.md')")
        self.assertEqual(lines[2], "4. key(enter)")
        self.assertEqual(lines[3], "5. swipe up (540,1800->540,600)")
        self.assertEqual(lines[4], "6. back")
        self.assertEqual(lines[5], "7. long_press(300,900) 'Note 1'")


class Phase2ContextInjectionTests(unittest.TestCase):
    def test_decide_and_answer_query_inject_context_without_breaking_kv_or_media(self):
        vlm = _StubVlm([
            '<thinking>tap button</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,500]}}</tool_call>',
            "7",
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig())
        els = [
            _Elem(text="Notifications", bbox=[100, 400, 900, 600]),
            _Elem(text="Delete", bbox=[900, 50, 1050, 150]),
        ]
        prior = [{"action_type": "open_app", "app_name": "Files"}, {"action_type": "click", "x": 500, "y": 500}]

        res = ctrl.decide(
            request_id="r1",
            goal="Delete note? No, open Notifications",
            step=2,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
            fallback_reason="low_confidence",
            elements=els,
            prior_actions=prior,
            last_tap="Notifications",
            clipboard_text="clip-val",
        )
        # VLM tapped Notifications (500, 500), NOT Delete (975, 100), so unrelated Delete in screen_text must not block.
        self.assertFalse(res["stop"])
        msgs = vlm.calls[0]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": build_system_prompt()})
        self.assertIn({"role": "user", "content": "<__media__>"}, msgs)
        ctx_msg = msgs[-1]["content"]
        self.assertNotIn("<__media__>", ctx_msg)
        self.assertIn("Fallback reason: low_confidence", ctx_msg)
        self.assertIn("Clipboard content: clip-val", ctx_msg)
        self.assertIn("open_app('Files')", ctx_msg)
        self.assertIn("click(500,500) 'Notifications'", ctx_msg)
        self.assertIn("[i0] (463,208) TextView: Notifications", ctx_msg)

        ans = ctrl.answer_query(
            "r1",
            "How many files?",
            b"\x89PNG\r\n\x1a\n",
            qa_screen_text="[i0] (500,500) TextView: 7 files",
            prior_actions_text="1. open_app('Files')",
        )
        self.assertEqual(ans, "7")
        qa_msgs = vlm.calls[1]["messages"]
        self.assertEqual(qa_msgs[0], {"role": "system", "content": QA_SYSTEM_PROMPT})
        self.assertEqual(qa_msgs[2], {"role": "user", "content": "<__media__>"})
        self.assertIn("[i0] (500,500) TextView: 7 files", qa_msgs[3]["content"])
        self.assertIn("1. open_app('Files')", qa_msgs[3]["content"])

    def test_agent_passes_els_prior_and_last_tap_on_vlm_decide_and_qa(self):
        els = [_Elem(text="Total: 15", bbox=[100, 300, 600, 420])]
        prior = [{"action_type": "open_app", "app_name": "Pro Expense"}, {"action_type": "click", "x": 350, "y": 360}]
        agent = _make_stub_agent(
            els,
            "How many expenses are shown?",
            ["S1", "S2"],
            prior=prior,
            last_tap="Expenses",
            vlm_replies=[
                '<thinking>answer</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"answer","text":"15"}}</tool_call>',
                "15",
            ],
        )
        dec = agent._vlm_decide({"goal": "How many expenses are shown?", "step": 2, "reason": "unresolved_action"})
        self.assertEqual(dec["action"]["action"], "answer")
        vlm_msgs = agent.vlm_client.calls[0]["messages"]
        ctx = vlm_msgs[-1]["content"]
        self.assertIn("Fallback reason: unresolved_action", ctx)
        self.assertIn("click(350,360) 'Expenses'", ctx)
        self.assertIn("Total: 15", ctx)

        qa = agent._answer_source("How many expenses are shown?")
        self.assertEqual(qa, "15")
        qa_msgs = agent.vlm_client.calls[1]["messages"]
        self.assertIn("Total: 15", qa_msgs[-1]["content"])
        self.assertIn("click(350,360) 'Expenses'", qa_msgs[-1]["content"])


class Phase2AppGuideInjectionTests(unittest.TestCase):
    GUIDE = "# Pro Expense\n\n- Tap + to add an expense."
    WAIT_REPLY = '<thinking>wait</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"wait"}}</tool_call>'

    def test_build_messages_appends_guide_once_to_context_and_keeps_system_prompt(self):
        ctrl = MaiUiFallbackController(_StubVlm([]), config=MaiUiConfig())
        base_msgs, base_imgs = ctrl.build_messages("Add expense", "b64")
        guided_msgs, guided_imgs = ctrl.build_messages(
            "Add expense",
            "b64",
            screen_text="[i0] TextView: Add",
            app_guide=f"  \n{self.GUIDE}\n  ",
        )
        self.assertEqual(guided_msgs[0]["content"], build_system_prompt())
        self.assertEqual(guided_msgs[0], base_msgs[0])
        self.assertNotIn("## App playbook", json.dumps(guided_msgs[0]))
        self.assertEqual(guided_imgs, base_imgs)
        ctx = guided_msgs[-1]["content"]
        self.assertEqual(ctx.count("## App playbook"), 1)
        self.assertIn("Visible UI elements (0-999 normalized):\n[i0] TextView: Add", ctx)
        self.assertTrue(ctx.endswith("## App playbook\n" + self.GUIDE))
        prior_text = "\n".join(m["content"] for m in guided_msgs[:-1])
        self.assertNotIn("## App playbook", prior_text)
        self.assertNotIn(self.GUIDE, prior_text)

        empty_msgs, empty_imgs = ctrl.build_messages("Add expense", "b64", app_guide="   ")
        self.assertEqual(empty_msgs, base_msgs)
        self.assertEqual(empty_imgs, base_imgs)
        self.assertNotIn("## App playbook", "\n".join(m["content"] for m in empty_msgs))

    def test_decide_threads_app_guide_and_qa_call_stays_guide_free(self):
        vlm = _StubVlm([
            '<thinking>wait</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"wait"}}</tool_call>',
            "7",
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig())
        ctrl.decide(
            request_id="r1",
            goal="Add expense",
            step=0,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
            screen_hash="h0",
            app_guide=self.GUIDE,
        )
        msgs = vlm.calls[0]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": build_system_prompt()})
        self.assertNotIn("## App playbook", msgs[0]["content"])
        ctx = msgs[-1]["content"]
        self.assertEqual(ctx.count("## App playbook"), 1)
        self.assertIn("## App playbook\n" + self.GUIDE, ctx)

        ans = ctrl.answer_query(
            "r1",
            "How many expenses?",
            b"\x89PNG\r\n\x1a\n",
            qa_screen_text="[i0] (500,500) TextView: 7",
        )
        self.assertEqual(ans, "7")
        qa_msgs = vlm.calls[1]["messages"]
        self.assertEqual(qa_msgs[0], {"role": "system", "content": QA_SYSTEM_PROMPT})
        for m in qa_msgs:
            self.assertNotIn("## App playbook", m["content"])
            self.assertNotIn(self.GUIDE, m["content"])

    def test_agent_vlm_decide_injects_guide_for_foreground_and_qa_stays_guide_free(self):
        agent = _make_stub_agent([], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY, "7"])
        agent.dev.foreground = lambda: "com.arduia.expense"
        with mock.patch("app_guides.load_guide", side_effect=lambda pkg, guides_dir=None: f"GUIDE[{pkg}]") as loader, \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False):
            agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 0, "reason": "low_confidence"})
        loader.assert_called_with("com.arduia.expense")
        msgs = agent.vlm_client.calls[0]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": build_system_prompt()})
        ctx = msgs[-1]["content"]
        self.assertEqual(ctx.count("## App playbook"), 1)
        self.assertIn("## App playbook\nGUIDE[com.arduia.expense]", ctx)
        self.assertEqual(agent._last_app_guide, "GUIDE[com.arduia.expense]")
        self.assertEqual(agent._last_app_guide_pkg, "com.arduia.expense")

        with mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False):
            qa = agent._qa_answer("Add expense in Pro Expense")
        self.assertEqual(qa, "7")
        qa_msgs = agent.vlm_client.calls[1]["messages"]
        self.assertEqual(qa_msgs[0], {"role": "system", "content": QA_SYSTEM_PROMPT})
        for m in qa_msgs:
            self.assertNotIn("## App playbook", m["content"])
            self.assertNotIn("GUIDE[", m["content"])

    def test_agent_guide_holds_across_transient_packages(self):
        for transient in sorted(ag.TRANSIENT_PACKAGES):
            with self.subTest(transient=transient):
                agent = _make_stub_agent(
                    [], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY, self.WAIT_REPLY]
                )
                agent.dev.foreground = lambda: "com.arduia.expense/.Main"
                with mock.patch("app_guides.load_guide", side_effect=lambda pkg, guides_dir=None: f"GUIDE[{pkg}]"), \
                        mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False):
                    agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 1, "reason": "low_confidence"})
                    agent.dev.foreground = lambda t=transient: f"{t}/.SomeActivity"
                    agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 2, "reason": "low_confidence"})
                ctx = agent.vlm_client.calls[1]["messages"][-1]["content"]
                self.assertEqual(ctx.count("## App playbook"), 1)
                self.assertIn("## App playbook\nGUIDE[com.arduia.expense]", ctx)
                self.assertEqual(agent._last_app_guide_pkg, "com.arduia.expense")

    def test_agent_guide_falls_back_to_goal_app_on_launcher_step_zero(self):
        agent = _make_stub_agent([], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY])
        agent.dev.foreground = lambda: "com.google.android.apps.nexuslauncher/.NexusLauncherActivity"
        with mock.patch("app_guides.load_guide", side_effect=lambda pkg, guides_dir=None: f"GUIDE[{pkg}]") as loader, \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False):
            agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 0, "reason": "low_confidence"})
        loader.assert_called_with("com.arduia.expense")
        ctx = agent.vlm_client.calls[0]["messages"][-1]["content"]
        self.assertIn("## App playbook\nGUIDE[com.arduia.expense]", ctx)
        self.assertEqual(agent._last_app_guide_pkg, "com.arduia.expense")

    def test_agent_guide_clears_on_unknown_real_package(self):
        agent = _make_stub_agent(
            [], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY, self.WAIT_REPLY]
        )
        agent.dev.foreground = lambda: "com.arduia.expense/.Main"
        side_effect = lambda pkg, guides_dir=None: f"GUIDE[{pkg}]" if pkg == "com.arduia.expense" else ""
        with mock.patch("app_guides.load_guide", side_effect=side_effect), \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False):
            agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 1, "reason": "low_confidence"})
            agent.dev.foreground = lambda: "com.unknown.realapp/.Main"
            agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 2, "reason": "low_confidence"})
        ctx = agent.vlm_client.calls[1]["messages"][-1]["content"]
        self.assertNotIn("## App playbook", ctx)
        self.assertEqual(agent._last_app_guide, "")
        self.assertEqual(agent._last_app_guide_pkg, "com.unknown.realapp")

    def test_agent_guide_switches_on_multi_app_foreground(self):
        agent = _make_stub_agent(
            [], "Add expense in Pro Expense then check Clock", ["S1"],
            vlm_replies=[self.WAIT_REPLY, self.WAIT_REPLY, self.WAIT_REPLY],
        )
        agent.dev.foreground = lambda: "com.arduia.expense/.Main"
        with mock.patch("app_guides.load_guide", side_effect=lambda pkg, guides_dir=None: f"GUIDE[{pkg}]"), \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False):
            agent._vlm_decide(
                {"goal": "Add expense in Pro Expense then check Clock", "step": 1, "reason": "low_confidence"}
            )
            agent.dev.foreground = lambda: "com.google.android.apps.nexuslauncher/.NexusLauncherActivity"
            agent._vlm_decide(
                {"goal": "Add expense in Pro Expense then check Clock", "step": 2, "reason": "low_confidence"}
            )
            agent.dev.foreground = lambda: "com.google.android.deskclock/com.android.deskclock.DeskClock"
            agent._vlm_decide(
                {"goal": "Add expense in Pro Expense then check Clock", "step": 3, "reason": "low_confidence"}
            )
        launcher_ctx = agent.vlm_client.calls[1]["messages"][-1]["content"]
        self.assertIn("GUIDE[com.arduia.expense]", launcher_ctx)
        clock_ctx = agent.vlm_client.calls[2]["messages"][-1]["content"]
        self.assertIn("GUIDE[com.google.android.deskclock]", clock_ctx)
        self.assertNotIn("GUIDE[com.arduia.expense]", clock_ctx)
        self.assertEqual(agent._last_app_guide_pkg, "com.google.android.deskclock")

    def test_agent_guide_disabled_by_env_switch(self):
        agent = _make_stub_agent([], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY])
        agent.dev.foreground = lambda: "com.arduia.expense/.Main"
        with mock.patch("app_guides.load_guide", side_effect=lambda pkg, guides_dir=None: f"GUIDE[{pkg}]") as loader, \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "0"}, clear=False):
            agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 1, "reason": "low_confidence"})
        loader.assert_not_called()
        ctx = agent.vlm_client.calls[0]["messages"][-1]["content"]
        self.assertNotIn("## App playbook", ctx)
        self.assertNotIn("GUIDE[", ctx)
        self.assertEqual(agent._last_app_guide, "")

    def test_agent_guide_survives_foreground_read_error(self):
        agent = _make_stub_agent([], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY])

        def _boom():
            raise RuntimeError("foreground unavailable")

        agent.dev.foreground = _boom
        err = io.StringIO()
        with mock.patch("app_guides.load_guide", side_effect=lambda pkg, guides_dir=None: f"GUIDE[{pkg}]"), \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False), \
                contextlib.redirect_stderr(err):
            res = agent._vlm_decide(
                {"goal": "Add expense in Pro Expense", "step": 0, "reason": "low_confidence"}
            )
        self.assertFalse(res.get("stop"))
        ctx = agent.vlm_client.calls[0]["messages"][-1]["content"]
        self.assertIn("## App playbook\nGUIDE[com.arduia.expense]", ctx)
        lines = [line for line in err.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("foreground", lines[0].lower())
        self.assertIn("RuntimeError", lines[0])

    def test_agent_guide_resolution_failure_logs_stderr_and_keeps_fallback(self):
        agent = _make_stub_agent([], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY])
        agent.dev.foreground = lambda: "com.arduia.expense"
        err = io.StringIO()
        with mock.patch("app_guides.guide_for_foreground", side_effect=RuntimeError("bad resolver")), \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False), \
                contextlib.redirect_stderr(err):
            res = agent._vlm_decide(
                {"goal": "Add expense in Pro Expense", "step": 0, "reason": "low_confidence"}
            )
        self.assertFalse(res.get("stop"))
        lines = [line for line in err.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("guide", lines[0].lower())
        self.assertIn("RuntimeError", lines[0])
        self.assertIn("bad resolver", lines[0])
        ctx = agent.vlm_client.calls[0]["messages"][-1]["content"]
        self.assertNotIn("## App playbook", ctx)

    def test_agent_fallback_vlm_telemetry_records_guide_pkg_and_tokens(self):
        agent = _make_stub_agent(
            [], "Add expense in Pro Expense", ["S1"], vlm_replies=[self.WAIT_REPLY, self.WAIT_REPLY]
        )
        agent.telemetry_logger = amf.ModelRuntimeLogger()
        agent.vlm_controller.telemetry = agent.telemetry_logger
        agent.dev.foreground = lambda: "com.arduia.expense"
        side_effect = lambda pkg, guides_dir=None: f"GUIDE[{pkg}]" if pkg == "com.arduia.expense" else ""
        with mock.patch("app_guides.load_guide", side_effect=side_effect), \
                mock.patch.dict(os.environ, {"HOPA_APP_GUIDES": "1"}, clear=False):
            agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 0, "reason": "low_confidence"})
            agent.dev.foreground = lambda: "com.unknown.realapp"
            agent._vlm_decide({"goal": "Add expense in Pro Expense", "step": 1, "reason": "low_confidence"})
        records = agent.telemetry_logger.records
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["model_role"], "fallback_vlm")
        self.assertEqual(records[0]["app_guide_pkg"], "com.arduia.expense")
        self.assertEqual(records[0]["app_guide_tokens"], ag.estimate_tokens("GUIDE[com.arduia.expense]"))
        self.assertEqual(records[1]["model_role"], "fallback_vlm")
        self.assertEqual(records[1]["app_guide_pkg"], "com.unknown.realapp")
        self.assertEqual(records[1]["app_guide_tokens"], 0)

    def test_decide_threads_app_guide_pkg_to_telemetry(self):
        vlm = _StubVlm([self.WAIT_REPLY])
        logger = amf.ModelRuntimeLogger()
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig(), telemetry=logger)
        ctrl.decide(
            request_id="r1",
            goal="Add expense",
            step=0,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
            screen_hash="h0",
            app_guide=self.GUIDE,
            app_guide_pkg="com.arduia.expense",
        )
        record = logger.records[-1]
        self.assertEqual(record["model_role"], "fallback_vlm")
        self.assertEqual(record["app_guide_pkg"], "com.arduia.expense")
        self.assertEqual(record["app_guide_tokens"], ag.estimate_tokens(self.GUIDE))

    def test_step_resets_app_guide_state_per_episode(self):
        agent = _make_stub_agent(
            [], "Add expense in Pro Expense", ["S1"],
            env=types.SimpleNamespace(hide_automation_ui=lambda: None),
        )
        agent.telemetry_logger = amf.ModelRuntimeLogger()
        agent._last_app_guide = "STALE_GUIDE"
        agent._last_app_guide_pkg = "com.stale.pkg"
        captured = {}

        class _FakeDevice:
            def __init__(self, env):
                self.env = env

        def fake_run(*args, **kwargs):
            captured["guide"] = agent._last_app_guide
            captured["pkg"] = agent._last_app_guide_pkg
            return {"done": {}, "events": [], "rc": 0}

        with mock.patch.object(amf, "AWDeviceWithScreenshot", _FakeDevice), \
                mock.patch.object(amf.hopa_rpc, "run", side_effect=fake_run):
            agent.step("Add expense in Pro Expense")

        self.assertEqual(captured, {"guide": "", "pkg": ""})


class Phase2PingPongAndClipboardTests(unittest.TestCase):
    def test_timed_rank_detects_two_state_ping_pong_oscillation(self):
        els = [_Elem(text="Start", bbox=[400, 1800, 680, 2000])]
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        def confident_rank(req):
            agent.state.coverage.append({"step": req["step"]})
            agent.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v1": {}})
            return [9.0, p3.NEG]

        # A -> B -> A -> B triggers unresolved_action VLM fallback.
        agent = _make_stub_agent(els, "Run the stopwatch.", ["S0", "S1", "S2", "S1", "S2"], rank_fn=confident_rank)
        res = agent._timed_rank({"goal": "Run the stopwatch.", "step": 4, "candidates": cands})
        self.assertEqual(res, {"fallback": True, "fallback_reason": "unresolved_action"})

        # Non-oscillating 3-step tail does not trigger ping-pong.
        agent.dev.sigs = ["S0", "S1", "S2", "S1"]
        res_ok = agent._timed_rank({"goal": "Run the stopwatch.", "step": 3, "candidates": cands})
        self.assertEqual(res_ok, [9.0, p3.NEG])

        # Valid step-cap stop still finishes instead of routing to VLM.
        def cap_rank(req):
            agent.state.coverage.append({"step": req["step"], "stop": "cap"})
            agent.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v1": {}})
            return [p3.NEG, 1e9]

        agent.dev.sigs = ["S1", "S2", "S1", "S2"]
        agent._rank = cap_rank
        res_cap = agent._timed_rank({"goal": "Run the stopwatch.", "step": 14, "candidates": cands})
        self.assertEqual(res_cap[1], 1e9)

    def test_timed_rank_detects_tap_label_ping_pong_when_sigs_mutate(self):
        els = [_Elem(text="Start", bbox=[400, 1800, 680, 2000])]
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        def confident_rank(req):
            agent.state.coverage.append({"step": req["step"]})
            agent.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v1": {}})
            return [9.0, p3.NEG]

        agent = _make_stub_agent(els, "Run the stopwatch.", ["S0"], rank_fn=confident_rank)
        # Simulate live stopwatch digits mutating sig every step while mmbert alternates Start <-> Pause.
        for step_idx, lbl in enumerate(("Start", "Pause", "Start"), start=1):
            agent.dev.sigs.append(f"S{step_idx}-00:0{step_idx}")
            agent.dev.prior.append({"action_type": "click", "x": 540, "y": 1900})
            agent.dev.last_tap = lbl
            res = agent._timed_rank({"goal": "Run the stopwatch.", "step": step_idx, "candidates": cands})
            self.assertEqual(res, [9.0, p3.NEG])

        # 4th alternating tap (Pause) completes A -> B -> A -> B even with unique sigs.
        agent.dev.sigs.append("S4-00:04")
        agent.dev.prior.append({"action_type": "click", "x": 540, "y": 1900})
        agent.dev.last_tap = "Pause"
        res_trip = agent._timed_rank({"goal": "Run the stopwatch.", "step": 4, "candidates": cands})
        self.assertEqual(res_trip, {"fallback": True, "fallback_reason": "unresolved_action"})

        # Numeric digit keypad entry ("1" -> "2" -> "1" -> "2") must NOT trip oscillation.
        agent_digits = _make_stub_agent(els, "Create a timer for 12m 12s.", ["D0"], rank_fn=confident_rank)
        for step_idx, digit in enumerate(("1", "2", "1", "2"), start=1):
            agent_digits.dev.sigs.append(f"D{step_idx}")
            agent_digits.dev.prior.append({"action_type": "click", "x": 200, "y": 800})
            agent_digits.dev.last_tap = digit
            res_d = agent_digits._timed_rank({"goal": "Create a timer for 12m 12s.", "step": step_idx, "candidates": cands})
            self.assertEqual(res_d, [9.0, p3.NEG])

    def test_clipboard_reads_safely_and_feeds_vlm_and_form_context(self):
        goal = "Send a message to 1234567890 with the clipboard content in Simple SMS"
        phone = _Elem(hint="Recipient", cls="android.widget.EditText", editable=True, bbox=[40, 200, 1000, 320])
        msg = _Elem(hint="Type a message", cls="android.widget.EditText", editable=True, bbox=[40, 1800, 900, 1920])
        send_btn = _Elem(text="Send", cls="android.widget.Button", editable=False, bbox=[920, 1800, 1040, 1920])
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "node", "ref": "i2"}, {"kind": "finish", "id": "finish"}]

        env_with_ctrl = types.SimpleNamespace(controller=object())
        agent = _make_stub_agent(
            [phone, msg, send_btn],
            goal,
            ["S1"],
            env=env_with_ctrl,
            vlm_replies=['<thinking>wait</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"wait"}}</tool_call>'],
        )
        with mock.patch("android_world.env.adb_utils.get_clipboard_contents", return_value="Meet at 5pm"):
            agent._prepare_param_slots({"goal": goal, "step": 1, "candidates": cands})
            self.assertEqual(agent._extracted_params, {"clipboard_content": "Meet at 5pm"})

            # Form field + form_guard resolve clipboard content automatically.
            val = goal_rules.value_for_field(goal, "Type a message", {"1234567890"}, extra_slots=agent._extracted_params)
            self.assertEqual(val, "Meet at 5pm")
            fg = form_guard.decide(goal, cands, {"i0": phone, "i1": msg, "i2": send_btn}, [phone, msg], {"1234567890"}, scores=[0.0, 0.0, 9.0, p3.NEG], extra_slots=agent._extracted_params)
            self.assertEqual(fg["promote"], {1: "Meet at 5pm"})

            # VLM context also receives clipboard content.
            agent._vlm_decide({"goal": goal, "step": 2, "reason": "low_confidence"})
            self.assertIn("Clipboard content: Meet at 5pm", agent.vlm_client.calls[0]["messages"][-1]["content"])

    def test_clipboard_unavailable_or_error_does_not_crash(self):
        goal = "Send a message to 1234567890 with the clipboard content in Simple SMS"
        # Missing controller
        agent_no_ctrl = _make_stub_agent([], goal, ["S1"], env=types.SimpleNamespace())
        self.assertEqual(agent_no_ctrl._ensure_clipboard(goal), "")

        # ADB error
        agent_err = _make_stub_agent([], goal, ["S1"], env=types.SimpleNamespace(controller=object()))
        with mock.patch("android_world.env.adb_utils.get_clipboard_contents", side_effect=RuntimeError("clipper missing")):
            self.assertEqual(agent_err._ensure_clipboard(goal), "")

        # SystemCopyToClipboard reset sentinel ignored
        agent_reset = _make_stub_agent([], goal, ["S1"], env=types.SimpleNamespace(controller=object()))
        with mock.patch("android_world.env.adb_utils.get_clipboard_contents", return_value="~~~RESET~~~"):
            self.assertEqual(agent_reset._ensure_clipboard(goal), "")


if __name__ == "__main__":
    unittest.main()
