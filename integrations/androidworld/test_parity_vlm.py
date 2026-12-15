"""Unit tests for H4 MAI-UI-2B prompt, chat-template alternation, defaults, and A11y toggle parity."""
from __future__ import annotations

import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mai_ui_client import MaiUiCompletion, MaiUiOpenAiClient
from mai_ui_fallback import (
    MaiUiConfig,
    MaiUiFallbackController,
    _TrajectoryItem,
    build_query_system_prompt,
)


class _RecordingVlm:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=1024, temperature=0.0, top_p=0.8, top_k=20):
        self.calls.append({
            "messages": messages,
            "images_b64": list(images_b64),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        })
        txt = (
            self.responses.pop(0)
            if self.responses
            else '<thinking>step</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,500]}}</tool_call>'
        )
        return MaiUiCompletion(text=txt)


def _assert_canonical_alternation(testcase: unittest.TestCase, messages, images):
    testcase.assertGreaterEqual(len(messages), 2)
    testcase.assertEqual(messages[0]["role"], "system")
    roles = [m["role"] for m in messages[1:]]
    expected_roles = ["user" if i % 2 == 0 else "assistant" for i in range(len(roles))]
    testcase.assertEqual(roles, expected_roles, f"Non-alternating roles: {roles}")
    testcase.assertEqual(messages[-1]["role"], "user")
    media_count = sum(m["content"].count("<__media__>") for m in messages)
    testcase.assertEqual(media_count, len(images))


class VlmParityMessageFormatTests(unittest.TestCase):
    def test_turn0_single_user_message_packing_and_answer_query(self):
        vlm = _RecordingVlm([
            '<thinking>open wifi</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,300]}}</tool_call>',
            "3",
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig())
        ctrl.decide(
            request_id="r-turn0",
            goal="Turn off Wi-Fi",
            step=0,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
            fallback_reason="low_confidence",
            screen_text="[i0] (500,300) Switch: Wi-Fi",
            prior_actions_text="1. open_app('Settings')",
            clipboard_text="clip-123",
        )
        msgs = vlm.calls[0]["messages"]
        imgs = vlm.calls[0]["images_b64"]
        _assert_canonical_alternation(self, msgs, imgs)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(len(imgs), 1)
        u0 = msgs[1]["content"]
        self.assertTrue(u0.startswith("Turn off Wi-Fi"))
        self.assertIn("<__media__>", u0)
        self.assertIn("Fallback reason: low_confidence", u0)
        self.assertIn("Clipboard content: clip-123", u0)
        self.assertIn("Prior actions:\n1. open_app('Settings')", u0)
        self.assertTrue(u0.endswith("Visible UI elements (0-999 normalized):\n[i0] (500,300) Switch: Wi-Fi"))

        ans = ctrl.answer_query(
            "r-turn0",
            "How many items?",
            b"\x89PNG\r\n\x1a\n",
            qa_screen_text="[i0] (500,500) TextView: 3",
            prior_actions_text="1. open_app('Notes')",
        )
        self.assertEqual(ans, "3")
        qa_msgs = vlm.calls[1]["messages"]
        qa_imgs = vlm.calls[1]["images_b64"]
        _assert_canonical_alternation(self, qa_msgs, qa_imgs)
        self.assertEqual(len(qa_msgs), 2)
        self.assertIn("How many items?", qa_msgs[1]["content"])
        self.assertIn("<__media__>", qa_msgs[1]["content"])
        self.assertIn("Visible UI elements:\n[i0] (500,500) TextView: 3", qa_msgs[1]["content"])

    def test_strict_alternation_across_multi_step_for_history_images_1_2_3(self):
        for hist_n in (1, 2, 3):
            with self.subTest(max_history_images=hist_n):
                vlm = _RecordingVlm()
                ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig(max_history_images=hist_n))
                for step in range(6):
                    ctrl.decide(
                        request_id=f"r-h{hist_n}",
                        goal="Complete multi-step flow",
                        step=step,
                        screenshot_bytes=b"\x89PNG\r\n\x1a\n",
                        screen_width=1080,
                        screen_height=2400,
                        screen_hash=f"sig-{step}",
                        screen_text=f"[i0] (500,500) Button: Step {step}",
                    )
                    call = vlm.calls[-1]
                    _assert_canonical_alternation(self, call["messages"], call["images_b64"])
                    self.assertEqual(len(call["images_b64"]), min(step + 1, hist_n))
                    self.assertIn("Complete multi-step flow", call["messages"][1]["content"])
                    if step >= hist_n:
                        self.assertIn("Earlier steps", call["messages"][1]["content"])
                        self.assertIn(f"step 0:", call["messages"][1]["content"])
                    else:
                        self.assertNotIn("Earlier steps", call["messages"][1]["content"])

    def test_middle_missing_screenshot_never_breaks_alternation_or_media_count(self):
        vlm = _RecordingVlm()
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig(max_history_images=3))
        ctrl.trajectory = [
            _TrajectoryItem(step_index=0, thinking="t0", action={"action": "click", "coordinate": [10, 10]}, screenshot_b64="IMG0"),
            _TrajectoryItem(step_index=1, thinking="t1", action={"action": "wait"}, screenshot_b64=None),
        ]
        msgs, imgs = ctrl.build_messages(goal="Test edge", current_b64="CUR")
        _assert_canonical_alternation(self, msgs, imgs)
        self.assertEqual(imgs, ["IMG0", "CUR"])

    def test_openai_client_preserves_text_and_media_in_single_user_message(self):
        client = MaiUiOpenAiClient("http://127.0.0.1:8080/v1")
        captured = {}

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }).encode("utf-8")

        def _fake_urlopen(req, timeout=60.0):
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            res = client.complete(
                messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Open Settings\n\n<__media__>\n\nVisible UI elements:\n[i0] Wi-Fi"},
                ],
                images_b64=["/9j/fakejpeg"],
            )
        self.assertEqual(res.text, "ok")
        user_content = captured["payload"]["messages"][1]["content"]
        self.assertEqual(len(user_content), 3)
        self.assertEqual(user_content[0], {"type": "text", "text": "Open Settings"})
        self.assertEqual(user_content[1]["type"], "image_url")
        self.assertTrue(user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(user_content[2], {"type": "text", "text": "Visible UI elements:\n[i0] Wi-Fi"})


class VlmParityConfigAndPromptTests(unittest.TestCase):
    def test_h4_defaults_and_env_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = MaiUiConfig.from_env()
        self.assertEqual(cfg.max_history_images, 3)
        self.assertEqual(cfg.context_size, 8192)
        self.assertEqual(cfg.max_tokens, 1024)
        self.assertEqual(cfg.max_image_pixels, 524288)
        self.assertEqual(cfg.qa_max_image_pixels, 786432)
        self.assertTrue(cfg.a11y_in_vlm)

        with mock.patch.dict(
            os.environ,
            {
                "HOPA_MAI_UI_HISTORY_IMAGES": "2",
                "HOPA_MAI_UI_CTX": "4096",
                "HOPA_MAI_UI_MAX_TOKENS": "512",
                "HOPA_MAI_UI_MAX_PIXELS": "262144",
                "HOPA_MAI_UI_QA_MAX_PIXELS": "524288",
                "HOPA_MAI_UI_A11Y_IN_VLM": "0",
            },
            clear=True,
        ):
            ov = MaiUiConfig.from_env()
        self.assertEqual(ov.max_history_images, 2)
        self.assertEqual(ov.context_size, 4096)
        self.assertEqual(ov.max_tokens, 512)
        self.assertEqual(ov.max_image_pixels, 262144)
        self.assertEqual(ov.qa_max_image_pixels, 524288)
        self.assertFalse(ov.a11y_in_vlm)

    def test_a11y_in_vlm_toggle_controls_decide_and_answer_query(self):
        els = [{"ref": "i0", "type": "TextView", "text": "Ideas", "bounds": [0, 100, 500, 200], "visible": True}]
        vlm_off = _RecordingVlm([
            '<thinking>tap Ideas</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[250,150]}}</tool_call>',
            "4",
        ])
        with mock.patch.dict(os.environ, {"HOPA_MAI_UI_A11Y_IN_VLM": "0"}, clear=False):
            cfg_off = MaiUiConfig.from_env()
        ctrl_off = MaiUiFallbackController(vlm_off, config=cfg_off)
        ctrl_off.decide(
            request_id="r-off",
            goal="Count todo items in Ideas",
            step=1,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
            elements=els,
            query=True,
        )
        u_off = vlm_off.calls[0]["messages"][1]["content"]
        self.assertNotIn("Visible UI elements", u_off)
        self.assertNotIn("[i0]", u_off)
        self.assertIn("<__media__>", u_off)
        _assert_canonical_alternation(self, vlm_off.calls[0]["messages"], vlm_off.calls[0]["images_b64"])

        ctrl_off.answer_query("r-off", "Count?", b"\x89PNG\r\n\x1a\n", qa_screen_text="[i0] Ideas")
        qa_off = vlm_off.calls[1]["messages"][1]["content"]
        self.assertNotIn("Visible UI elements", qa_off)
        self.assertNotIn("[i0] Ideas", qa_off)

        vlm_on = _RecordingVlm()
        with mock.patch.dict(os.environ, {"HOPA_MAI_UI_A11Y_IN_VLM": "1"}, clear=False):
            cfg_on = MaiUiConfig.from_env()
        ctrl_on = MaiUiFallbackController(vlm_on, config=cfg_on)
        ctrl_on.decide(
            request_id="r-on",
            goal="Count todo items in Ideas",
            step=1,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
            elements=els,
            query=True,
        )
        self.assertEqual(len(vlm_on.calls[0]["messages"]), 2)
        u_on = vlm_on.calls[0]["messages"][1]["content"]
        self.assertIn("Visible UI elements (0-999 normalized):\n[i0]", u_on)
        self.assertIn("Ideas", u_on)

    def test_query_system_prompt_removes_premature_answer_bias(self):
        prompt = build_query_system_prompt()
        self.assertTrue(prompt.startswith("You are a GUI agent."))
        self.assertNotIn("Do NOT tap an item", prompt)
        self.assertNotIn("answer immediately", prompt)
        self.assertIn("open on screen", prompt.lower())
        self.assertIn("navigate first", prompt.lower())

    def test_quantization_inferred_from_q8_0_gguf_basename_when_unset(self):
        with mock.patch.dict(os.environ, {"HOPA_MAI_UI_LLM_GGUF": r"C:\models\MAI-UI-2B.Q8_0.gguf"}, clear=True):
            self.assertEqual(MaiUiConfig.from_env().quantization, "Q8_0")
        with mock.patch.dict(
            os.environ,
            {"HOPA_MAI_UI_LLM_GGUF": "/models/mai-ui-2b-q8_0.gguf", "HOPA_MAI_UI_QUANTIZATION": ""},
            clear=True,
        ):
            self.assertEqual(MaiUiConfig.from_env().quantization, "Q8_0")
        with mock.patch.dict(
            os.environ,
            {"HOPA_MAI_UI_LLM_GGUF": r"C:\models\q8_0\MAI-UI-2B.Q4_K_M.gguf"},
            clear=True,
        ):
            self.assertEqual(MaiUiConfig.from_env().quantization, "Q4_K_M")
        with mock.patch.dict(
            os.environ,
            {"HOPA_MAI_UI_LLM_GGUF": r"C:\models\MAI-UI-2B.Q8_0.gguf", "HOPA_MAI_UI_QUANTIZATION": "Q4_K_M"},
            clear=True,
        ):
            self.assertEqual(MaiUiConfig.from_env().quantization, "Q4_K_M")


if __name__ == "__main__":
    unittest.main()
