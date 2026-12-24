"""Offline unit tests for the Holo3.1-4B fallback prompt builder, tool schemas, and reply parser.

No network, no external deps: stdlib ``unittest`` only. Completions are built with
``HoloCompletion`` from ``holo_client`` (task 1.1) so the parser is exercised against
the exact object shape it will see in production.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from holo_client import HoloCompletion, HoloConfig, apply_holo_settings
from holo_fallback import (
    COMPRESSED_COORD_NOTE,
    HOLO_ACTION_NAMES,
    HOLO_TOOLS,
    OVERLAP_SCORE_WEIGHT,
    HoloFallbackController,
    build_holo_messages,
    build_holo_system_prompt,
    candidate_node_text,
    format_compressed_a11y,
    goal_token_overlap_scores,
    holo_top_k,
    parse_holo_reply,
    rank_a11y_elements,
    resolve_vlm_backend,
    scores_unrankable,
)
from mai_ui_fallback import MaiUiConfig, _TrajectoryItem, _extract_model_response
from runtime_logger import ModelRuntimeLogger


def _completion(text="", reasoning="", tool_calls=None):
    return HoloCompletion(text=text, reasoning=reasoning, tool_calls=tool_calls or [])


# Authoritative MAI-UI action vocabulary (MaiUiActionType: CLICK/LONG_PRESS/TYPE/
# SWIPE/DRAG/OPEN/SYSTEM_BUTTON/WAIT/ASK_USER/ANSWER/TERMINATE). Hardcoded here so
# the test cannot drift into a tautology with the in-file HOLO_ACTION_NAMES.
AUTHORITATIVE_ACTION_NAMES = frozenset({
    "click", "long_press", "type", "swipe", "drag", "open",
    "system_button", "wait", "ask_user", "answer", "terminate",
})

# parse_holo_reply must return exactly this 4-key shape, matching
# parse_mai_ui_output. There must be no top-level "stop" key anywhere.
EXPECTED_REPLY_KEYS = frozenset({"thinking", "action", "repaired", "warnings"})


class HoloToolsTests(unittest.TestCase):
    def test_tool_names_cover_full_action_vocabulary_exactly(self):
        names = sorted(t["function"]["name"] for t in HOLO_TOOLS)
        self.assertEqual(names, sorted(AUTHORITATIVE_ACTION_NAMES))
        self.assertEqual(sorted(HOLO_ACTION_NAMES), sorted(AUTHORITATIVE_ACTION_NAMES))

    def test_tool_schemas_have_required_params(self):
        for t in HOLO_TOOLS:
            self.assertEqual(t["type"], "function")
            fn = t["function"]
            self.assertIn(fn["name"], AUTHORITATIVE_ACTION_NAMES)
            params = fn["parameters"]
            self.assertEqual(params["type"], "object")
            self.assertIsInstance(params.get("required"), list)
            self.assertTrue(params["required"], f"{fn['name']} missing required params")


class HoloMessagesTests(unittest.TestCase):
    def test_build_messages_wraps_screenshot_in_observation_with_media(self):
        msgs = build_holo_messages(
            goal="Turn on Wi-Fi", step=0, screen_width=1080, screen_height=2400,
        )
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], build_holo_system_prompt())
        user = msgs[-1]
        self.assertEqual(user["role"], "user")
        content = user["content"]
        self.assertTrue(content.startswith("<observation>\n"), content)
        self.assertTrue(content.endswith("</observation>"), content)
        self.assertIn("<__media__>", content)
        self.assertIn("Goal: Turn on Wi-Fi", content)

    def test_trajectory_replay_caps_screenshots_at_three(self):
        trajectory = [
            (f"h{i}", {"action": "click", "coordinate": [100, 100]}) for i in range(5)
        ]
        msgs = build_holo_messages(
            goal="Goal", step=5, screen_width=1080, screen_height=2400,
            trajectory=trajectory,
        )
        screenshot_turns = [
            m for m in msgs if m["role"] == "user" and "<__media__>" in m["content"]
        ]
        self.assertEqual(len(screenshot_turns), 3)
        assistant = [m for m in msgs if m["role"] == "assistant"]
        self.assertEqual(len(assistant), 2)
        self.assertIn("tool_calls", assistant[0])
        self.assertEqual(assistant[0]["tool_calls"][0]["function"]["name"], "click")

    def test_max_history_images_one_replays_zero_prior(self):
        trajectory = [
            (f"h{i}", {"action": "click", "coordinate": [100, 100]}) for i in range(3)
        ]
        msgs = build_holo_messages(
            goal="Goal", step=3, screen_width=1080, screen_height=2400,
            trajectory=trajectory, max_history_images=1,
        )
        screenshot_turns = [
            m for m in msgs if m["role"] == "user" and "<__media__>" in m["content"]
        ]
        # cap==1: zero replayed prior entries + exactly one screenshot user turn
        # (the current screen) carrying exactly one <__media__> placeholder.
        self.assertEqual(len(screenshot_turns), 1)
        self.assertEqual(screenshot_turns[0]["content"].count("<__media__>"), 1)
        assistant = [m for m in msgs if m["role"] == "assistant"]
        self.assertEqual(len(assistant), 0)
        self.assertEqual(msgs[-1]["role"], "user")

    def test_max_history_images_zero_and_negative_replay_zero_prior(self):
        trajectory = [
            (f"h{i}", {"action": "click", "coordinate": [100, 100]}) for i in range(3)
        ]
        for n in (0, -1, -5):
            msgs = build_holo_messages(
                goal="Goal", step=3, screen_width=1080, screen_height=2400,
                trajectory=trajectory, max_history_images=n,
            )
            screenshot_turns = [
                m for m in msgs if m["role"] == "user" and "<__media__>" in m["content"]
            ]
            assistant = [m for m in msgs if m["role"] == "assistant"]
            # Clamped to the floor (1): zero replayed prior entries + exactly one
            # screenshot user turn (the current screen).
            self.assertEqual(len(screenshot_turns), 1, f"max_history_images={n}")
            self.assertEqual(len(assistant), 0, f"max_history_images={n}")

    def test_max_history_images_above_max_clamps_to_two_prior_replays(self):
        trajectory = [
            (f"h{i}", {"action": "click", "coordinate": [100, 100]}) for i in range(5)
        ]
        for n in (4, 1000):
            msgs = build_holo_messages(
                goal="Goal", step=5, screen_width=1080, screen_height=2400,
                trajectory=trajectory, max_history_images=n,
            )
            screenshot_turns = [
                m for m in msgs if m["role"] == "user" and "<__media__>" in m["content"]
            ]
            assistant = [m for m in msgs if m["role"] == "assistant"]
            # Clamped to MAX_SCREENSHOTS (3): exactly 2 replayed prior entries +
            # the current screenshot -> 3 total screenshot turns.
            self.assertEqual(len(screenshot_turns), 3, f"max_history_images={n}")
            self.assertEqual(len(assistant), 2, f"max_history_images={n}")

    def test_trajectory_replay_interleaves_assistant_tool_and_user_strictly(self):
        trajectory = [
            ("h0", {"action": "click", "coordinate": [100, 100]}),
            ("h1", {"action": "type", "text": "pixel 9"}),
        ]
        msgs = build_holo_messages(
            goal="Goal", step=2, screen_width=1080, screen_height=2400,
            trajectory=trajectory,
        )
        # Drop the leading system message: the replay is user -> assistant ->
        # tool -> user -> assistant -> tool -> final user.
        replay = msgs[1:]
        self.assertEqual(replay[-1]["role"], "user")
        # The final current-screen user turn is a user turn, so the sequence of
        # non-final turns must alternate user/assistant/tool and end right before
        # the final user turn.
        body = replay[:-1]
        self.assertTrue(body, "expected prior replay turns before the final user")
        expected_roles = ["user", "assistant", "tool"] * len(trajectory)
        self.assertEqual([m["role"] for m in body], expected_roles)
        # Every assistant with tool_calls is immediately followed by a matching
        # tool message carrying tool_call_id f"call_<idx>" and content "ok".
        for i in range(0, len(body), 3):
            user, assistant, tool = body[i], body[i + 1], body[i + 2]
            self.assertEqual(user["role"], "user")
            self.assertIn("<__media__>", user["content"])
            self.assertEqual(assistant["role"], "assistant")
            self.assertIn("tool_calls", assistant)
            call_id = assistant["tool_calls"][0]["id"]
            self.assertEqual(tool["role"], "tool")
            self.assertEqual(tool["tool_call_id"], call_id)
            self.assertEqual(tool["content"], "ok")
            self.assertNotIn("<__media__>", tool["content"])
        # No trailing assistant/tool messages after the final user turn.
        self.assertEqual(msgs[-1]["role"], "user")

    def test_tool_result_messages_use_matching_call_ids(self):
        trajectory = [
            ("h0", {"action": "click", "coordinate": [100, 100]}),
            ("h1", {"action": "open", "text": "Settings"}),
        ]
        msgs = build_holo_messages(
            goal="Goal", step=2, screen_width=1080, screen_height=2400,
            trajectory=trajectory,
        )
        assistant_ids = [
            m["tool_calls"][0]["id"]
            for m in msgs if m["role"] == "assistant"
        ]
        tool_ids = [
            m["tool_call_id"]
            for m in msgs if m["role"] == "tool"
        ]
        self.assertEqual(assistant_ids, ["call_0", "call_1"])
        self.assertEqual(tool_ids, ["call_0", "call_1"])
        # No <__media__> placeholder ever appears in a tool message.
        for m in msgs:
            if m["role"] == "tool":
                self.assertNotIn("<__media__>", m.get("content", ""))
                self.assertEqual(m.get("content"), "ok")

    def test_has_screenshot_false_omits_final_media(self):
        msgs = build_holo_messages(
            goal="Goal", step=0, screen_width=1080, screen_height=2400,
            has_screenshot=False,
        )
        last = msgs[-1]
        self.assertEqual(last["role"], "user")
        self.assertNotIn("<__media__>", last["content"])
        self.assertIn("Goal: Goal", last["content"])

    def test_context_inputs_render_in_current_observation_when_provided(self):
        msgs = build_holo_messages(
            goal="Goal", step=0, screen_width=1080, screen_height=2400,
            focus_hint="tap the toggle",
            post_type_feedback="typed text did not appear",
            clipboard_text="hola",
            previous_failure_reason="app did not open",
            launched_apps=["Settings", "Chrome"],
            a11y_diff_text="new node: toggle",
            unchanged_screen=True,
            query=True,
        )
        content = msgs[-1]["content"]
        self.assertIn("Focus hint: tap the toggle", content)
        self.assertIn("Type feedback: typed text did not appear", content)
        self.assertIn("Clipboard: hola", content)
        self.assertIn("Previous failure: app did not open", content)
        self.assertIn("Launched apps: Settings, Chrome", content)
        self.assertIn("UI changes:\nnew node: toggle", content)
        self.assertIn("Screen unchanged from previous step.", content)
        self.assertIn(
            "Query mode: answer the user's question using the screen content; "
            "end with the answer tool.",
            content,
        )

    def test_context_inputs_absent_when_empty(self):
        msgs = build_holo_messages(
            goal="Goal", step=0, screen_width=1080, screen_height=2400,
        )
        content = msgs[-1]["content"]
        for label in (
            "Focus hint:",
            "Type feedback:",
            "Clipboard:",
            "Previous failure:",
            "Launched apps:",
            "UI changes:",
            "Screen unchanged from previous step.",
            "Query mode:",
        ):
            self.assertNotIn(label, content)

    def test_context_inputs_do_not_leak_into_prior_turns(self):
        trajectory = [
            ("h0", {"action": "click", "coordinate": [100, 100]}),
        ]
        msgs = build_holo_messages(
            goal="Goal", step=1, screen_width=1080, screen_height=2400,
            trajectory=trajectory,
            focus_hint="tap the toggle",
            post_type_feedback="typed text did not appear",
            clipboard_text="hola",
            previous_failure_reason="app did not open",
            launched_apps=["Settings", "Chrome"],
            a11y_diff_text="new node: toggle",
            unchanged_screen=True,
            query=True,
        )
        prior = msgs[1:-1]
        for m in prior:
            content = m.get("content", "")
            if isinstance(content, str):
                for label in (
                    "Focus hint:",
                    "Type feedback:",
                    "Clipboard:",
                    "Previous failure:",
                    "Launched apps:",
                    "UI changes:",
                    "Screen unchanged from previous step.",
                    "Query mode:",
                ):
                    self.assertNotIn(label, content)
        # The current observation turn does carry them.
        self.assertIn("Focus hint: tap the toggle", msgs[-1]["content"])


class HoloParserTests(unittest.TestCase):
    def test_click_coordinates_rescaled_from_1000_to_999(self):
        c = _completion(tool_calls=[{"name": "click", "arguments": '{"coordinate": [500, 1000]}'}])
        r = parse_holo_reply(c)
        self.assertEqual(r["action"]["action"], "click")
        self.assertEqual(r["action"]["coordinate"], [499, 999])

    def test_answer_tool_maps_to_answer_shape(self):
        c = _completion(tool_calls=[{"name": "answer", "arguments": '{"text": "Wi-Fi is off."}'}])
        r = parse_holo_reply(c)
        self.assertEqual(set(r.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r["action"]["action"], "answer")
        self.assertEqual(r["action"]["text"], "Wi-Fi is off.")
        self.assertNotIn("stop", r["action"])
        self.assertFalse(r["repaired"])

    def test_ask_user_tool_maps_to_ask_user_shape(self):
        c = _completion(tool_calls=[{"name": "ask_user", "arguments": '{"text": "Confirm delete?"}'}])
        r = parse_holo_reply(c)
        self.assertEqual(set(r.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r["action"], {"action": "ask_user", "text": "Confirm delete?"})

    def test_terminate_tool_maps_success_and_fail(self):
        ok = _completion(tool_calls=[{"name": "terminate", "arguments": '{"status": "success"}'}])
        r1 = parse_holo_reply(ok)
        self.assertEqual(set(r1.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r1["action"], {"action": "terminate", "status": "success"})

        bad = _completion(tool_calls=[{"name": "terminate", "arguments": '{"status": "fail"}'}])
        r2 = parse_holo_reply(bad)
        self.assertEqual(set(r2.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r2["action"], {"action": "terminate", "status": "fail"})

    def test_terminate_tool_defaults_status_to_success(self):
        c = _completion(tool_calls=[{"name": "terminate", "arguments": '{}'}])
        r = parse_holo_reply(c)
        self.assertEqual(set(r.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r["action"], {"action": "terminate", "status": "success"})

    def test_click_maps_to_click_shape(self):
        c = _completion(tool_calls=[{"name": "click", "arguments": '{"coordinate": [100, 100]}'}])
        r = parse_holo_reply(c)
        self.assertEqual(set(r.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r["action"]["action"], "click")

    def test_swipe_direction_inferred_from_start_end(self):
        right = _completion(tool_calls=[
            {"name": "swipe",
             "arguments": '{"start_coordinate": [100, 100], "end_coordinate": [500, 110]}'},
        ])
        r1 = parse_holo_reply(right)
        self.assertEqual(r1["action"]["direction"], "right")

        down = _completion(tool_calls=[
            {"name": "swipe",
             "arguments": '{"start_coordinate": [500, 100], "end_coordinate": [500, 400]}'},
        ])
        r2 = parse_holo_reply(down)
        self.assertEqual(r2["action"]["direction"], "down")

    def test_remaining_action_mappings(self):
        cases = [
            ('{"text": "pixel 9"}', "type", {"action": "type", "text": "pixel 9"}),
            ('{"app": "Settings"}', "open", {"action": "open", "text": "Settings"}),
            ('{"button": "back"}', "system_button", {"action": "system_button", "button": "back"}),
            ('{"seconds": 2}', "wait", {"action": "wait", "seconds": 2}),
            ('{"coordinate": [250, 500]}', "long_press",
             {"action": "long_press", "coordinate": [249, 499]}),
            ('{"start_coordinate": [100, 500], "end_coordinate": [800, 500]}', "drag",
             {"action": "drag", "start_coordinate": [99, 499], "end_coordinate": [799, 499]}),
        ]
        for args, name, expected in cases:
            r = parse_holo_reply(_completion(tool_calls=[{"name": name, "arguments": args}]))
            self.assertEqual(r["action"], expected, f"tool={name}")

    def test_malformed_reply_falls_back_to_text_parse_with_repair(self):
        c = _completion(text='{"action": "type", "text": "hello"}', tool_calls=[])
        r = parse_holo_reply(c)
        self.assertEqual(r["action"]["action"], "type")
        self.assertEqual(r["action"]["text"], "hello")
        self.assertTrue(r["repaired"])
        self.assertTrue(r["warnings"])

    def test_empty_reply_yields_terminate_action(self):
        r = parse_holo_reply(_completion(text="", tool_calls=[]))
        self.assertEqual(set(r.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r["action"]["action"], "terminate")
        self.assertEqual(r["action"]["status"], "fail")
        self.assertTrue(r["repaired"])

    def test_fallback_text_answer_yields_answer_shape(self):
        c = _completion(text='{"action": "answer", "text": "done"}', tool_calls=[])
        r = parse_holo_reply(c)
        self.assertEqual(set(r.keys()), EXPECTED_REPLY_KEYS)
        self.assertEqual(r["action"]["action"], "answer")
        self.assertEqual(r["action"]["text"], "done")


class _FakeToolClient:
    """Minimal tool-calling client that records each `complete_tools` call and
    returns a fixed `HoloCompletion`."""

    def __init__(self, completion):
        self.completion = completion
        self.calls = []

    def complete_tools(self, messages, images_b64, tools, tool_choice="required",
                       max_tokens=1024, temperature=0.8, top_p=None, top_k=None):
        self.calls.append({
            "messages": messages,
            "images_b64": images_b64,
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        })
        return self.completion


class _FakeTextClient:
    """Minimal text-completion client that records each `complete` call and
    returns a fixed text-only `HoloCompletion` (the QA path)."""

    def __init__(self, completion):
        self.completion = completion
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=1024, temperature=0.8,
                 top_p=0.8, top_k=20):
        self.calls.append({
            "messages": messages,
            "images_b64": images_b64,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        })
        return self.completion


class BackendSelectionTests(unittest.TestCase):
    """Backend-selection helper (`resolve_vlm_backend`) used by the agent `__init__`."""

    def test_backend_unset_defaults_to_mai_ui(self):
        self.assertEqual(resolve_vlm_backend({}), "mai_ui")

    def test_backend_explicit_mai_ui(self):
        self.assertEqual(resolve_vlm_backend({"HOPA_VLM_BACKEND": "mai_ui"}), "mai_ui")

    def test_backend_holo_selected(self):
        self.assertEqual(
            resolve_vlm_backend({
                "HOPA_VLM_BACKEND": "holo",
                "HOPA_HOLO_OPENAI_URL": "http://127.0.0.1:8080/v1",
            }),
            "holo",
        )

    def test_backend_holo_missing_url_raises(self):
        with self.assertRaises(RuntimeError):
            resolve_vlm_backend({"HOPA_VLM_BACKEND": "holo"})

    def test_backend_unknown_raises(self):
        with self.assertRaises(RuntimeError):
            resolve_vlm_backend({"HOPA_VLM_BACKEND": "bogus"})


class HoloConfigCopyTests(unittest.TestCase):
    """The holo branch in ``HopaAWAgentWithMaiFallback.__init__`` copies
    ``HoloConfig`` runtime settings onto an env-seeded ``MaiUiConfig`` (via
    ``aw_agent_mai_fallback.apply_holo_config`` -> ``holo_client.apply_holo_settings``)
    so the controller inherits the Holo temperature/max_tokens/context instead of
    the MAI-UI defaults.

    ``aw_agent_mai_fallback`` cannot be imported here (it pulls in ``android_world``
    through ``aw_agent_p6``), so these tests drive the shared
    ``holo_client.apply_holo_settings`` helper directly and run the real
    ``HoloFallbackController`` to prove the copied values reach the client.
    """

    def test_default_holo_settings_are_copied(self):
        holo = HoloConfig.from_env()
        mai = MaiUiConfig()
        apply_holo_settings(mai, holo)
        # Holo's default temperature is 0.8, not MAI-UI's 0.0.
        self.assertEqual(mai.temperature, 0.8)
        self.assertEqual(mai.max_tokens, 1024)
        self.assertEqual(mai.model_name, "Holo3.1-4B")
        self.assertEqual(mai.quantization, "Q4_K_M")
        self.assertEqual(mai.context_size, 8192)

    def test_holo_env_settings_flow_through(self):
        with mock.patch.dict(
            os.environ,
            {
                "HOPA_HOLO_TEMPERATURE": "0.3",
                "HOPA_HOLO_MAX_TOKENS": "512",
                "HOPA_HOLO_CTX": "4096",
                "HOPA_HOLO_MODEL_NAME": "Holo3.1-4B-Q5_K_M",
            },
        ):
            holo = HoloConfig.from_env()
            mai = MaiUiConfig()
            apply_holo_settings(mai, holo)
        self.assertEqual(mai.temperature, 0.3)
        self.assertEqual(mai.max_tokens, 512)
        self.assertEqual(mai.context_size, 4096)
        self.assertEqual(mai.model_name, "Holo3.1-4B-Q5_K_M")

    def test_mai_ui_runtime_defaults_are_preserved(self):
        mai = MaiUiConfig()
        apply_holo_settings(mai, HoloConfig.from_env())
        self.assertEqual(mai.top_p, 0.8)
        self.assertEqual(mai.top_k, 20)
        self.assertEqual(mai.max_history_images, 3)
        self.assertEqual(mai.confidence_threshold, 0.30)
        self.assertEqual(mai.redact_logs, False)

    def test_controller_uses_copied_temperature_and_max_tokens(self):
        mai = MaiUiConfig()
        apply_holo_settings(mai, HoloConfig.from_env())
        client = _FakeToolClient(
            _completion(tool_calls=[{"name": "click", "arguments": '{"coordinate": [500, 500]}'}])
        )
        ctrl = HoloFallbackController(client, config=mai)
        ctrl.decide(
            request_id="r1",
            goal="Turn on Wi-Fi",
            step=0,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
        )
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["temperature"], 0.8)
        self.assertEqual(client.calls[0]["max_tokens"], 1024)
        self.assertEqual(client.calls[0]["top_p"], mai.top_p)
        self.assertEqual(client.calls[0]["top_k"], mai.top_k)


class HoloControllerTests(unittest.TestCase):
    """HoloFallbackController end-to-end via MaiUiFallbackController.decide()."""

    def _decide(self, completion, telemetry=None):
        client = _FakeToolClient(completion)
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(client, config=cfg, telemetry=telemetry)
        result = ctrl.decide(
            request_id="r1",
            goal="Turn on Wi-Fi",
            step=0,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
        )
        return ctrl, client, result

    def test_decide_click_returns_normalized_action_shape(self):
        comp = _completion(tool_calls=[{"name": "click", "arguments": '{"coordinate": [500, 1000]}'}])
        _, client, result = self._decide(comp)
        self.assertEqual(result["action"]["action"], "click")
        self.assertEqual(result["action"]["coordinate"], [499, 999])
        self.assertFalse(result["stop"])
        # The backend was driven through complete_tools with tool_choice="required"
        # and the full Holo tool schema.
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["tool_choice"], "required")
        self.assertEqual(client.calls[0]["tools"], HOLO_TOOLS)

    def test_decide_telemetry_records_holo_identifiers(self):
        comp = _completion(tool_calls=[{"name": "click", "arguments": '{"coordinate": [500, 1000]}'}])
        logger = ModelRuntimeLogger()
        self._decide(comp, telemetry=logger)
        self.assertEqual(len(logger.records), 1)
        rec = logger.records[0]
        self.assertEqual(rec["model_name"], "Holo3.1-4B")
        self.assertEqual(rec["quantization"], "Q4_K_M")
        self.assertEqual(rec["model_role"], "fallback_vlm")
        self.assertTrue(rec["fallback_triggered"])

    def test_decide_telemetry_model_response_non_empty_for_tool_call_reply(self):
        # A tool-calling reply leaves HoloCompletion.text empty; the telemetry
        # model_response must fall back to the serialized tool_calls JSON.
        tool_calls = [{"name": "click", "arguments": '{"coordinate": [500, 1000]}'}]
        comp = _completion(tool_calls=tool_calls)
        logger = ModelRuntimeLogger()
        self._decide(comp, telemetry=logger)
        self.assertEqual(len(logger.records), 1)
        rec = logger.records[0]
        self.assertTrue(rec["model_response"])
        self.assertEqual(json.loads(rec["model_response"]), tool_calls)

    def test_extract_model_response_text_only_no_tool_calls_attr(self):
        # MAI-UI completions carry only `.text` (no `.tool_calls` attribute); the
        # guarded helper must return that text without crashing.
        class _TextOnlyCompletion:
            text = "Wi-Fi is off."

        self.assertEqual(_extract_model_response(_TextOnlyCompletion()), "Wi-Fi is off.")

    def test_extract_model_response_empty_text_no_tool_calls_attr_returns_empty(self):
        class _EmptyTextOnlyCompletion:
            text = ""

        self.assertEqual(_extract_model_response(_EmptyTextOnlyCompletion()), "")

    def test_extract_model_response_empty_text_with_tool_calls_returns_json(self):
        tool_calls = [{"name": "answer", "arguments": '{"text": "off"}'}]
        comp = _completion(tool_calls=tool_calls)
        self.assertEqual(_extract_model_response(comp), json.dumps(tool_calls))

    def test_decide_answer_tool_returns_answer_without_stop(self):
        comp = _completion(tool_calls=[{"name": "answer", "arguments": '{"text": "Wi-Fi is off."}'}])
        _, _, result = self._decide(comp)
        self.assertEqual(result["action"]["action"], "answer")
        self.assertEqual(result["action"]["text"], "Wi-Fi is off.")
        self.assertNotIn("stop", result["action"])
        self.assertFalse(result["stop"])

    def test_answer_query_returns_text_via_invoke_vlm_qa(self):
        comp = _completion(text="Wi-Fi is off.")
        client = _FakeTextClient(comp)
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(client, config=cfg)
        answer = ctrl.answer_query(
            request_id="r1",
            goal="Is Wi-Fi on?",
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
        )
        self.assertEqual(answer, "Wi-Fi is off.")
        # QA routed through plain complete() (not complete_tools), with the
        # config's top_p/top_k and no tool_choice.
        self.assertEqual(len(client.calls), 1)
        call = client.calls[0]
        self.assertEqual(call["top_p"], cfg.top_p)
        self.assertEqual(call["top_k"], cfg.top_k)
        self.assertNotIn("tool_choice", call)

    def test_empty_current_screenshot_omits_final_media_turn(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        messages, images = ctrl._build_decision_messages(
            goal="Turn on Wi-Fi",
            current_b64="",
            step=0,
            screen_width=1080,
            screen_height=2400,
        )
        self.assertEqual(images, [])
        last = messages[-1]
        self.assertEqual(last["role"], "user")
        self.assertNotIn("<__media__>", last["content"])
        self.assertIn("Goal: Turn on Wi-Fi", last["content"])
        # Placeholder count stays aligned with the (empty) image list.
        placeholders = sum(
            m["content"].count("<__media__>")
            for m in messages
            if m["role"] == "user" and isinstance(m["content"], str)
        )
        self.assertEqual(placeholders, len(images))

    def test_max_history_images_one_passes_single_screenshot(self):
        cfg = MaiUiConfig(
            model_name="Holo3.1-4B", quantization="Q4_K_M", max_history_images=1,
        )
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        ctrl.trajectory = [
            _TrajectoryItem(
                step_index=i,
                thinking="",
                action={"action": "click", "coordinate": [100, 100]},
                screenshot_b64=f"shot{i}",
            )
            for i in range(3)
        ]
        messages, images = ctrl._build_decision_messages(
            goal="Turn on Wi-Fi",
            current_b64="current",
            step=3,
            screen_width=1080,
            screen_height=2400,
        )
        # cap==1: only the current screenshot is passed (zero prior replays), and
        # the images list stays aligned with the <__media__> placeholder count.
        self.assertEqual(images, ["current"])
        placeholders = sum(
            m["content"].count("<__media__>")
            for m in messages
            if m["role"] == "user" and isinstance(m["content"], str)
        )
        self.assertEqual(placeholders, 1)
        assistant = [m for m in messages if m["role"] == "assistant"]
        self.assertEqual(len(assistant), 0)


class A11yTopKCompressorTests(unittest.TestCase):
    """A11y top-K compressor for Holo decision prompts (critic-APPROVED spec)."""

    @staticmethod
    def _el(cls, text="", clickable=False, editable=False, focused=False,
            checked=False, bounds=(0, 0, 100, 100), rid=None):
        el = {
            "class_name": cls,
            "text": text,
            "clickable": clickable,
            "editable": editable,
            "focused": focused,
            "checked": checked,
            "bounds": list(bounds),
        }
        if rid is not None:
            el["resource_id"] = rid
        return el

    def test_k_cap_min_of_top_k_and_ranked_count(self):
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(12)
        ]
        ranked = rank_a11y_elements(elements, 1080, 2400, 8)
        self.assertEqual(len(ranked), 8)

    def test_top_k_zero_returns_empty_list(self):
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(5)
        ]
        self.assertEqual(rank_a11y_elements(elements, 1080, 2400, 0), [])

    def test_interactable_labeled_button_outranks_plain_view(self):
        button = self._el("android.widget.Button", text="OK", clickable=True,
                          bounds=(100, 100, 200, 200))
        view = self._el("android.view.View", text="", clickable=False,
                        bounds=(0, 0, 1000, 1000))
        ranked = rank_a11y_elements([view, button], 1080, 2400, 2)
        self.assertEqual(len(ranked), 2)
        self.assertIs(ranked[0][1], button)
        self.assertIs(ranked[1][1], view)

    def test_empty_tree_returns_empty_list(self):
        self.assertEqual(rank_a11y_elements([], 1080, 2400, 8), [])
        self.assertEqual(format_compressed_a11y([], 1080, 2400, 8), "")

    def test_qa_turn_keeps_full_tree_unchanged(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(12)
        ]
        messages, _ = ctrl._build_decision_messages(
            goal="g", current_b64="shot", step=0,
            screen_width=1080, screen_height=2400,
            screen_text="FULL TREE", elements=elements, query=True,
        )
        content = messages[-1]["content"]
        self.assertIn("FULL TREE", content)
        self.assertNotIn("UI element coordinates are 0-1000", content)

    def test_holo_top_k_env_zero_disables_compression(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(12)
        ]
        with mock.patch.dict(os.environ, {"HOPA_HOLO_TOP_K": "0"}):
            self.assertEqual(holo_top_k(), 0)
            ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
            messages, _ = ctrl._build_decision_messages(
                goal="g", current_b64="shot", step=0,
                screen_width=1080, screen_height=2400,
                screen_text="FULL TREE", elements=elements,
            )
        content = messages[-1]["content"]
        self.assertIn("FULL TREE", content)
        self.assertNotIn("UI element coordinates are 0-1000", content)

    def test_action_turn_compresses_and_adds_coordinate_note(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(20)
        ]
        messages, _ = ctrl._build_decision_messages(
            goal="g", current_b64="shot", step=0,
            screen_width=1080, screen_height=2400,
            screen_text="FULL TREE", elements=elements,
            element_scores=[float(i) for i in range(20)],
        )
        content = messages[-1]["content"]
        # Full tree text is replaced by the compressed top-K (8 of 20) lines.
        self.assertNotIn("FULL TREE", content)
        self.assertIn("UI element coordinates are 0-1000; emit tool outputs in 0-1000.", content)
        # Additive blend: identical heuristics, so mmbert scores (i) decide the
        # order — the highest-scored elements survive, the lowest are dropped.
        self.assertIn("button 19", content)
        self.assertNotIn("button 0", content)

    def test_sparse_screen_keeps_full_tree(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(13)
        ]
        messages, _ = ctrl._build_decision_messages(
            goal="g", current_b64="shot", step=0,
            screen_width=1080, screen_height=2400,
            screen_text="FULL TREE", elements=elements,
            element_scores=[float(i) for i in range(13)],
        )
        content = messages[-1]["content"]
        self.assertIn("FULL TREE", content)
        self.assertNotIn("UI element coordinates are 0-1000", content)

    def test_a11y_in_vlm_false_disables_compression(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M", a11y_in_vlm=False)
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(12)
        ]
        messages, _ = ctrl._build_decision_messages(
            goal="g", current_b64="shot", step=0,
            screen_width=1080, screen_height=2400,
            screen_text="FULL TREE", elements=elements,
            element_scores=[float(i) for i in range(12)],
        )
        content = messages[-1]["content"]
        self.assertIn("FULL TREE", content)
        self.assertNotIn("UI element coordinates are 0-1000", content)

    def test_elements_none_falls_back_to_full_tree(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        messages, _ = ctrl._build_decision_messages(
            goal="g", current_b64="shot", step=0,
            screen_width=1080, screen_height=2400,
            screen_text="FULL TREE", elements=None,
        )
        content = messages[-1]["content"]
        self.assertIn("FULL TREE", content)
        self.assertNotIn("UI element coordinates are 0-1000", content)

    def test_full_tree_when_scores_none(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(12)
        ]
        messages, _ = ctrl._build_decision_messages(
            goal="g", current_b64="shot", step=0,
            screen_width=1080, screen_height=2400,
            screen_text="FULL TREE", elements=elements,
        )
        content = messages[-1]["content"]
        self.assertIn("FULL TREE", content)
        self.assertNotIn("UI element coordinates are 0-1000", content)

    def test_full_tree_when_scores_unrankable(self):
        cfg = MaiUiConfig(model_name="Holo3.1-4B", quantization="Q4_K_M")
        ctrl = HoloFallbackController(_FakeToolClient(_completion()), config=cfg)
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(12)
        ]
        messages, _ = ctrl._build_decision_messages(
            goal="g", current_b64="shot", step=0,
            screen_width=1080, screen_height=2400,
            screen_text="FULL TREE", elements=elements,
            element_scores=[0.5] * 12,
        )
        content = messages[-1]["content"]
        self.assertIn("FULL TREE", content)
        self.assertNotIn("UI element coordinates are 0-1000", content)

    def test_keyboard_open_keys_filtered(self):
        keyboard = dict(
            self._el("android.widget.Button", text="q", clickable=True, bounds=(0, 0, 50, 50)),
            package_name="com.google.android.inputmethod.latin",
        )
        elements = [
            self._el("android.widget.Button", text="key 1", clickable=True, bounds=(0, 0, 50, 50)),
            keyboard,
            self._el("android.widget.Button", text="key 3", clickable=True, bounds=(0, 0, 50, 50)),
        ]
        ranked = rank_a11y_elements(elements, 1080, 2400, 8)
        self.assertEqual(len(ranked), 2)
        kept = [el for _score, el in ranked]
        self.assertNotIn(keyboard, kept)

    def test_mmbert_score_ordering_is_additive(self):
        # Identical heuristics: the mmbert scores alone determine the order.
        elements = [
            self._el("android.widget.Button", text=f"button {i}", clickable=True)
            for i in range(4)
        ]
        ranked = rank_a11y_elements(elements, 1080, 2400, 4, [0.1, 0.9, 0.2, 0.5])
        self.assertEqual([el["text"] for _score, el in ranked], ["button 1", "button 3", "button 2", "button 0"])

    def test_additive_blend_keeps_heuristic_weight(self):
        # A high mmbert score does not override a much stronger heuristic: the
        # additive formula sums _rank_score + element_scores, it never replaces.
        plain = self._el("android.view.View", text="", clickable=False,
                         bounds=(0, 0, 1000, 1000))
        button = self._el("android.widget.Button", text="OK", clickable=True,
                          bounds=(100, 100, 200, 200))
        ranked = rank_a11y_elements([plain, button], 1080, 2400, 2, [0.9, 0.1])
        self.assertIs(ranked[0][1], button)

    def test_scores_unrankable_detects_none_and_all_equal(self):
        self.assertTrue(scores_unrankable(None))
        self.assertTrue(scores_unrankable([]))
        self.assertTrue(scores_unrankable([0.5, 0.5, 0.5]))  # all-equal-nonzero
        self.assertTrue(scores_unrankable([0.0, 0.0]))       # all-equal-zero
        self.assertFalse(scores_unrankable([0.1, 0.9]))

    def test_goal_token_overlap_scores(self):
        cands = ["Turn on the light", "nothing here", "light switch"]
        scores = goal_token_overlap_scores("Turn on the light", cands)
        # "turn"/"on"/"the"/"light" all present in cand 0 (3 unique tokens also
        # in cand 2); cand 1 shares none.
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[2], scores[1])
        self.assertEqual(scores[1], 0.0)

    def test_candidate_node_text_mirrors_node_text(self):
        el = {
            "text": "Settings",
            "content_description": "Open settings",
            "hint_text": "",
            "tooltip_text": "",
            "resource_id": "com.example.app:id/settings_btn",
        }
        self.assertEqual(candidate_node_text(el), "Settings | Open settings | settings_btn")

    def test_format_compressed_a11y_emits_refs_and_resource_id_fallback(self):
        icon = {
            "class_name": "android.widget.ImageButton",
            "text": "",
            "clickable": True,
            "bounds": [10, 10, 60, 60],
            "resource_id": "com.example.app:id/back_btn",
        }
        lines = format_compressed_a11y([icon], 1080, 2400, 8, [1.0])
        self.assertIn("[i0]", lines)
        self.assertIn("#back_btn", lines)
        self.assertIn("ImageButton", lines)

    def test_scores_unrankable_rejects_non_finite(self):
        self.assertTrue(scores_unrankable([float("nan"), 1.0]))
        self.assertTrue(scores_unrankable([float("inf"), 0.0]))
        self.assertTrue(scores_unrankable([float("-inf"), 1.0]))
        # Finite spread is still rankable.
        self.assertFalse(scores_unrankable([0.1, 0.9]))

    def test_goal_token_overlap_scores_weighted(self):
        # One matching token -> OVERLAP_SCORE_WEIGHT (3.0), not a raw count of 1.0.
        cands = ["turn on the light", "nothing here"]
        scores = goal_token_overlap_scores("light", cands)
        self.assertEqual(scores[0], OVERLAP_SCORE_WEIGHT)
        self.assertEqual(scores[1], 0.0)

    def test_compressed_line_clamps_at_1000(self):
        corner = self._el("android.widget.Button", text="corner", clickable=True,
                          bounds=(1079, 2399, 1080, 2400))
        lines = format_compressed_a11y([corner], 1080, 2400, 8, [1.0])
        self.assertIn("(1000,1000)", lines)
        self.assertNotIn("(999,999)", lines)

    def test_compressed_coord_note_literal(self):
        self.assertEqual(
            COMPRESSED_COORD_NOTE,
            "UI element coordinates are 0-1000; emit tool outputs in 0-1000.",
        )

    def test_pinned_nodes_force_included_first(self):
        # focused/editable/dialog nodes are pinned ahead of a higher-scored
        # non-pinned node, in original element order.
        high = self._el("android.widget.Button", text="OK", clickable=True,
                        bounds=(100, 100, 200, 200))
        focused = self._el("android.view.View", text="", focused=True,
                           bounds=(0, 0, 50, 50))
        editable = self._el("android.widget.EditText", text="", editable=True,
                            bounds=(0, 0, 50, 50))
        dialog = self._el("android.app.AlertDialog", text="", bounds=(0, 0, 50, 50))
        elements = [high, focused, editable, dialog]
        ranked = rank_a11y_elements(elements, 1080, 2400, 4, [50.0, 0.0, 0.0, 0.0])
        self.assertEqual(len(ranked), 4)
        self.assertIs(ranked[0][1], focused)
        self.assertIs(ranked[1][1], editable)
        self.assertIs(ranked[2][1], dialog)
        self.assertIs(ranked[3][1], high)

    def test_alert_dialog_button_pinned_as_dialog(self):
        # A standard AlertDialog action button (class short-name "Button" whose
        # resource-id tail is button1/button2/button3) is treated as a dialog node
        # and pinned ahead of a higher-scored non-pinned node.
        high = self._el("android.widget.Button", text="OK", clickable=True,
                        bounds=(100, 100, 200, 200))
        btn1 = self._el("android.widget.Button", text="Cancel", clickable=True,
                        bounds=(0, 0, 50, 50), rid="android:id/button1")
        elements = [high, btn1]
        ranked = rank_a11y_elements(elements, 1080, 2400, 2, [50.0, 0.0])
        self.assertEqual(len(ranked), 2)
        self.assertIs(ranked[0][1], btn1)
        self.assertIs(ranked[1][1], high)

    def test_pinned_count_exceeding_top_k_keeps_first_pinned(self):
        pinned = [
            self._el("android.view.View", text=f"p{i}", focused=True,
                     bounds=(0, 0, 50, 50))
            for i in range(5)
        ]
        ranked = rank_a11y_elements(pinned, 1080, 2400, 3)
        self.assertEqual(len(ranked), 3)
        self.assertEqual([el["text"] for _score, el in ranked], ["p0", "p1", "p2"])

    def test_non_focused_editable_dialog_nodes_are_never_pinned(self):
        # None of these are focused/editable/dialog, so ordering stays pure score.
        elements = [
            self._el("android.widget.Button", text=f"b{i}", clickable=True)
            for i in range(3)
        ]
        ranked = rank_a11y_elements(elements, 1080, 2400, 3, [0.0, 1.0, 0.5])
        self.assertEqual([el["text"] for _score, el in ranked], ["b1", "b2", "b0"])


if __name__ == "__main__":
    unittest.main()
