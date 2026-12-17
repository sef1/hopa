"""Offline unit tests for the Holo3.1-4B fallback prompt builder, tool schemas, and reply parser.

No network, no external deps: stdlib ``unittest`` only. Completions are built with
``HoloCompletion`` from ``holo_client`` (task 1.1) so the parser is exercised against
the exact object shape it will see in production.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from holo_client import HoloCompletion
from holo_fallback import (
    HOLO_ACTION_NAMES,
    HOLO_TOOLS,
    build_holo_messages,
    build_holo_system_prompt,
    parse_holo_reply,
)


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


if __name__ == "__main__":
    unittest.main()
