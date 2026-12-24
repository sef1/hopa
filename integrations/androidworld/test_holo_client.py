"""Offline unit tests for the Holo3.1-4B OpenAI-compatible client (holo_client).

No network, no external deps: `urllib.request.urlopen` is stubbed with
`unittest.mock`, following the same pattern as `test_parity_vlm.py`.
"""
from __future__ import annotations

import io
import json
import os
import sys
import unittest
from urllib.error import HTTPError, URLError
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from holo_client import HoloConfig, HoloOpenAiClient
from holo_fallback import HOLO_TOOLS, build_holo_messages


class _FakeResp:
    def __init__(self, payload: dict):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self._payload).encode("utf-8")


def _patch_urlopen(captured: dict, payload: dict):
    def _fake_urlopen(req, timeout=600.0):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        return _FakeResp(payload)

    return mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen)


class HoloOpenAiClientTests(unittest.TestCase):
    def test_complete_builds_request_and_expands_media(self):
        captured = {}
        payload = {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "timings": {"prompt_ms": 100.0, "predicted_ms": 50.0, "predicted_per_second": 40.0},
        }
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1", model_name="Holo3.1-4B")
        with _patch_urlopen(captured, payload):
            res = client.complete(
                messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Open Settings\n\n<__media__>\n\nVisible UI elements:\n[i0] Wi-Fi"},
                ],
                images_b64=["iVBORw0KGgoAAAANSUhEUg=="],
                max_tokens=512,
                temperature=0.7,
                top_p=0.9,
                top_k=40,
            )

        self.assertEqual(res.text, "ok")
        self.assertEqual(res.prompt_tokens, 10)
        self.assertEqual(res.generated_tokens, 2)
        self.assertEqual(res.prefill_ms, 100.0)
        self.assertEqual(res.decode_ms, 50.0)
        self.assertEqual(res.tokens_per_sec, 40.0)

        body = captured["payload"]
        self.assertEqual(captured["url"], "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(body["model"], "Holo3.1-4B")
        self.assertEqual(body["max_tokens"], 512)
        self.assertEqual(body["temperature"], 0.7)
        self.assertEqual(body["top_p"], 0.9)
        self.assertEqual(body["top_k"], 40)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

        user_content = body["messages"][1]["content"]
        self.assertEqual(len(user_content), 3)
        self.assertEqual(user_content[0], {"type": "text", "text": "Open Settings"})
        self.assertEqual(user_content[1]["type"], "image_url")
        self.assertTrue(user_content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(user_content[2], {"type": "text", "text": "Visible UI elements:\n[i0] Wi-Fi"})

    def test_complete_text_only_sends_messages_unchanged(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "hi"}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Plain text, no media"},
        ]
        with _patch_urlopen(captured, payload):
            res = client.complete(messages, images_b64=[])

        self.assertEqual(res.text, "hi")
        self.assertEqual(captured["payload"]["messages"], messages)
        self.assertEqual(captured["payload"]["chat_template_kwargs"], {"enable_thinking": False})

    def test_complete_tools_request_includes_tools_and_thinking(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "done", "tool_calls": []}}]}
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "mobile_use",
                    "description": "Perform a mobile action",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            client.complete_tools(
                messages=[{"role": "user", "content": "Do it"}],
                images_b64=[],
                tools=tools,
                tool_choice="required",
                max_tokens=256,
                temperature=0.6,
            )

        body = captured["payload"]
        self.assertEqual(body["tools"], tools)
        self.assertEqual(body["tool_choice"], "required")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(body["model"], "Holo3.1-4B")
        self.assertEqual(body["max_tokens"], 256)
        self.assertEqual(body["temperature"], 0.6)

    def test_complete_tools_includes_top_p_top_k_when_passed(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "", "tool_calls": []}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            client.complete_tools(
                messages=[{"role": "user", "content": "Do it"}],
                images_b64=[],
                tools=[{"type": "function", "function": {"name": "mobile_use", "parameters": {}}}],
                top_p=0.9,
                top_k=40,
            )

        body = captured["payload"]
        self.assertEqual(body["top_p"], 0.9)
        self.assertEqual(body["top_k"], 40)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})

    def test_complete_tools_omits_top_p_top_k_when_none(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "", "tool_calls": []}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            client.complete_tools(
                messages=[{"role": "user", "content": "Do it"}],
                images_b64=[],
                tools=[{"type": "function", "function": {"name": "mobile_use", "parameters": {}}}],
                top_p=None,
                top_k=None,
            )

        body = captured["payload"]
        self.assertNotIn("top_p", body)
        self.assertNotIn("top_k", body)

    def test_complete_tools_parses_tool_calls_and_reasoning(self):
        captured = {}
        args = '{"action": "click", "coordinate": [100, 200]}'
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "Let me click the button",
                        "reasoning": "I should tap the save button",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "mobile_use", "arguments": args},
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 8},
            "timings": {"prompt_ms": 250.0, "predicted_ms": 120.0, "predicted_per_second": 66.7},
        }
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            res = client.complete_tools(
                messages=[{"role": "user", "content": "Click save"}],
                images_b64=[],
                tools=[{"type": "function", "function": {"name": "mobile_use", "parameters": {}}}],
            )

        self.assertEqual(res.text, "Let me click the button")
        self.assertEqual(res.reasoning, "I should tap the save button")
        self.assertEqual(len(res.tool_calls), 1)
        self.assertEqual(res.tool_calls[0]["name"], "mobile_use")
        self.assertEqual(res.tool_calls[0]["arguments"], args)
        self.assertIsInstance(res.tool_calls[0]["arguments"], str)
        self.assertEqual(res.prompt_tokens, 30)
        self.assertEqual(res.generated_tokens, 8)
        self.assertEqual(res.prefill_ms, 250.0)
        self.assertEqual(res.decode_ms, 120.0)
        self.assertEqual(res.tokens_per_sec, 66.7)

    def test_both_methods_embed_images_as_image_url_parts(self):
        tools = [{"type": "function", "function": {"name": "mobile_use", "parameters": {}}}]
        payload = {"choices": [{"message": {"content": "ok", "tool_calls": []}}]}

        captured_complete = {}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured_complete, payload):
            client.complete(
                messages=[{"role": "user", "content": "Look: <__media__>"}],
                images_b64=["iVBORw0KGgoAAAANSUhEUg=="],
            )
        c_content = captured_complete["payload"]["messages"][0]["content"]
        self.assertEqual(len(c_content), 2)
        self.assertEqual(c_content[0], {"type": "text", "text": "Look: "})
        self.assertEqual(c_content[1]["type"], "image_url")
        self.assertTrue(c_content[1]["image_url"]["url"].startswith("data:image/png;base64,"))

        captured_tools = {}
        with _patch_urlopen(captured_tools, payload):
            client.complete_tools(
                messages=[{"role": "user", "content": "Look: <__media__>"}],
                images_b64=["iVBORw0KGgoAAAANSUhEUg=="],
                tools=tools,
            )
        t_content = captured_tools["payload"]["messages"][0]["content"]
        self.assertEqual(len(t_content), 2)
        self.assertEqual(t_content[0], {"type": "text", "text": "Look: "})
        self.assertEqual(t_content[1]["type"], "image_url")
        self.assertTrue(t_content[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_http_error_raises_runtime_error_with_body_snippet(self):
        body = b'{"error": {"message": "model not found"}}'
        fp = io.BytesIO(body)

        def _raise_urlopen(req, timeout=600.0):
            raise HTTPError(req.full_url, 500, "Internal Server Error", {}, fp)

        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with mock.patch("urllib.request.urlopen", side_effect=_raise_urlopen):
            with self.assertRaises(RuntimeError) as cm:
                client.complete(messages=[{"role": "user", "content": "Hi"}], images_b64=[])

        self.assertIn("500", str(cm.exception))
        self.assertIn("model not found", str(cm.exception))

    def test_multiple_media_placeholders_multiple_images_in_order(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "ok"}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            client.complete(
                messages=[
                    {"role": "user", "content": "First\n<__media__>\nSecond\n<__media__>\nThird"},
                    {"role": "user", "content": "Second<__media__>"},
                ],
                images_b64=["iVBORw0KGgoAAAANSUhEUg==", "/9j/4AAQSkZJRg==", "AAAA"],
            )

        body = captured["payload"]
        first = body["messages"][0]["content"]
        self.assertEqual(len(first), 5)
        self.assertEqual(first[0], {"type": "text", "text": "First"})
        self.assertEqual(first[1]["type"], "image_url")
        self.assertEqual(
            first[1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==",
        )
        self.assertEqual(first[2], {"type": "text", "text": "Second"})
        self.assertEqual(first[3]["type"], "image_url")
        self.assertEqual(
            first[3]["image_url"]["url"],
            "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
        )
        self.assertEqual(first[4], {"type": "text", "text": "Third"})

        second = body["messages"][1]["content"]
        self.assertEqual(len(second), 2)
        self.assertEqual(second[0], {"type": "text", "text": "Second"})
        self.assertEqual(second[1]["type"], "image_url")
        self.assertEqual(
            second[1]["image_url"]["url"],
            "data:image/png;base64,AAAA",
        )

    def test_placeholder_with_exhausted_images_leaves_literal_unexpanded(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "ok"}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        messages = [
            {"role": "user", "content": "Visual:\n<__media__>\nDone"},
            {"role": "user", "content": "No image budget: <__media__>"},
        ]
        with _patch_urlopen(captured, payload):
            client.complete(
                messages=messages,
                images_b64=["iVBORw0KGgoAAAANSUhEUg=="],
            )

        body = captured["payload"]
        first = body["messages"][0]["content"]
        self.assertEqual([p["type"] for p in first], ["text", "image_url", "text"])
        self.assertEqual(first[0], {"type": "text", "text": "Visual:"})
        self.assertEqual(
            first[1]["image_url"]["url"],
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==",
        )
        self.assertEqual(first[2], {"type": "text", "text": "Done"})

        second = body["messages"][1]["content"]
        self.assertIsInstance(second, str)
        self.assertEqual(second, "No image budget: <__media__>")
        self.assertIn("<__media__>", second)

        captured_empty = {}
        client_empty = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured_empty, payload):
            client_empty.complete(
                messages=[{"role": "user", "content": "Keep <__media__> literal"}],
                images_b64=[],
            )
        self.assertEqual(
            captured_empty["payload"]["messages"][0]["content"],
            "Keep <__media__> literal",
        )

    def test_empty_choices_array_returns_empty_completion(self):
        captured = {}
        payload = {
            "choices": [],
            "usage": {"prompt_tokens": 5},
            "timings": {"prompt_ms": 1.0},
        }
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            res = client.complete(messages=[{"role": "user", "content": "Hi"}], images_b64=[])

        self.assertEqual(res.text, "")
        self.assertIsNone(res.reasoning)
        self.assertEqual(res.tool_calls, [])
        self.assertEqual(res.prompt_tokens, 5)
        self.assertIsNone(res.generated_tokens)
        self.assertEqual(res.prefill_ms, 1.0)
        self.assertIsNone(res.decode_ms)
        self.assertIsNone(res.tokens_per_sec)

        captured_tools = {}
        with _patch_urlopen(captured_tools, payload):
            res_tools = client.complete_tools(
                messages=[{"role": "user", "content": "Hi"}],
                images_b64=[],
                tools=[],
            )
        self.assertEqual(res_tools.text, "")
        self.assertIsNone(res_tools.reasoning)
        self.assertEqual(res_tools.tool_calls, [])

    def test_completion_text_is_stripped_of_leading_and_trailing_whitespace(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "  \n  ok  \n"}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            res = client.complete(messages=[{"role": "user", "content": "Hi"}], images_b64=[])

        self.assertEqual(res.text, "ok")

    def test_missing_usage_and_timings_yield_none_metrics(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "plain"}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            res = client.complete(messages=[{"role": "user", "content": "Hi"}], images_b64=[])

        self.assertEqual(res.text, "plain")
        self.assertIsNone(res.prompt_tokens)
        self.assertIsNone(res.generated_tokens)
        self.assertIsNone(res.prefill_ms)
        self.assertIsNone(res.decode_ms)
        self.assertIsNone(res.tokens_per_sec)

        captured_usage = {}
        with _patch_urlopen(
            captured_usage,
            {"choices": [{"message": {"content": "u"}}], "usage": {"prompt_tokens": 7}},
        ):
            res_usage = client.complete(
                messages=[{"role": "user", "content": "Hi"}], images_b64=[]
            )
        self.assertEqual(res_usage.prompt_tokens, 7)
        self.assertIsNone(res_usage.generated_tokens)
        self.assertIsNone(res_usage.prefill_ms)
        self.assertIsNone(res_usage.decode_ms)
        self.assertIsNone(res_usage.tokens_per_sec)

        captured_timings = {}
        with _patch_urlopen(
            captured_timings,
            {
                "choices": [{"message": {"content": "t"}}],
                "timings": {"predicted_per_second": 12.5},
            },
        ):
            res_timings = client.complete(
                messages=[{"role": "user", "content": "Hi"}], images_b64=[]
            )
        self.assertIsNone(res_timings.prompt_tokens)
        self.assertIsNone(res_timings.generated_tokens)
        self.assertEqual(res_timings.tokens_per_sec, 12.5)
        self.assertIsNone(res_timings.prefill_ms)
        self.assertIsNone(res_timings.decode_ms)

        captured_null = {}
        with _patch_urlopen(
            captured_null,
            {"choices": [{"message": {"content": "n"}}], "usage": None, "timings": None},
        ):
            res_null = client.complete(
                messages=[{"role": "user", "content": "Hi"}], images_b64=[]
            )
        self.assertEqual(res_null.text, "n")
        self.assertIsNone(res_null.prompt_tokens)
        self.assertIsNone(res_null.prefill_ms)

    def test_tool_call_with_dict_typed_arguments_is_serialized_to_json_string(self):
        captured = {}
        payload = {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_dict",
                                "type": "function",
                                "function": {
                                    "name": "mobile_use",
                                    "arguments": {
                                        "action": "click",
                                        "coordinate": [100, 200],
                                        "note": "café",
                                    },
                                },
                            },
                            {"name": "top_level", "arguments": {"a": 1}},
                        ],
                    }
                }
            ]
        }
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with _patch_urlopen(captured, payload):
            res = client.complete_tools(
                messages=[{"role": "user", "content": "Click"}],
                images_b64=[],
                tools=[{"type": "function", "function": {"name": "mobile_use", "parameters": {}}}],
            )

        self.assertEqual(len(res.tool_calls), 2)
        self.assertEqual(res.tool_calls[0]["name"], "mobile_use")
        self.assertIsInstance(res.tool_calls[0]["arguments"], str)
        self.assertEqual(
            res.tool_calls[0]["arguments"],
            '{"action": "click", "coordinate": [100, 200], "note": "café"}',
        )
        self.assertEqual(
            json.loads(res.tool_calls[0]["arguments"]),
            {"action": "click", "coordinate": [100, 200], "note": "café"},
        )
        self.assertEqual(res.tool_calls[1]["name"], "top_level")
        self.assertEqual(res.tool_calls[1]["arguments"], '{"a": 1}')

    def test_connection_refused_urlerror_raises_runtime_error(self):
        def _raise_urlopen(req, timeout=600.0):
            raise URLError(ConnectionRefusedError(10061, "Connection refused"))

        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with mock.patch("urllib.request.urlopen", side_effect=_raise_urlopen):
            with self.assertRaises(RuntimeError) as cm:
                client.complete(messages=[{"role": "user", "content": "Hi"}], images_b64=[])
        msg = str(cm.exception)
        self.assertIn("HoloOpenAiClient connection error:", msg)
        self.assertIn("Connection refused", msg)

        with mock.patch("urllib.request.urlopen", side_effect=_raise_urlopen):
            with self.assertRaises(RuntimeError) as cm_tools:
                client.complete_tools(
                    messages=[{"role": "user", "content": "Hi"}],
                    images_b64=[],
                    tools=[],
                )
        self.assertIn("HoloOpenAiClient connection error:", str(cm_tools.exception))

    def test_read_timeout_raises_runtime_error(self):
        class _TimeoutResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                raise TimeoutError("timed out")

        def _fake_urlopen(req, timeout=600.0):
            return _TimeoutResp()

        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            with self.assertRaises(RuntimeError) as cm:
                client.complete(messages=[{"role": "user", "content": "Hi"}], images_b64=[])
        self.assertIn("read error", str(cm.exception))

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            with self.assertRaises(RuntimeError) as cm_tools:
                client.complete_tools(
                    messages=[{"role": "user", "content": "Hi"}],
                    images_b64=[],
                    tools=[],
                )
        self.assertIn("read error", str(cm_tools.exception))

    def test_invalid_json_response_raises_runtime_error(self):
        class _BadJsonResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"choices": [{"message": {"content": "'

        def _fake_urlopen(req, timeout=600.0):
            return _BadJsonResp()

        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            with self.assertRaises(RuntimeError) as cm:
                client.complete(messages=[{"role": "user", "content": "Hi"}], images_b64=[])
        self.assertIn("invalid JSON response", str(cm.exception))

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            with self.assertRaises(RuntimeError) as cm_tools:
                client.complete_tools(
                    messages=[{"role": "user", "content": "Hi"}],
                    images_b64=[],
                    tools=[],
                )
        self.assertIn("invalid JSON response", str(cm_tools.exception))

    def test_jpeg_prefix_detected_as_image_jpeg_mime(self):
        captured = {}
        payload = {"choices": [{"message": {"content": "ok"}}]}
        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        jpeg_b64 = "/9j/4AAQSkZJRgABAQAAAQABAAD"
        png_b64 = "iVBORw0KGgoAAAANSUhEUg=="
        with _patch_urlopen(captured, payload):
            client.complete(
                messages=[{"role": "user", "content": "J:<__media__>\nP:<__media__>"}],
                images_b64=[jpeg_b64, png_b64],
            )

        parts = captured["payload"]["messages"][0]["content"]
        self.assertEqual(len(parts), 4)
        self.assertEqual(
            parts[1]["image_url"]["url"],
            f"data:image/jpeg;base64,{jpeg_b64}",
        )
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(
            parts[3]["image_url"]["url"],
            f"data:image/png;base64,{png_b64}",
        )


class HoloReplayRoundTripTests(unittest.TestCase):
    """Round-trip: build_holo_messages -> _expand_media_messages survives replay.

    Guards the two defects where replayed assistant turns carried ``None`` content
    (crashing media expansion) and normalized ``open``/``swipe`` argument names
    disagreed with the Holo tool schemas.
    """

    def _build(self):
        trajectory = [
            ("h_open", {"action": "open", "text": "Settings"}),
            ("h_swipe", {
                "action": "swipe",
                "start_coordinate": [100, 200],
                "end_coordinate": [300, 500],
                "direction": "down",
            }),
        ]
        return build_holo_messages(
            goal="Open Settings", step=3, screen_width=1080, screen_height=2400,
            trajectory=trajectory,
        )

    def test_replay_messages_round_trip_through_media_expansion(self):
        messages = self._build()

        # Standalone shape: replayed assistant turns carry "" content, never None.
        assistant_src = [m for m in messages if m["role"] == "assistant"]
        self.assertEqual(len(assistant_src), 2)
        for m in assistant_src:
            self.assertIsNotNone(m["content"])
            self.assertEqual(m["content"], "")
            self.assertIn("tool_calls", m)

        client = HoloOpenAiClient("http://127.0.0.1:8080/v1")
        expanded = client._expand_media_messages(messages, ["<fake-b64>"])

        # (a) no message content is None.
        for m in expanded:
            self.assertIsNotNone(m.get("content"), f"None content: {m}")

        # (b) assistant tool_calls survive verbatim.
        assistant = [m for m in expanded if m["role"] == "assistant"]
        self.assertEqual(len(assistant), 2)
        for m in assistant:
            self.assertIn("tool_calls", m)
            self.assertEqual(m["content"], "")

        # (b2) tool-result messages survive verbatim with tool_call_id intact.
        tool_msgs = [m for m in expanded if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertEqual(
            [m["tool_call_id"] for m in tool_msgs],
            ["call_0", "call_1"],
        )
        for m in tool_msgs:
            self.assertEqual(m["content"], "ok")
            self.assertNotIn("<__media__>", m["content"])

        # (c) every replayed arguments key exists in the matching schema properties.
        schema_props = {
            t["function"]["name"]: t["function"]["parameters"]["properties"]
            for t in HOLO_TOOLS
        }
        for m in assistant:
            fn = m["tool_calls"][0]["function"]
            name = fn["name"]
            args = json.loads(fn["arguments"])
            for k in args:
                self.assertIn(k, schema_props[name], f"{name!r} arg {k!r} not in schema")

        # open -> app present (and no `text` leak).
        open_args = json.loads(assistant[0]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(assistant[0]["tool_calls"][0]["function"]["name"], "open")
        self.assertEqual(open_args, {"app": "Settings"})
        self.assertNotIn("text", open_args)

        # swipe -> no direction key.
        swipe_args = json.loads(assistant[1]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(assistant[1]["tool_calls"][0]["function"]["name"], "swipe")
        self.assertNotIn("direction", swipe_args)
        self.assertIn("start_coordinate", swipe_args)
        self.assertIn("end_coordinate", swipe_args)


class HoloConfigTests(unittest.TestCase):
    def test_defaults_and_env_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = HoloConfig.from_env()
        self.assertEqual(cfg.openai_base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(cfg.model_name, "Holo3.1-4B")
        self.assertEqual(cfg.temperature, 0.8)
        self.assertEqual(cfg.max_tokens, 1024)
        self.assertEqual(cfg.context_size, 8192)
        self.assertEqual(cfg.timeout_s, 600.0)
        self.assertEqual(cfg.quantization, "Q4_K_M")

        with mock.patch.dict(
            os.environ,
            {
                "HOPA_HOLO_OPENAI_URL": "http://localhost:9999/v1",
                "HOPA_HOLO_MODEL_NAME": "Holo-custom",
                "HOPA_HOLO_TEMPERATURE": "0.3",
                "HOPA_HOLO_MAX_TOKENS": "512",
                "HOPA_HOLO_CTX": "4096",
                "HOPA_HOLO_TIMEOUT_S": "120",
            },
            clear=True,
        ):
            ov = HoloConfig.from_env()
        self.assertEqual(ov.openai_base_url, "http://localhost:9999/v1")
        self.assertEqual(ov.model_name, "Holo-custom")
        self.assertEqual(ov.temperature, 0.3)
        self.assertEqual(ov.max_tokens, 512)
        self.assertEqual(ov.context_size, 4096)
        self.assertEqual(ov.timeout_s, 120.0)
        self.assertEqual(ov.quantization, "Q4_K_M")


if __name__ == "__main__":
    unittest.main()
