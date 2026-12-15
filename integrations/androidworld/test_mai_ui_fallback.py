"""Unit tests for MAI-UI-2B fallback, parsing, coordinate mapping, and runtime telemetry."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mai_ui_client import MaiUiCompletion, validate_mmproj_path
from mai_ui_fallback import (
    MaiUiConfig,
    MaiUiFallbackController,
    compute_tile_target,
    map_coordinates,
    parse_mai_ui_output,
)
from runtime_logger import ModelRuntimeLogger, TimedScorer


class _StubVlm:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=384, temperature=0.0, top_p=0.8, top_k=20):
        self.calls.append((messages, images_b64))
        text = self.responses.pop(0)
        return MaiUiCompletion(
            text=text,
            prefill_ms=145.2,
            decode_ms=260.4,
            prompt_tokens=480,
            generated_tokens=22,
            tokens_per_sec=84.48,
        )


class MaiUiFallbackTests(unittest.TestCase):
    def test_rejects_4bit_mmproj(self):
        with self.assertRaises(ValueError):
            validate_mmproj_path("/models/MAI-UI-2B.mmproj-Q4_K_M.gguf")
        validate_mmproj_path("/models/MAI-UI-2B.mmproj-Q8_0.gguf")
        validate_mmproj_path("/models/MAI-UI-2B.mmproj-f16.gguf")

    def test_parse_all_actions_and_malformed_4bit_drift(self):
        good = '<thinking>Click Wi-Fi</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[250,500]}}</tool_call>'
        r = parse_mai_ui_output(good)
        self.assertEqual(r["action"]["action"], "click")
        self.assertEqual(r["action"]["coordinate"], [250, 500])
        self.assertFalse(r["repaired"])

        drift = "Tap search</think><tool_call>{'name':'mobile_use','arguments':{'action':'click','coordinate':[100,200,300,400],}"
        r2 = parse_mai_ui_output(drift)
        self.assertTrue(r2["repaired"])
        self.assertEqual(r2["action"]["coordinate"], [200, 300])

        regex_drift = '<thinking>Type</thinking><tool_call>{action="type", "text":"hello"}'
        r3 = parse_mai_ui_output(regex_drift)
        self.assertTrue(r3["repaired"])
        self.assertEqual(r3["action"]["action"], "type")
        self.assertEqual(r3["action"]["text"], "hello")

    def test_parse_q8_0_stray_arguments_quote_and_trailing_slash(self):
        # Q8_0 stray quote+space before the "arguments" key.
        stray = '<tool_call>{"name":"mobile_use", " "arguments":{"action":"click","coordinate":[250,500]}}</tool_call>'
        r = parse_mai_ui_output(stray)
        self.assertEqual(r["action"]["action"], "click")
        self.assertEqual(r["action"]["coordinate"], [250, 500])

        # Q8_0 trailing `//}` after the closing braces.
        slash = '<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"hello"}}//}</tool_call>'
        r2 = parse_mai_ui_output(slash)
        self.assertEqual(r2["action"]["action"], "type")
        self.assertEqual(r2["action"]["text"], "hello")

        # A URL containing // inside a JSON string must survive the trailing-// cleanup.
        url = '<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"https://example.com/a"}}</tool_call>'
        r3 = parse_mai_ui_output(url)
        self.assertEqual(r3["action"]["action"], "type")
        self.assertEqual(r3["action"]["text"], "https://example.com/a")

    def test_parse_smart_quotes_and_infer_swipe_direction(self):
        # Curly/smart quotes + direction-less swipe with a coordinate pair.
        curly = ('<thinking>open quick settings</thinking>'
                 '<tool_call>{"name":"mobile_use","arguments":{"action":"swipe",'
                 '"coordinate":[706,28],\u201cend_coordinate":[721,328]}}</tool_call>')
        r = parse_mai_ui_output(curly)
        self.assertEqual(r["action"]["action"], "swipe")
        self.assertEqual(r["action"]["coordinate"], [706, 28])
        self.assertEqual(r["action"]["end_coordinate"], [721, 328])
        self.assertEqual(r["action"]["direction"], "down")  # dy=300 dominates dx=15
        self.assertTrue(r["repaired"])

        # A valid direction is left untouched.
        valid = '<tool_call>{"action":"swipe","direction":"down","coordinate":[500,10]}</tool_call>'
        r2 = parse_mai_ui_output(valid)
        self.assertEqual(r2["action"]["direction"], "down")

        # Horizontal swipe is inferred from the coordinate pair.
        horiz = '<tool_call>{"action":"swipe","coordinate":[100,100],"end_coordinate":[500,110]}</tool_call>'
        r3 = parse_mai_ui_output(horiz)
        self.assertEqual(r3["action"]["direction"], "right")

        # Duplicate `coordinate` key (swipe expressed as two coordinate keys),
        # possibly with a missing closing brace.
        dup = '<tool_call>{"name":"mobile_use","arguments":{"action":"swipe","coordinate":[508,70],"coordinate":[86,899]}</tool_call>'
        r4 = parse_mai_ui_output(dup)
        self.assertEqual(r4["action"]["action"], "swipe")
        self.assertEqual(r4["action"]["coordinate"], [508, 70])
        self.assertEqual(r4["action"]["end_coordinate"], [86, 899])
        self.assertEqual(r4["action"]["direction"], "down")  # dy=829 dominates dx=-422

        # Single-quoted duplicate coordinate key (4-bit drift) is also renamed.
        dup_single = "<tool_call>{'action':'swipe','coordinate':[508,70],'coordinate':[86,899]}</tool_call>"
        r5 = parse_mai_ui_output(dup_single)
        self.assertEqual(r5["action"]["coordinate"], [508, 70])
        self.assertEqual(r5["action"]["end_coordinate"], [86, 899])
        self.assertEqual(r5["action"]["direction"], "down")

    def test_coordinate_mapping_resolution_orientation_insets(self):
        self.assertEqual(map_coordinates(0, 0, 1080, 2400), (0, 0))
        self.assertEqual(map_coordinates(999, 999, 1080, 2400), (1079, 2399))
        self.assertEqual(map_coordinates(999, 999, 1080, 2400, rotation_degrees=90), (2399, 1079))
        self.assertEqual(
            map_coordinates(0, 0, 1080, 2400, insets=(0, 100, 0, 120), map_within_insets=True),
            (0, 100),
        )
        self.assertEqual(
            map_coordinates(999, 999, 1080, 2400, insets=(0, 100, 0, 120), map_within_insets=True),
            (1079, 2279),
        )

    def test_tile_target_aligned(self):
        w, h = compute_tile_target(1440, 3120)
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)
        self.assertLessEqual(w * h, 768 * 32 * 32)

    def test_routing_sliding_window_safety_and_telemetry_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "telemetry.jsonl")
            logger = ModelRuntimeLogger(log_path=log_path, redact_sensitive=True, redact_typed_payloads=True)
            vlm = _StubVlm([
                '<thinking>Step 0</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[100,200]}}</tool_call>',
                '<thinking>Step 1</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[200,300]}}</tool_call>',
                '<thinking>Step 2</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"secret-token-123456"}}</tool_call>',
                '<thinking>Ask</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"ask_user","text":"Confirm?"}}</tool_call>',
            ])
            cfg = MaiUiConfig(max_history_images=2, confidence_threshold=0.35, min_margin=0.10, redact_logs=True)
            ctrl = MaiUiFallbackController(vlm, config=cfg, telemetry=logger)

            # Primary hit vs fallback triggers
            self.assertIsNone(ctrl.should_fallback_from_scores([5.0, 0.0, 0.0], step=1))
            self.assertEqual(ctrl.should_fallback_from_scores([0.1, 0.05, 0.0, 0.0], step=1), "low_confidence")
            self.assertEqual(ctrl.should_fallback_from_scores([1.0, 0.99, -5.0], step=1), "low_margin")
            self.assertEqual(ctrl.should_fallback_from_scores([5.0, 0.0], step=1, previous_execution_failed=True), "primary_execution_failed")

            # Scorer logged cleanly
            class _FakeScorer:
                last = {"prefix_tokens": 110}
                def score(self, g, h, s, c):
                    return [0.2, 0.1]

            ts = TimedScorer(_FakeScorer(), logger)
            ts.set_context("req-py-1", 0)
            ts.score("task: search", " | prior_actions: ", " | screen: Home", ["cand1", "cand2"])

            # 3 VLM steps check sliding window keeps at most 2 images
            for step_idx in range(3):
                ctrl.decide(
                    request_id="req-py-1",
                    goal="Search flight",
                    step=step_idx,
                    screenshot_bytes=b"\x89PNG\r\n\x1a\n",
                    screen_width=1080,
                    screen_height=2400,
                    screen_hash=f"h{step_idx}",
                    fallback_reason="low_confidence",
                )
            self.assertEqual(len(vlm.calls[2][1]), 2)  # sliding window capped at 2 images

            # ask_user intercepted
            ask_res = ctrl.decide(
                request_id="req-py-1",
                goal="Search flight",
                step=3,
                screenshot_bytes=b"\x89PNG\r\n\x1a\n",
                screen_width=1080,
                screen_height=2400,
                screen_hash="h3",
            )
            self.assertTrue(ask_res["confirmation_required"])
            self.assertEqual(ask_res["reason"], "ask_user")

            with open(log_path, "r", encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual(len(rows), 5)
            required = {
                "timestamp", "request_id", "step_index", "model_name", "model_role",
                "quantization", "total_runtime_ms", "image_preprocess_ms", "prefill_ms",
                "decode_ms", "prompt_tokens", "generated_tokens", "tokens_per_sec",
                "fallback_triggered", "fallback_reason", "model_response",
            }
            for row in rows:
                self.assertTrue(required.issubset(row.keys()))
            self.assertEqual(rows[0]["model_role"], "primary_scorer")
            self.assertEqual(rows[1]["model_role"], "fallback_vlm")
            self.assertNotIn("secret-token-123456", rows[3]["model_response"])
            self.assertIn("[redacted]", rows[3]["model_response"])

    def test_scorer_confidence_parity_vectors(self):
        ctrl = MaiUiFallbackController(
            vlm_client=_StubVlm([]),
            config=MaiUiConfig(confidence_threshold=0.30, min_margin=0.10),
        )
        self.assertIsNone(ctrl.should_fallback_from_scores([5.0, 0.0, 0.0], step=0))
        self.assertEqual(ctrl.should_fallback_from_scores([1.0, 0.99, -5.0], step=0), "low_margin")
        self.assertEqual(
            ctrl.should_fallback_from_scores([-1e30, float("nan"), float("inf")], step=0),
            "unresolved_action",
        )
        self.assertIsNone(ctrl.should_fallback_from_scores([2.0, -1e30], step=0))
        ctrl_strict = MaiUiFallbackController(
            vlm_client=_StubVlm([]),
            config=MaiUiConfig(confidence_threshold=0.35, min_margin=0.10),
        )
        self.assertEqual(ctrl_strict.should_fallback_from_scores([0.1, 0.05, 0.0, 0.0], step=0), "low_confidence")

    def test_build_messages_includes_failure_note_and_unchanged_context(self):
        ctrl = MaiUiFallbackController(vlm_client=_StubVlm([]), config=MaiUiConfig())
        messages, _ = ctrl.build_messages(
            goal="Create a note",
            current_b64="b64-current",
            previous_failure_reason="already_launched:markor",
            launched_apps=["markor"],
            note="Do not launch the app again; read the screen.",
            unchanged_screen=True,
            fallback_reason="unresolved_action",
        )
        joined = "\n".join(m["content"] for m in messages)
        self.assertIn("Previous action failed: already_launched:markor", joined)
        self.assertIn("Already launched: markor", joined)
        self.assertIn("Note: Do not launch the app again", joined)
        self.assertIn("did not change after your last action", joined)


if __name__ == "__main__":
    unittest.main()
