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
    compute_a11y_diff,
    compute_tile_target,
    is_focused_empty_editable,
    map_coordinates,
    parse_mai_ui_output,
    snap_point_to_element,
)
from runtime_logger import ModelRuntimeLogger, TimedScorer


class _StubVlm:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.temperatures = []

    def complete(self, messages, images_b64, max_tokens=384, temperature=0.0, top_p=0.8, top_k=20):
        self.calls.append((messages, images_b64))
        self.temperatures.append(temperature)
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

        # #150 B1 edge case: a literal `}` followed by `//` inside a JSON string must NOT truncate.
        brace_slash = '<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"foo} // bar"}}</tool_call>'
        r4 = parse_mai_ui_output(brace_slash)
        self.assertEqual(r4["action"]["action"], "type")
        self.assertEqual(r4["action"]["text"], "foo} // bar")

        # Same string with a genuine outer trailing `//}` strips only the outer comment.
        both = '<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"foo} // bar"}}//}</tool_call>'
        r5 = parse_mai_ui_output(both)
        self.assertEqual(r5["action"]["action"], "type")
        self.assertEqual(r5["action"]["text"], "foo} // bar")

        # Escaped quote and escaped backslash before `} //` inside string.
        escaped = '<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"foo\\" } // bar"}}</tool_call>'
        r6 = parse_mai_ui_output(escaped)
        self.assertEqual(r6["action"]["text"], 'foo" } // bar')

        escaped_bs = '<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"foo\\\\"}}//}</tool_call>'
        r7 = parse_mai_ui_output(escaped_bs)
        self.assertEqual(r7["action"]["text"], "foo\\")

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
            a11y_diff_text="Screen changes: +['Save']",
            focus_hint="Title is already focused and empty — emit type(...) now.",
            post_type_feedback="Typed into 'Title'; field now reads 'todo'",
            early_loop_warning="",
        )
        joined = "\n".join(m["content"] for m in messages)
        self.assertIn("Previous action failed: already_launched:markor", joined)
        self.assertIn("Already launched: markor", joined)
        self.assertIn("Note: Do not launch the app again", joined)
        self.assertIn("did not change after your last action", joined)
        self.assertIn("Screen changes: +['Save']", messages[-1]["content"])
        self.assertIn("Title is already focused and empty", messages[-1]["content"])
        self.assertIn("Typed into 'Title'; field now reads 'todo'", messages[-1]["content"])
        self.assertNotIn("Screen changes", messages[0]["content"])
        self.assertNotIn("Typed into", messages[0]["content"])

    def test_snap_point_to_element_and_is_focused_empty_editable(self):
        els = [
            {"ref": "bg", "class_name": "android.widget.FrameLayout", "bounds": [0, 0, 1080, 2400], "clickable": True, "visible": True},
            {"ref": "btn", "class_name": "android.widget.Button", "text": "Save", "bounds": [100, 100, 300, 200], "clickable": True, "visible": True},
            {"ref": "seek", "class_name": "android.widget.SeekBar", "description": "Brightness", "bounds": [100, 400, 900, 480], "clickable": False, "visible": True},
            {"ref": "ed_empty", "class_name": "android.widget.EditText", "hint": "Title", "text": "", "bounds": [100, 600, 900, 700], "editable": True, "focused": True, "visible": True},
            {"ref": "ed_filled", "class_name": "android.widget.EditText", "hint": "Body", "text": "Hello", "bounds": [100, 800, 900, 900], "editable": True, "focused": True, "visible": True},
        ]
        # Normal button snaps to center and ignores huge container.
        xy, el, ref, lbl = snap_point_to_element(els, [120, 110])
        self.assertEqual(xy, [200, 150])
        self.assertEqual(ref, "btn")
        self.assertEqual(lbl, "Save")
        self.assertIs(el, els[1])

        # Near-miss within 24px still snaps to button (huge container skipped).
        xy2, _, ref2, lbl2 = snap_point_to_element(els, [315, 150], max_dist_px=24)
        self.assertEqual(xy2, [200, 150])
        self.assertEqual(ref2, "btn")
        self.assertEqual(lbl2, "Save")

        # Far miss outside max_dist_px does not match huge container.
        xy3, el3, ref3, lbl3 = snap_point_to_element(els, [800, 1500], max_dist_px=24)
        self.assertEqual(xy3, [800, 1500])
        self.assertIsNone(el3)
        self.assertIsNone(ref3)
        self.assertEqual(lbl3, "")

        # SeekBar preserves exact [px, py] instead of snapping to center [500, 440].
        s_xy, _, s_ref, s_lbl = snap_point_to_element(els, [240, 435])
        self.assertEqual(s_xy, [240, 435])
        self.assertEqual(s_ref, "seek")
        self.assertEqual(s_lbl, "Brightness")

        # Focused empty editable helper (including text == hint placeholder).
        self.assertTrue(is_focused_empty_editable(els, [200, 650]))
        self.assertFalse(is_focused_empty_editable(els, [200, 850]))
        self.assertFalse(is_focused_empty_editable(els, [200, 150]))
        placeholder_ed = [{"class_name": "android.widget.EditText", "hint": "Title", "text": "Title", "bounds": [0, 0, 500, 100], "editable": True, "focused": True, "visible": True}]
        self.assertTrue(is_focused_empty_editable(placeholder_ed, [250, 50]))

    def test_sync_external_step_and_early_loop_temperature_nudge(self):
        vlm = _StubVlm([
            '<thinking>tap save</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[200,100]}}</tool_call>',
            '<thinking>tap save again</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[200,100]}}</tool_call>',
            '<thinking>tap back</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"system_button","button":"back"}}</tool_call>',
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig(temperature=0.0, loop_repeat_threshold=3))
        els1 = [{"ref": "b1", "class_name": "android.widget.Button", "text": "Save", "bounds": [100, 100, 300, 300], "clickable": True, "visible": True}]
        els2 = [{"ref": "b2", "class_name": "android.widget.Button", "text": "Done", "bounds": [100, 100, 300, 300], "clickable": True, "visible": True}]

        # Step 0 on H1 -> temperature 0.0, no unchanged_screen warning.
        ctrl.decide(
            request_id="r1", goal="Save item", step=0, screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080, screen_height=2400, screen_hash="H1", elements=els1, foreground_pkg="com.a",
        )
        self.assertEqual(vlm.temperatures[0], 0.0)

        # Step 1 repeats H1 -> early loop warning naming action + temperature bumped to 0.2.
        ctrl.decide(
            request_id="r1", goal="Save item", step=1, screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080, screen_height=2400, screen_hash="H1", elements=els1, foreground_pkg="com.a",
        )
        self.assertEqual(vlm.temperatures[1], 0.2)
        user_turn = vlm.calls[1][0][-1]["content"]
        self.assertIn("Your last action (click(200,100) 'Save') left the screen unchanged", user_turn)

        # External mmbert step on H2 syncs hash/elements so returning to H1 does NOT trigger unchanged_screen.
        ctrl.sync_external_step(screen_hash="H2", elements=els2, foreground_pkg="com.b")
        ctrl.decide(
            request_id="r1", goal="Save item", step=2, screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080, screen_height=2400, screen_hash="H1", elements=els1, foreground_pkg="com.a",
        )
        self.assertEqual(vlm.temperatures[2], 0.0)
        user_turn_2 = vlm.calls[2][0][-1]["content"]
        self.assertNotIn("left the screen unchanged", user_turn_2)
        self.assertNotIn("did not change after your last action", user_turn_2)
        self.assertIn("App changed: com.b -> com.a", user_turn_2)

        # reset() clears all tracking state.
        ctrl.reset()
        self.assertIsNone(ctrl._last_screen_hash)
        self.assertIsNone(ctrl._prev_a11y_elements)
        self.assertEqual(ctrl._prev_pkg, "")

    def test_compute_a11y_diff_formats_changes_and_returns_empty_when_unchanged(self):
        self.assertEqual(compute_a11y_diff(None, []), "")
        prev = [
            {"class_name": "android.widget.Button", "text": "New", "bounds": [0, 0, 100, 100], "clickable": True},
            {"class_name": "android.widget.EditText", "hint": "Title", "text": "", "bounds": [0, 200, 500, 300], "editable": True, "focused": False},
        ]
        self.assertEqual(compute_a11y_diff(prev, prev, prev_pkg="com.a", curr_pkg="com.a"), "")
        curr = [
            {"class_name": "android.widget.Button", "text": "Save", "bounds": [0, 0, 100, 100], "clickable": True},
            {"class_name": "android.widget.EditText", "hint": "Title", "text": "Notes", "bounds": [0, 200, 500, 300], "editable": True, "focused": True},
        ]
        diff = compute_a11y_diff(prev, curr, prev_pkg="com.a", curr_pkg="com.b", max_items=6)
        self.assertIn("App changed: com.a -> com.b", diff)
        self.assertIn("Focused field: 'Title' (text: 'Notes')", diff)
        self.assertIn("Screen changes: +['Save', 'Notes'] / -['New', 'Title']", diff)

    def test_parse_status_only_infers_terminate_and_app_skill_and_qa_sort_hint(self):
        # 1. Nested arguments with status only -> terminate
        r1 = parse_mai_ui_output('<tool_call>{"name":"mobile_use","arguments":{"status":"success"}}</tool_call>')
        self.assertEqual(r1["action"], {"action": "terminate", "status": "success"})
        self.assertTrue(r1["repaired"])

        # 2. Flat status object -> terminate
        r2 = parse_mai_ui_output('<tool_call>{"status":"fail"}</tool_call>')
        self.assertEqual(r2["action"], {"action": "terminate", "status": "fail"})
        self.assertTrue(r2["repaired"])

        # 3. Regex fallback with status only -> terminate
        r3 = parse_mai_ui_output('<tool_call>{status="success"}</tool_call>')
        self.assertEqual(r3["action"], {"action": "terminate", "status": "success"})
        self.assertTrue(r3["repaired"])

        # 4. app_skill_text lands in user turn before Clipboard/Prior/Elements, system prompt invariant
        vlm = _StubVlm([
            '<thinking>save</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"wait"}}</tool_call>',
            "Buy milk",
            "Task A",
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig())
        msgs, _ = ctrl.build_messages(
            goal="Create note",
            current_b64="b64",
            app_skill_text="App guide (markor): Tap + then Save.",
            clipboard_text="clip",
            prior_actions_text="1. open_app('Markor')",
            screen_text="[i0] Button: Save",
        )
        user_msg = msgs[-1]["content"]
        self.assertIn("App guide (markor): Tap + then Save.", user_msg)
        self.assertLess(user_msg.index("App guide (markor):"), user_msg.index("Clipboard content:"))
        self.assertNotIn("App guide", msgs[0]["content"])

        ctrl.decide(
            request_id="r1", goal="Create note", step=0, screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080, screen_height=2400, app_skill_text="App guide (markor): Tap + then Save.",
        )
        self.assertIn("App guide (markor): Tap + then Save.", vlm.calls[0][0][-1]["content"])

        # 5. answer_query appends Sort/Filter QA warning when sheet is open and supports qa_extra_hint
        ans_sort = ctrl.answer_query(
            "r1",
            "List high priority tasks",
            b"\x89PNG\r\n\x1a\n",
            qa_screen_text="[i0] TextView: Sort by\n[i1] TextView: By priority",
            qa_extra_hint="Extra QA hint",
        )
        self.assertEqual(ans_sort, "Buy milk")
        qa_user_sort = vlm.calls[1][0][-1]["content"]
        self.assertIn("Do not answer with a Sort/Filter menu label", qa_user_sort)
        self.assertIn("Extra QA hint", qa_user_sort)

        # Normal screen without Sort/Filter does not get the Sort/Filter warning
        ans_norm = ctrl.answer_query(
            "r1",
            "List tasks",
            b"\x89PNG\r\n\x1a\n",
            qa_screen_text="[i0] TextView: Task A",
        )
        self.assertEqual(ans_norm, "Task A")
        self.assertNotIn("Sort/Filter", vlm.calls[2][0][-1]["content"])

    def test_trajectory_oscillation_warning(self):
        from mai_ui_fallback import _detect_trajectory_oscillation, _TrajectoryItem

        # Fewer than 4 actions -> no oscillation
        self.assertIsNone(_detect_trajectory_oscillation([
            _TrajectoryItem(0, "", {"action": "click", "coordinate": [890, 513]}),
            _TrajectoryItem(1, "", {"action": "click", "coordinate": [773, 759]}),
            _TrajectoryItem(2, "", {"action": "click", "coordinate": [890, 513]}),
        ]))
        # Jittered A -> B -> A -> B clicks (including across grid boundaries: 890 vs 856) trigger warning
        pair = _detect_trajectory_oscillation([
            _TrajectoryItem(0, "", {"action": "click", "coordinate": [890, 513]}),
            _TrajectoryItem(1, "", {"action": "click", "coordinate": [773, 759]}),
            _TrajectoryItem(2, "", {"action": "click", "coordinate": [856, 515]}),
            _TrajectoryItem(3, "", {"action": "click", "coordinate": [770, 755]}),
        ])
        self.assertIsNotNone(pair)
        # Non-alternating A -> B -> C -> D -> no oscillation
        self.assertIsNone(_detect_trajectory_oscillation([
            _TrajectoryItem(0, "", {"action": "click", "coordinate": [100, 100]}),
            _TrajectoryItem(1, "", {"action": "click", "coordinate": [200, 200]}),
            _TrajectoryItem(2, "", {"action": "click", "coordinate": [300, 300]}),
            _TrajectoryItem(3, "", {"action": "click", "coordinate": [400, 400]}),
        ]))
        # Controller injects Loop detected warning when trajectory oscillates
        vlm = _StubVlm([
            '<thinking>ok</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,500]}}</tool_call>'
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig(temperature=0.0))
        ctrl.trajectory = [
            _TrajectoryItem(0, "", {"action": "click", "coordinate": [890, 513]}),
            _TrajectoryItem(1, "", {"action": "click", "coordinate": [773, 759]}),
            _TrajectoryItem(2, "", {"action": "click", "coordinate": [890, 513]}),
            _TrajectoryItem(3, "", {"action": "click", "coordinate": [773, 759]}),
        ]
        ctrl.decide(
            request_id="r_osc",
            goal="Save event",
            step=4,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            screen_width=1080,
            screen_height=2400,
            screen_hash="H_DIFF",
        )
        prompt = vlm.calls[-1][0][-1]["content"]
        self.assertIn("Loop detected: you have alternated", prompt)

    def test_repeated_swipes_and_coarse_swipe_loop_detection(self):
        from mai_ui_fallback import _TrajectoryItem, _detect_repeated_swipes, _swipe_direction
        self.assertEqual(_swipe_direction({"start_coordinate": [500, 800], "end_coordinate": [500, 300]}), "up")
        self.assertEqual(_swipe_direction({"start_coordinate": [499, 750], "end_coordinate": [499, 250]}), "up")
        self.assertEqual(_swipe_direction({"start_coordinate": [500, 200], "end_coordinate": [500, 800]}), "down")
        traj = [
            _TrajectoryItem(0, "", {"action": "swipe", "start_coordinate": [500, 700], "end_coordinate": [500, 300]}),
            _TrajectoryItem(1, "", {"action": "swipe", "start_coordinate": [499, 750], "end_coordinate": [499, 250]}),
            _TrajectoryItem(2, "", {"action": "swipe", "start_coordinate": [498, 800], "end_coordinate": [498, 200]}),
            _TrajectoryItem(3, "", {"action": "swipe", "start_coordinate": [500, 850], "end_coordinate": [500, 200]}),
        ]
        self.assertEqual(_detect_repeated_swipes(traj), ("up", 4))
        # Jittered swipes on the same unchanged screen trigger vlm_loop_detected via coarse swipe key.
        vlm = _StubVlm([
            '<thinking>s1</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"swipe","start_coordinate":[500,700],"end_coordinate":[500,300]}}</tool_call>',
            '<thinking>s2</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"swipe","start_coordinate":[499,760],"end_coordinate":[499,260]}}</tool_call>',
            '<thinking>s3</thinking><tool_call>{"name":"mobile_use","arguments":{"action":"swipe","start_coordinate":[498,820],"end_coordinate":[498,210]}}</tool_call>',
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig(temperature=0.0, loop_repeat_threshold=3))
        r1 = ctrl.decide(request_id="sw", goal="Find item", step=0, screenshot_bytes=b"\x89PNG\r\n\x1a\n", screen_width=1080, screen_height=2400, screen_hash="SAME")
        self.assertFalse(r1["stop"])
        r2 = ctrl.decide(request_id="sw", goal="Find item", step=1, screenshot_bytes=b"\x89PNG\r\n\x1a\n", screen_width=1080, screen_height=2400, screen_hash="SAME")
        self.assertFalse(r2["stop"])
        # Scroll-edge warning injected on the 2nd call when the 1st swipe left the screen unchanged.
        self.assertIn("Scroll edge reached", vlm.calls[1][0][-1]["content"])
        r3 = ctrl.decide(request_id="sw", goal="Find item", step=2, screenshot_bytes=b"\x89PNG\r\n\x1a\n", screen_width=1080, screen_height=2400, screen_hash="SAME")
        self.assertTrue(r3["stop"])
        self.assertEqual(r3["reason"], "vlm_loop_detected")


if __name__ == "__main__":
    unittest.main()
