"""Unit tests for generic generative parameter-extractor + COMMIT/form_guard wiring."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import aw_policy_p3 as p3
import form_guard
import goal_rules
from mai_ui_client import MaiUiCompletion
from param_extractor import (
    ParamExtractor,
    is_value_used,
    match_label_to_slots,
    parse_json_object,
)
from runtime_logger import ModelRuntimeLogger


class _E:
    def __init__(self, text=None, desc=None, hint=None, rid=None, editable=False):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.resource_id = rid
        self.is_editable = editable


class _FakeLlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=128, temperature=0.0):
        self.calls.append(dict(messages=messages, images_b64=list(images_b64), max_tokens=max_tokens, temperature=temperature))
        txt = self.replies.pop(0) if self.replies else "{}"
        return MaiUiCompletion(
            text=txt,
            prefill_ms=12.0,
            decode_ms=18.0,
            prompt_tokens=64,
            generated_tokens=20,
            tokens_per_sec=1111.0,
        )


class ParamExtractorTests(unittest.TestCase):
    def test_parse_json_object_repairs_thinking_fences_quotes_and_commas(self):
        raw = (
            "<thinking>Extracting note fields.</thinking>\n"
            "```json\n"
            "{'filename': '2023_01_26_wise_yacht.md', 'body': 'Ignorance is bliss.', 'empty': None,}\n"
            "```"
        )
        out = parse_json_object(raw)
        self.assertEqual(
            out,
            {"filename": "2023_01_26_wise_yacht.md", "body": "Ignorance is bliss."},
        )

    def test_parse_json_object_salvages_truncated_output(self):
        truncated = '{\n  "title": "Team Sync",\n  "description": "Quarterly review",\n  "folder": "",\n  "start_time'
        out = parse_json_object(truncated)
        self.assertEqual(out, {"title": "Team Sync", "description": "Quarterly review"})

    def test_parse_json_object_repairs_unquoted_time_values(self):
        raw = (
            '{\n'
            '  "playlist_title": "Reggae Rhythms 51",\n'
            '  "duration": 45,\n'
            '  "songs": [{"title": "One Love", "duration": 3:30}]\n'
            '}'
        )
        out = parse_json_object(raw)
        self.assertEqual(out, {"playlist_title": "Reggae Rhythms 51", "duration": "45"})

    def test_filters_hallucinated_values_and_caches_per_goal(self):
        llm = _FakeLlm([
            '{"filename": "2023_01_26_wise_yacht.md", "body": "Ignorance is bliss.", "fake": "not in goal"}'
        ])
        logger = ModelRuntimeLogger()
        ex = ParamExtractor(llm, telemetry_logger=logger)
        goal = "Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: Ignorance is bliss."

        slots1 = ex.ensure_goal_values(goal, request_id="r1", step_index=2)
        slots2 = ex.ensure_goal_values(goal, request_id="r1", step_index=3)

        self.assertEqual(slots1, {"filename": "2023_01_26_wise_yacht.md", "body": "Ignorance is bliss."})
        self.assertEqual(slots1, slots2)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0]["images_b64"], [])
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(logger.records[0]["model_role"], "param_extractor")
        self.assertIsNone(logger.records[0]["image_preprocess_ms"])

        ex.reset()
        ex.ensure_goal_values(goal, request_id="r2", step_index=0)
        self.assertEqual(len(llm.calls), 2)

    def test_markor_dialog_and_editor_end_to_end_rules(self):
        goal = "Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: Ignorance is bliss."
        # Regex misses the body ("Ignorance is bliss.") completely.
        used_regex = {"2023_01_26_wise_yacht.md"}
        self.assertIsNone(goal_rules.value_for_field(goal, "highlighting_editor", used_regex))

        llm = _FakeLlm(['{"filename": "2023_01_26_wise_yacht.md", "body": "Ignorance is bliss."}'])
        ex = ParamExtractor(llm)
        slots = ex.ensure_goal_values(goal)

        # Dialog 1: Name EditText -> filename
        name_box = _E(hint="Name", rid="net.gsantner.markor:id/new_file_dialog__name", editable=True)
        self.assertEqual(
            goal_rules.value_for_field(goal, form_guard._field_label(name_box), set(), extra_slots=slots, n_editable=1),
            "2023_01_26_wise_yacht.md",
        )

        # After tapping OK on dialog 1, body is still pending -> COMMIT suppressed.
        used = {"2023_01_26_wise_yacht.md"}
        pending = ex.pending_values(goal, used)
        self.assertEqual(pending, ["Ignorance is bliss."])

        st = p3.PolicyState()
        st.typed_any = True
        st.last_action_kind = "tap"
        st.last_tap_label = "OK"
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish"}]
        nodes = {"i0": {"node_text": "editor", "scrollable": False, "tap_ok": True}}
        ranker = lambda cs: {"node": [-1.0], "fixed": [p3.NEG] * 7}

        scores_blocked = p3.rank_scores(
            {"candidates": cands, "step": 4},
            st,
            nodes,
            ranker,
            max_steps=15,
            app_goal="markor",
            allow_commit=False,
        )
        self.assertEqual(scores_blocked[1], p3.NEG)  # finish NOT forced on OK

        # Editor 2: form_guard sees extra_slots and promotes the editor EditText with body text.
        editor = _E(rid="net.gsantner.markor:id/document__fragment__edit__content_editor__highlighting_editor", editable=True)
        fg = form_guard.decide(goal, cands, {"i0": editor}, [editor], used, scores=scores_blocked, extra_slots=slots)
        self.assertEqual(fg["promote"], {0: "Ignorance is bliss."})

        # Once body is also typed, pending_values is empty -> COMMIT allowed.
        self.assertEqual(ex.pending_values(goal, used | {"Ignorance is bliss."}), [])

    def test_markor_my_note_matches_filename_not_message(self):
        slots = {"filename": "2023_01_26_wise_yacht.md", "message": "Ignorance is bliss."}
        # The real Markor "new file" dialog field: text "my_note", rid "...new_file_dialog__name".
        name_box = _E(text="my_note", rid="net.gsantner.markor:id/new_file_dialog__name", editable=True)
        label = form_guard._field_label(name_box)
        # With nothing typed, the field's name/file tokens bind it to `filename`.
        self.assertEqual(
            match_label_to_slots(label, slots, set(), n_editable=1),
            "2023_01_26_wise_yacht.md",
        )
        # After the filename is typed, the pending body must NOT be handed to the
        # filename field (it belongs to the editor on a later screen).
        self.assertIsNone(match_label_to_slots(label, slots, {"2023_01_26_wise_yacht.md"}, n_editable=1))

    def test_map_fields_skips_semantically_labelled_fields(self):
        goal = "Create a new note in Markor named 2023_01_26_wise_yacht.md with the following text: Ignorance is bliss."
        llm = _FakeLlm(['{"filename": "2023_01_26_wise_yacht.md", "message": "Ignorance is bliss."}'])
        ex = ParamExtractor(llm)
        # A semantically-labelled filename field must NOT trigger a second field-mapping
        # LLM call (its name/file tokens already bind it; the body belongs elsewhere).
        merged = ex.map_fields(goal, ["my_note net.gsantner.markor:id/new_file_dialog__name"], {"2023_01_26_wise_yacht.md"})
        self.assertEqual(len(llm.calls), 1)  # only the goal extraction, no mapping call
        self.assertEqual(merged, {"filename": "2023_01_26_wise_yacht.md", "message": "Ignorance is bliss."})

    def test_incidental_to_does_not_block_fallback(self):
        # "to" is in the phone/recipient synonym group, but a hint like "Tap to type"
        # is not an already-satisfied field: with no used slot matching it, the single
        # pending value must still be assigned.
        slots = {"message": "Ignorance is bliss."}
        self.assertEqual(
            match_label_to_slots("Tap to type", slots, set(), n_editable=1),
            "Ignorance is bliss.",
        )
        # But once that value is used, a field that matches the used slot is skipped.
        self.assertIsNone(match_label_to_slots("Tap to type", slots, {"Ignorance is bliss."}, n_editable=1))

    def test_used_phone_does_not_match_to_in_hint(self):
        # "to" is no longer a phone synonym, so a hint like "Tap to enter note" must
        # not be treated as the already-satisfied phone field.
        slots = {"phone": "+16597910719", "message": "Ignorance is bliss."}
        used = {"+16597910719"}
        self.assertEqual(
            match_label_to_slots("Tap to enter note", slots, used, n_editable=1),
            "Ignorance is bliss.",
        )

    def test_contacts_surname_and_sms_disambiguation(self):
        # Contacts with "Surname" label and accented/hyphenated name (misses regex _NAME).
        slots_c = {"first_name": "José", "last_name": "Jean-Pierre", "phone": "+15550102"}
        self.assertEqual(match_label_to_slots("Surname", slots_c, set(), n_editable=3), "Jean-Pierre")
        self.assertEqual(match_label_to_slots("First name", slots_c, set(), n_editable=3), "José")
        self.assertIsNone(match_label_to_slots("First name", {"last_name": "Jean-Pierre"}, {"José"}, n_editable=3))

        # Word-level coverage check for split/combined name tokens.
        self.assertTrue(is_value_used("Hugo Pereira", {"Hugo", "Pereira"}))
        self.assertFalse(is_value_used("Ignorance is bliss.", {"2023_01_26_wise_yacht.md"}))

        # Ambiguous SMS labels resolved via map_fields.
        goal_s = "Send an SMS to +16597910719 saying Running late"
        llm = _FakeLlm([
            '{"recipient": "+16597910719", "message": "Running late"}',
            '{"edit_box_1": "+16597910719", "edit_box_2": "Running late"}',
        ])
        ex = ParamExtractor(llm)
        merged = ex.map_fields(goal_s, ["edit_box_1", "edit_box_2"], set())
        self.assertEqual(match_label_to_slots("edit_box_1", merged, set(), n_editable=2), "+16597910719")
        self.assertEqual(match_label_to_slots("edit_box_2", merged, {"+16597910719"}, n_editable=2), "Running late")

    def test_parse_json_object_preserves_lists_and_tracks_multi_items(self):
        raw = '{"name": ["Coffee", "Lunch", "Flight"], "amount_dollars": ["67.41", "10.14", "118.93"], "ingredients": ["200g flour", "2 eggs"]}'
        parsed = parse_json_object(raw)
        self.assertEqual(parsed["name"], "Coffee, Lunch, Flight")
        self.assertEqual(parsed["amount_dollars"], "67.41, 10.14, 118.93")
        self.assertEqual(parsed["ingredients"], "200g flour, 2 eggs")

        goal = "Add expenses: Coffee $67.41, Lunch $10.14, Flight $118.93."
        llm = _FakeLlm(['{"name": ["Coffee", "Lunch", "Flight"], "amount_dollars": ["67.41", "10.14", "118.93"]}'])
        ex = ParamExtractor(llm)
        slots = ex.ensure_goal_values(goal)
        self.assertEqual(slots["name"], "Coffee")
        self.assertEqual(slots["amount_dollars"], "67.41")
        self.assertEqual(ex._multi_item_count, 3)
        self.assertTrue(ex.has_unfilled_multi_items(goal, {"Coffee", "67.41"}))
        self.assertEqual(ex.pending_multi_count(goal, {"Coffee", "67.41"}), 2)
        self.assertFalse(ex.has_unfilled_multi_items(goal, {"Coffee", "67.41", "Lunch", "10.14", "Flight", "118.93"}))

        # Single-field comma-joined list (e.g. Recipe ingredients) is satisfied once typed as a whole.
        goal_r = "Create recipe Pasta with 200g flour and 2 eggs."
        ex_r = ParamExtractor(_FakeLlm(['{"title": "Pasta", "ingredients": ["200g flour", "2 eggs"]}']))
        slots_r = ex_r.ensure_goal_values(goal_r)
        self.assertEqual(slots_r["ingredients"], "200g flour, 2 eggs")
        self.assertFalse(ex_r.has_unfilled_multi_items(goal_r, {"200g flour, 2 eggs"}))

    def test_expense_add_multiple_stores_first_item_and_counts_remaining_accurately(self):
        goal = (
            "Add the following expenses: "
            "1) Housing $67.41 note Monthly recurring; "
            "2) Food $10.14 note Monthly recurring; "
            "3) Entertainment $118.93 note Remember to transfer funds."
        )
        llm = _FakeLlm([
            '{"category": ["Housing", "Food", "Entertainment"], '
            '"amount_dollars": ["67.41", "10.14", "118.93"], '
            '"note": ["Monthly recurring", "Monthly recurring", "Remember to transfer funds"]}'
        ])
        ex = ParamExtractor(llm)
        slots = ex.ensure_goal_values(goal)
        # Multi-item submission keys NOT in _LIST_JOIN_KEYS store item #1, never comma-joined.
        self.assertEqual(slots["category"], "Housing")
        self.assertEqual(slots["amount_dollars"], "67.41")
        self.assertEqual(slots["note"], "Monthly recurring")
        self.assertEqual(ex._multi_item_count, 3)
        self.assertEqual(ex.pending_multi_count(goal, set()), 3)

        # After Expense #1 is filled, slots["amount_dollars"] ("67.41") is in `used`,
        # yet pending_multi_count MUST NOT skip the multi-slot via is_value_used(slots[k], used).
        used_1 = {"Housing", "67.41", "Monthly recurring"}
        self.assertEqual(ex.pending_multi_count(goal, used_1), 2)
        self.assertTrue(ex.has_unfilled_multi_items(goal, used_1))
        self.assertEqual(
            ex.next_multi_slot_values(used_1),
            {
                "category": "Food",
                "amount_dollars": "10.14",
                "note": "Remember to transfer funds",
            },
        )

        # After Expense #2 is filled, 1 item remains.
        used_2 = used_1 | {"Food", "10.14"}
        self.assertEqual(ex.pending_multi_count(goal, used_2), 1)
        self.assertEqual(
            ex.next_multi_slot_values(used_2),
            {
                "category": "Entertainment",
                "amount_dollars": "118.93",
                "note": "Remember to transfer funds",
            },
        )

        # After Expense #3 is filled, 0 items remain.
        used_3 = used_2 | {"Entertainment", "118.93", "Remember to transfer funds"}
        self.assertEqual(ex.pending_multi_count(goal, used_3), 0)
        self.assertFalse(ex.has_unfilled_multi_items(goal, used_3))
        self.assertEqual(ex.next_multi_slot_values(used_3), {})

    def test_list_join_keys_remain_comma_joined_in_slots_and_excluded_from_next_multi(self):
        goal = "Create recipe Soup with directions: Boil water, Add salt; tags: quick, easy."
        llm = _FakeLlm([
            '{"title": "Soup", "directions": ["Boil water", "Add salt"], "tags": ["quick", "easy"]}'
        ])
        ex = ParamExtractor(llm)
        slots = ex.ensure_goal_values(goal)
        self.assertEqual(slots["directions"], "Boil water, Add salt")
        self.assertEqual(slots["tags"], "quick, easy")
        self.assertEqual(ex.next_multi_slot_values(set()), {})
        self.assertFalse(ex.has_unfilled_multi_items(goal, {"Boil water, Add salt", "quick, easy"}))

    def test_map_fields_cache_does_not_bust_when_edit_text_changes(self):
        goal = "Add expense Coffee $10.14, Lunch $20.00"
        llm = _FakeLlm([
            '{"name": "Coffee", "amount": "10.14"}',
            '{"edit_box_1 com.arduia.expense:id/box_1": "Coffee", "edit_box_2 com.arduia.expense:id/box_2": "10.14"}',
            '{"com.arduia.expense:id/edt_extra": "20.00"}',
        ])
        ex = ParamExtractor(llm)
        # Step 1: ambiguous labels trigger 1 ensure_goal_values + 1 map_fields = 2 LLM calls.
        ex.map_fields(goal, ["edit_box_1 com.arduia.expense:id/box_1", "edit_box_2 com.arduia.expense:id/box_2"], set(), step_index=1)
        self.assertEqual(len(llm.calls), 2)

        # Step 2: typed "Coffee" into box_1 (label text mutated); no new LLM call!
        ex.map_fields(goal, ["Coffee com.arduia.expense:id/box_1", "edit_box_2 com.arduia.expense:id/box_2"], {"Coffee"}, step_index=2)
        self.assertEqual(len(llm.calls), 2)

        # Step 3: placeholder text mutated differently on same rids; still no new LLM call!
        ex.map_fields(goal, ["TypedSomethingElse com.arduia.expense:id/box_1", "edit_box_2 com.arduia.expense:id/box_2"], {"Coffee"}, step_index=3)
        self.assertEqual(len(llm.calls), 2)

        # Step 4: genuinely new unmatched ambiguous fields appear -> triggers mapping call.
        ex.map_fields(goal, ["Extra com.arduia.expense:id/edt_extra", "Other com.arduia.expense:id/edt_other"], {"Coffee"}, step_index=4)
        self.assertEqual(len(llm.calls), 3)

    def test_placeholder_values_rejected_and_clipboard_filename_not_retyped_in_editor(self):
        raw = '{"filename": "2023_09_08_active_umbrella.txt", "body": "<content_to_paste>", "tags": ["<tag>", "work"]}'
        self.assertEqual(
            parse_json_object(raw),
            {"filename": "2023_09_08_active_umbrella.txt", "tags": "work"},
        )
        goal = (
            "Create a note in Markor named 2023_09_08_active_umbrella.txt. "
            "Perform a paste operation in the note and save the note."
        )
        # Standalone regex keeps the .txt extension intact.
        self.assertEqual(goal_rules.texts_for_goal(goal), ["2023_09_08_active_umbrella.txt"])
        # Once filename is typed, editor must NOT get the filename or its stem re-typed.
        editor_label = "net.gsantner.markor:id/document__fragment__edit__content_editor__highlighting_editor"
        self.assertIsNone(
            goal_rules.value_for_field(
                goal,
                editor_label,
                {"2023_09_08_active_umbrella.txt"},
                extra_slots={"filename": "2023_09_08_active_umbrella.txt"},
            )
        )
        # Also blocks a legacy stem even if extra_slots holds the full filename.
        self.assertIsNone(
            goal_rules.value_for_field(
                "Create a note in Markor named 2023_09_08_active_umbrella.txt and paste.",
                editor_label,
                {"2023_09_08_active_umbrella.txt"},
                extra_slots={"filename": "2023_09_08_active_umbrella.txt"},
            )
        )
        # Also blocks re-typing a filename stem when ParamExtractor returned the full filename.
        self.assertIsNone(
            goal_rules.value_for_field(
                "Create a note in Markor named 2023_09_08_active_umbrella and paste.",
                editor_label,
                {"2023_09_08_active_umbrella.txt"},
                extra_slots={"filename": "2023_09_08_active_umbrella.txt"},
            )
        )

    def test_goal_cache_survives_alternating_context_hints(self):
        goal = "Create a calendar event tomorrow at 20h titled 'Sync'"
        llm = _FakeLlm([
            '{"title": "Sync", "start_time": "20:00", "date": "2023-10-16"}',
            '{"title": "Sync", "start_time": "20:00"}',
        ])
        ex = ParamExtractor(llm)
        hints = {"current_date": "2023-10-15", "current_weekday": "Sunday"}
        s1 = ex.ensure_goal_values(goal, context_hints=hints)
        s2 = ex.ensure_goal_values(goal, context_hints=None)
        s3 = ex.ensure_goal_values(goal, context_hints=hints)
        s4 = ex.ensure_goal_values(goal, context_hints=None)
        self.assertEqual(s1, s3)
        self.assertEqual(s2, s4)
        # Only 2 total calls (one per unique hints_key), never re-extracting on alternation.
        self.assertEqual(len(llm.calls), 2)

    def test_app_for_goal_ignores_app_words_inside_filenames(self):
        # Filename "holiday_photos.jpg" must not trigger Google Photos; "filesystem" maps to Files.
        self.assertEqual(
            goal_rules.app_for_goal(
                "Move the file holiday_photos.jpg from Podcasts within the sdk_gphone_x86_64 storage area to DCIM in the Android filesystem."
            ),
            "files",
        )
        self.assertEqual(
            goal_rules.app_for_goal("Create a note in Markor named my_camera_clock.txt"),
            "markor",
        )
        self.assertIsNone(
            goal_rules.app_for_goal("Copy the following text to the clipboard: Tracking #: 5K672F4C")
        )

    def test_relative_date_deterministic_backfill(self):
        import datetime as _dt
        from param_extractor import resolve_relative_date_iso

        ref = _dt.date(2023, 10, 15)  # Sunday
        self.assertEqual(resolve_relative_date_iso("event tomorrow at 20h", ref), "2023-10-16")
        self.assertEqual(resolve_relative_date_iso("event for this Thursday at 5h", ref), "2023-10-19")
        self.assertEqual(resolve_relative_date_iso("event in two weeks from today", ref), "2023-10-29")
        self.assertEqual(resolve_relative_date_iso("event next Thursday", ref), "2023-10-26")
        self.assertEqual(resolve_relative_date_iso("event in 3 days", ref), "2023-10-18")
        self.assertIsNone(resolve_relative_date_iso("event on 2023-10-29", ref))

        llm = _FakeLlm(['{"title": "Standup", "start_time": "05:00", "duration": 60}'])
        ex = ParamExtractor(llm)
        slots = ex.ensure_goal_values(
            "Create an event for this Thursday at 5h titled 'Standup' lasting 60 mins.",
            context_hints={"current_date": "2023-10-15", "current_weekday": "Sunday"},
        )
        self.assertEqual(slots.get("date"), "2023-10-19")
        self.assertEqual(slots.get("start_time"), "05:00")


if __name__ == "__main__":
    unittest.main(verbosity=1)
