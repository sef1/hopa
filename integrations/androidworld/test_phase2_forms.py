"""Offline unit tests for Phase 2 form extraction, grounding, goal rules, and form guard."""
import inspect
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import aw_policy_p3 as p3
from aw_policy_p3 import NEG
import form_guard
import goal_rules
from mai_ui_client import MaiUiCompletion
from param_extractor import ParamExtractor, match_label_to_slots, parse_json_object
import run_batch


class _Elem:
    def __init__(
        self,
        text=None,
        desc=None,
        hint=None,
        rid=None,
        editable=False,
        visible=True,
        enabled=True,
    ):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.resource_id = rid
        self.is_editable = editable
        self.is_visible = visible
        self.is_enabled = enabled


class _FakeLlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=128, temperature=0.0):
        self.calls.append(
            dict(
                messages=messages,
                images_b64=list(images_b64),
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )
        txt = self.replies.pop(0) if self.replies else "{}"
        return MaiUiCompletion(
            text=txt,
            prefill_ms=5.0,
            decode_ms=10.0,
            prompt_tokens=40,
            generated_tokens=16,
            tokens_per_sec=1000.0,
        )


class Phase2SynonymMatchingTests(unittest.TestCase):
    def test_expanded_recipe_calendar_expense_and_browser_slots(self):
        recipe_slots = {
            "title": "Tomato Pasta",
            "description": "Quick weekday dinner",
            "category": "Dinner",
            "servings": "4",
            "prep_time": "15 mins",
            "ingredients": "Pasta, tomatoes",
            "directions": "Boil pasta and mix",
            "source": "Grandma",
            "notes": "Add basil",
        }
        self.assertEqual(match_label_to_slots("Categories", recipe_slots, set(), n_editable=9), "Dinner")
        self.assertEqual(match_label_to_slots("Portions", recipe_slots, set(), n_editable=9), "4")
        self.assertEqual(match_label_to_slots("Preparation time", recipe_slots, set(), n_editable=9), "15 mins")
        self.assertEqual(match_label_to_slots("Ingredients", recipe_slots, set(), n_editable=9), "Pasta, tomatoes")
        self.assertEqual(match_label_to_slots("Instructions", recipe_slots, set(), n_editable=9), "Boil pasta and mix")
        self.assertEqual(match_label_to_slots("Origin", recipe_slots, set(), n_editable=9), "Grandma")
        self.assertEqual(match_label_to_slots("Notes", recipe_slots, set(), n_editable=9), "Add basil")
        # Consumed `title` must not fall back or leak into `Notes` or `Description`.
        self.assertIsNone(match_label_to_slots("Title", recipe_slots, {"Tomato Pasta"}, n_editable=9))

        expense_slots = {
            "title": "Train ticket",
            "amount": "45.50",
            "currency": "USD",
            "category": "Travel",
            "date": "2023-10-15",
            "url": "https://example.com/receipt",
        }
        self.assertEqual(match_label_to_slots("Price", expense_slots, set(), n_editable=6), "45.50")
        self.assertEqual(match_label_to_slots("Currency", expense_slots, set(), n_editable=6), "USD")
        self.assertEqual(match_label_to_slots("Website link", expense_slots, set(), n_editable=6), "https://example.com/receipt")

    def test_start_vs_end_date_vs_time_and_label_vs_phone_disambiguation(self):
        cal_slots = {
            "date": "2023-10-15",
            "start_time": "13:00",
            "end_time": "15:00",
            "duration": "120",
            "repeat": "Weekly",
        }
        self.assertEqual(match_label_to_slots("Start time", cal_slots, set(), n_editable=5), "13:00")
        self.assertEqual(match_label_to_slots("End time", cal_slots, {"13:00"}, n_editable=5), "15:00")
        # Once start_time is used, Start time must NOT receive end_time ("15:00").
        self.assertIsNone(match_label_to_slots("Start time", cal_slots, {"13:00"}, n_editable=5))
        # Start date must NOT match start_time/end_time when date is already used.
        self.assertIsNone(match_label_to_slots("Start date", cal_slots, {"2023-10-15"}, n_editable=5))
        self.assertEqual(match_label_to_slots("Length (minutes)", cal_slots, set(), n_editable=5), "120")
        self.assertEqual(match_label_to_slots("Recurrence", cal_slots, set(), n_editable=5), "Weekly")

        contact_slots = {"phone": "+15550102", "phone_label": "Work"}
        self.assertEqual(match_label_to_slots("Phone type", contact_slots, set(), n_editable=2), "Work")
        # Once Phone label is filled, Phone type must NOT receive the phone number!
        self.assertIsNone(match_label_to_slots("Phone type", contact_slots, {"Work"}, n_editable=2))
        self.assertEqual(match_label_to_slots("Phone", contact_slots, {"Work"}, n_editable=2), "+15550102")


class Phase2DerivedGroundingAndContextHintsTests(unittest.TestCase):
    def test_derived_dates_times_durations_labels_currencies_and_booleans_accepted(self):
        goal = (
            "In Simple Calendar Pro, create an all-day repeating event on 2023-10-9 "
            "at 13h lasting 2 hours every week with office number and $45 budget."
        )
        llm = _FakeLlm([
            '{"date": "2023-10-09", "start_time": "13:00", "end_time": "15:00", '
            '"duration": "120", "repeat": "Weekly", "phone_label": "Work", '
            '"amount": "45.00", "currency": "USD", "all_day": true}'
        ])
        ex = ParamExtractor(llm)
        slots = ex.extract(goal)
        self.assertEqual(
            slots,
            {
                "date": "2023-10-09",
                "start_time": "13:00",
                "end_time": "15:00",
                "duration": "120",
                "repeat": "Weekly",
                "phone_label": "Work",
                "amount": "45.00",
                "currency": "USD",
                "all_day": "true",
            },
        )

    def test_derived_month_name_and_relative_dates_grounded_and_hallucinations_rejected(self):
        # Month-name date normalization + relative date with reference date + hallucinations rejected.
        goal_month = "Create event on October 29, 2023 at 2:30 PM"
        llm1 = _FakeLlm([
            '{"date": "2023-10-29", "bad_date": "2024-01-01", "start_time": "14:30", '
            '"bad_time": "22:00", "bad_label": "Work", "bad_bool": true}'
        ])
        slots1 = ParamExtractor(llm1).ensure_goal_values(goal_month)
        self.assertEqual(slots1, {"date": "2023-10-29", "start_time": "14:30"})

        goal_rel = "Create a calendar event for tomorrow at 9h for 30 mins"
        llm2 = _FakeLlm([
            '{"date": "2023-10-16", "wrong_rel": "2023-11-30", "start_time": "09:00", '
            '"end_time": "09:30", "duration": "30", "fake_currency": "EUR"}'
        ])
        slots2 = ParamExtractor(llm2).ensure_goal_values(
            goal_rel, context_hints={"current_date": "2023-10-15"}
        )
        self.assertEqual(
            slots2,
            {"date": "2023-10-16", "start_time": "09:00", "end_time": "09:30", "duration": "30"},
        )

        # Without any date/time/currency/number/boolean cues, all derived hallucinations fail.
        goal_plain = "Create a new note in Markor named shopping.md"
        llm3 = _FakeLlm([
            '{"filename": "shopping.md", "date": "2023-10-15", "time": "13:00", '
            '"duration": "30", "label": "Work", "currency": "USD", "all_day": true, "repeat": false}'
        ])
        slots3 = ParamExtractor(llm3).ensure_goal_values(goal_plain)
        self.assertEqual(slots3, {"filename": "shopping.md"})

    def test_boolean_negation_and_timer_hours_minutes(self):
        goal = "Create a timer with 16 hours, 35 minutes. Do not start the timer."
        llm = _FakeLlm(['{"duration": "16:35", "start": false, "fake_flag": false}'])
        slots = ParamExtractor(llm).ensure_goal_values(goal)
        self.assertEqual(slots, {"duration": "16:35", "start": "false"})

    def test_parse_json_object_handles_booleans_and_preserves_none_filtering(self):
        parsed = parse_json_object('{"all_day": true, "repeat": false, "empty": null}')
        self.assertEqual(parsed, {"all_day": "true", "repeat": "false"})

    def test_context_hints_clipboard_grounding_and_cache_invalidation(self):
        goal = "Create a note in Markor named clip.md. Perform a paste operation in the note."
        llm = _FakeLlm([
            '{"filename": "clip.md"}',
            '{"filename": "clip.md", "body": "Buy milk and eggs", "hallucinated": "xyz"}',
            '{"edit_box_1": "Buy milk and eggs"}',
        ])
        ex = ParamExtractor(llm)

        # First call without context_hints.
        s1 = ex.ensure_goal_values(goal)
        self.assertEqual(s1, {"filename": "clip.md"})

        # Second call WITH clipboard context_hints must invalidate cache and include clipboard in prompt.
        hints = {"clipboard": "Buy milk and eggs"}
        s2 = ex.extract(goal, context_hints=hints)
        self.assertEqual(s2, {"filename": "clip.md", "body": "Buy milk and eggs"})
        self.assertIn("clipboard: Buy milk and eggs", llm.calls[1]["messages"][1]["content"])

        pending = ex.pending_values(goal, {"clip.md"}, context_hints=hints)
        self.assertEqual(pending, ["Buy milk and eggs"])

        goal_clip_multi = "Send an SMS using clipboard content."
        llm_multi = _FakeLlm([
            '{"message": "Buy milk and eggs"}',
            '{"edit_box_1": "Buy milk and eggs"}',
        ])
        ex_multi = ParamExtractor(llm_multi)
        mapped = ex_multi.map_fields(goal_clip_multi, ["edit_box_1", "edit_box_2"], set(), context_hints=hints)
        self.assertEqual(mapped.get("edit_box_1"), "Buy milk and eggs")
        self.assertEqual(len(llm_multi.calls), 2)
        self.assertIn("context_hints", llm_multi.calls[1]["messages"][1]["content"])


class Phase2GoalRulesAndFormGuardTests(unittest.TestCase):
    def test_goal_rules_surname_family_name_and_accented_hyphenated_names(self):
        goal = "Create a new contact for José Jean-Pierre. Their number is +15550102."
        self.assertEqual(goal_rules.value_for_field(goal, "First name", set()), "José")
        self.assertEqual(goal_rules.value_for_field(goal, "Last name", set()), "Jean-Pierre")
        self.assertEqual(goal_rules.value_for_field(goal, "Surname", set()), "Jean-Pierre")
        self.assertEqual(goal_rules.value_for_field(goal, "Family name", set()), "Jean-Pierre")
        self.assertEqual(goal_rules.value_for_field(goal, "com.contacts:id/familyName", set()), "Jean-Pierre")
        self.assertEqual(goal_rules.value_for_field(goal, "Phone", set()), "+15550102")

        goal_uni = "Create a contact for Élodie O'Connor and Łukasz Kowalski."
        # First match in goal is Élodie O'Connor.
        self.assertEqual(goal_rules.value_for_field(goal_uni, "Given name", set()), "Élodie")
        self.assertEqual(goal_rules.value_for_field(goal_uni, "Surname", set()), "O'Connor")

        goal_lukasz = "Create a new contact for Łukasz Kowalski. Their number is +15550199."
        self.assertEqual(goal_rules.value_for_field(goal_lukasz, "First name", set()), "Łukasz")
        self.assertEqual(goal_rules.value_for_field(goal_lukasz, "Family name", set()), "Kowalski")

    def test_goal_rules_phone_label_not_filled_with_phone_number(self):
        goal = "Go to the new contact screen: First Name: Alice, Last Name: Smith, Phone: +15550102, Phone Label: Work. Do NOT hit save."
        slots = {
            "first_name": "Alice",
            "last_name": "Smith",
            "phone": "+15550102",
            "phone_label": "Work",
        }
        self.assertEqual(
            goal_rules.value_for_field(goal, "Phone label", set(), extra_slots=slots, n_editable=4),
            "Work",
        )
        self.assertIsNone(
            goal_rules.value_for_field(goal, "Phone label", {"Work"}, extra_slots=slots, n_editable=4)
        )
        self.assertEqual(
            goal_rules.value_for_field(goal, "Phone", {"Work"}, extra_slots=slots, n_editable=4),
            "+15550102",
        )

    def test_goal_rules_extra_slots_beats_blind_quoted_fallback_on_multi_field_form(self):
        goal = (
            "In Simple Calendar Pro, create a calendar event on 2023-10-15 at 14h "
            "with the title 'Team Sync' and the description 'Quarterly review'. "
            "The event should last for 30 mins."
        )
        slots = {
            "date": "2023-10-15",
            "start_time": "14:00",
            "title": "Team Sync",
            "description": "Quarterly review",
            "duration": "30",
        }
        used = {"Team Sync"}
        self.assertIsNone(goal_rules.value_for_field(goal, "Title", used, extra_slots=slots, n_editable=5))
        self.assertEqual(goal_rules.value_for_field(goal, "Start time", used, extra_slots=slots, n_editable=5), "14:00")
        self.assertEqual(goal_rules.value_for_field(goal, "Duration", used, extra_slots=slots, n_editable=5), "30")
        self.assertEqual(goal_rules.value_for_field(goal, "Description", used, extra_slots=slots, n_editable=5), "Quarterly review")

    def test_form_guard_ignores_picker_inputs_hidden_fields_and_search_quotes_over_fab_nav(self):
        goal = "Create a new note in Markor named 'search tips' with text 'milk'"
        search_bar = _Elem(hint="Search", rid="net.gsantner.markor:id/search_src_text", editable=True)
        fab = _Elem(desc="Create a new file", rid="net.gsantner.markor:id/fab_add", editable=False)
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish"}]
        self.assertTrue(form_guard.is_unrelated_search_field(goal, search_bar))
        self.assertFalse(form_guard.pending_fields(goal, [search_bar], set()))
        fg = form_guard.decide(goal, cands, {"i0": search_bar, "i1": fab}, [search_bar], set(), scores=[-5.0, 2.0, NEG])
        self.assertEqual(fg["status"], "inactive")
        self.assertEqual(fg["promote"], {})

        # Picker dialog NumberPicker EditText must NOT be promoted over OK / Back / FAB.
        cal_goal = "In Simple Calendar Pro, create a calendar event on 2023-10-15 at 14h with the title 'Team Sync'."
        num_picker = _Elem(text="12", rid="android:id/numberpicker_input", editable=True)
        mat_hour = _Elem(text="14", rid="com.google.android.material:id/material_hour_tv", editable=True)
        hidden_title = _Elem(hint="Title", editable=True, visible=False)
        nav_back = _Elem(desc="Navigate up", editable=False)
        ok_btn = _Elem(text="OK", editable=False)
        picker_cands = [
            {"kind": "node", "ref": "i0"},
            {"kind": "node", "ref": "i1"},
            {"kind": "node", "ref": "i2"},
            {"kind": "node", "ref": "i3"},
            {"kind": "node", "ref": "i4"},
            {"kind": "finish"},
        ]
        picker_els = {"i0": num_picker, "i1": mat_hour, "i2": hidden_title, "i3": nav_back, "i4": ok_btn}
        fg_picker = form_guard.decide(
            cal_goal,
            picker_cands,
            picker_els,
            [num_picker, mat_hour, hidden_title],
            set(),
            scores=[0.1, 0.1, 0.1, 1.0, 5.0, NEG],
            extra_slots={"title": "Team Sync"},
        )
        self.assertEqual(fg_picker["status"], "inactive")
        self.assertEqual(fg_picker["promote"], {})
        self.assertEqual(fg_picker["overrides"], {})

    def test_form_guard_expanded_form_and_negative_commit_safety(self):
        goal = (
            "In Broccoli, create a recipe titled 'Pasta' in category 'Dinner' "
            "with 4 servings and notes 'Serve hot'. Do NOT hit save."
        )
        title_box = _Elem(hint="Title", editable=True)
        cat_btn = _Elem(text="Categories", editable=False)
        serv_box = _Elem(hint="Servings", editable=True)
        notes_box = _Elem(hint="Notes", editable=True)
        save_btn = _Elem(text="Save", editable=False)
        slots = {"title": "Pasta", "category": "Dinner", "servings": "4", "notes": "Serve hot"}
        cands = [
            {"kind": "node", "ref": "i0"},
            {"kind": "node", "ref": "i1"},
            {"kind": "node", "ref": "i2"},
            {"kind": "node", "ref": "i3"},
            {"kind": "node", "ref": "i4"},
            {"kind": "finish"},
        ]
        node_els = {"i0": title_box, "i1": cat_btn, "i2": serv_box, "i3": notes_box, "i4": save_btn}
        editables = [title_box, serv_box, notes_box]

        dec1 = form_guard.decide(goal, cands, node_els, editables, set(), scores=[0, 1, 0, 0, 10, NEG], extra_slots=slots)
        self.assertEqual(dec1["promote"], {0: "Pasta"})
        self.assertIn(4, dec1["overrides"])

        dec2 = form_guard.decide(goal, cands, node_els, editables, {"Pasta"}, scores=[0, 1, 0, 0, 10, NEG], extra_slots=slots)
        self.assertEqual(dec2["promote"], {2: "4"})
        self.assertIn(4, dec2["overrides"])

        dec3 = form_guard.decide(goal, cands, node_els, editables, {"Pasta", "4"}, scores=[0, 1, 0, 0, 10, NEG], extra_slots=slots)
        self.assertEqual(dec3["promote"], {3: "Serve hot"})
        self.assertIn(4, dec3["overrides"])

        # All editable boxes filled -> Save STILL vetoed (negative commit), nothing promoted, finish allowed.
        dec4 = form_guard.decide(goal, cands, node_els, editables, {"Pasta", "4", "Serve hot"}, scores=[0, 1, 0, 0, 10, NEG], extra_slots=slots)
        self.assertEqual(dec4["promote"], {})
        self.assertIn(4, dec4["overrides"])
        self.assertNotIn(5, dec4["overrides"])
        self.assertTrue(dec4["prohibited_vetoed"])

    def test_backward_compatible_signatures(self):
        self.assertEqual(list(inspect.signature(form_guard.pending_fields).parameters), ["goal", "editable_elements", "used", "extra_slots"])
        self.assertEqual(list(inspect.signature(form_guard.decide).parameters), ["goal", "candidates", "node_elements", "editable_elements", "used", "scores", "extra_slots"])
        self.assertEqual(list(inspect.signature(form_guard.is_unrelated_search_field).parameters), ["goal", "element"])
        self.assertEqual(list(inspect.signature(goal_rules.value_for_field).parameters), ["goal", "label", "used", "extra_slots", "n_editable"])
        self.assertEqual(list(inspect.signature(goal_rules.app_for_goal).parameters), ["goal"])
        for meth in (ParamExtractor.extract, ParamExtractor.ensure_goal_values, ParamExtractor.map_fields, ParamExtractor.pending_values):
            sig = inspect.signature(meth)
            self.assertIn("context_hints", sig.parameters)
            self.assertIsNone(sig.parameters["context_hints"].default)


class Phase2BatchAndPickerCommitTests(unittest.TestCase):
    def test_run_batch_classify_result_distinguishes_pass_partial_fail(self):
        self.assertEqual(run_batch.classify_result(1.0), "PASS")
        self.assertEqual(run_batch.classify_result(True), "PASS")
        self.assertEqual(run_batch.classify_result(0.5), "PARTIAL")
        self.assertEqual(run_batch.classify_result(0.25), "PARTIAL")
        self.assertEqual(run_batch.classify_result(0.0), "FAIL")
        self.assertEqual(run_batch.classify_result(False), "FAIL")
        self.assertEqual(run_batch.classify_result(None), "FAIL")

    def test_aw_device_clears_last_tap_on_coordinate_tap_and_detects_picker_ok(self):
        from unittest import mock
        import aw_agent_p3_fix1 as p3f
        from android_world.env import representation_utils as ru

        dev = p3f.AWDevice(env=object())
        ok_el = ru.UIElement(
            text="OK",
            resource_id="android:id/button1",
            class_name="android.widget.Button",
            bbox_pixels=ru.BoundingBox(700, 900, 1400, 1500),
        )
        dp_el = ru.UIElement(
            text="29",
            resource_id="android:id/datePicker",
            class_name="android.widget.DatePicker",
            bbox_pixels=ru.BoundingBox(100, 900, 400, 1200),
        )
        dev.els = [dp_el, ok_el]
        with mock.patch.object(dev, "_do"):
            dev.tap("i1", None, None)
            self.assertEqual(dev.last_tap, "OK")
            self.assertTrue(dev.last_tap_was_picker)

            # Subsequent VLM coordinate tap (ref=None) must clear last_tap so "OK" isn't stale.
            dev.tap(None, 400, 900)
            self.assertIsNone(dev.last_tap)
            self.assertIsNone(dev.last_tap_rid)
            self.assertFalse(dev.last_tap_was_picker)

            # Non-picker dialog (Markor folder OK) is NOT marked as picker confirm.
            note_box = ru.UIElement(
                text="my_folder",
                resource_id="net.gsantner.markor:id/new_file_dialog__name",
                class_name="android.widget.EditText",
                bbox_pixels=ru.BoundingBox(100, 900, 400, 500),
            )
            dev.els = [note_box, ok_el]
            dev.tap("i1", None, None)
            self.assertEqual(dev.last_tap, "OK")
            self.assertFalse(dev.last_tap_was_picker)

    def test_policy_p3_skips_picker_or_subdialog_ok_commit_but_keeps_save_and_folder_ok(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish"}]
        ranker = lambda cs: {"node": [-1.0], "fixed": [NEG] * 7}

        # 1. Picker OK flag blocks premature commit.
        st_picker = p3.PolicyState()
        st_picker.typed_any = True
        st_picker.last_action_kind = "tap"
        st_picker.last_tap_label = "OK"
        st_picker.last_tap_is_picker = True
        sc1 = p3.rank_scores({"candidates": cands, "step": 8}, st_picker, {"i0": {"node_text": "16:00", "tap_ok": True}}, ranker, 20, "simple calendar pro")
        self.assertEqual(sc1[1], NEG)

        # 2. Picker resource_id blocks premature commit.
        st_rid = p3.PolicyState()
        st_rid.typed_any = True
        st_rid.last_action_kind = "tap"
        st_rid.last_tap_label = "OK"
        st_rid.last_tap_rid = "com.simplemobiletools.calendar.pro:id/material_timepicker_ok_button"
        sc2 = p3.rank_scores({"candidates": cands, "step": 8}, st_rid, {"i0": {"node_text": "16:00", "tap_ok": True}}, ranker, 20, "simple calendar pro")
        self.assertEqual(sc2[1], NEG)

        # 3. Generic dialog OK when form still shows Save button blocks premature commit.
        st_sub = p3.PolicyState()
        st_sub.typed_any = True
        st_sub.last_action_kind = "tap"
        st_sub.last_tap_label = "OK"
        sc3 = p3.rank_scores({"candidates": cands, "step": 8}, st_sub, {"i0": {"node_text": "Save | Save", "tap_ok": True}}, ranker, 20, "simple calendar pro")
        self.assertEqual(sc3[1], NEG)

        # 4. Non-picker Markor folder OK (list screen, no Save button) still commits.
        st_folder = p3.PolicyState()
        st_folder.typed_any = True
        st_folder.last_action_kind = "tap"
        st_folder.last_tap_label = "OK"
        sc4 = p3.rank_scores({"candidates": cands, "step": 4}, st_folder, {"i0": {"node_text": "my_folder", "tap_ok": True}}, ranker, 15, "markor")
        self.assertEqual(sc4[1], 1e9)

        # 5. Real Save tap commits normally.
        st_save = p3.PolicyState()
        st_save.typed_any = True
        st_save.last_action_kind = "tap"
        st_save.last_tap_label = "Save"
        sc5 = p3.rank_scores({"candidates": cands, "step": 10}, st_save, {"i0": {"node_text": "Event", "tap_ok": True}}, ranker, 20, "simple calendar pro")
        self.assertEqual(sc5[1], 1e9)


if __name__ == "__main__":
    unittest.main(verbosity=1)
