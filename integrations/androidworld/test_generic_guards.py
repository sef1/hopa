"""Offline unit tests for generic_guards (multi-item, intent vlm_first, CAB, pickers, save/toolbar, query buffer)."""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import app_skills
import generic_guards as gg
import skill_v1


class _BBox:
    def __init__(self, x1, y1, x2, y2):
        self.x_min, self.y_min, self.x_max, self.y_max = x1, y1, x2, y2


class _El:
    def __init__(
        self,
        *,
        text=None,
        desc=None,
        rid=None,
        cls="android.widget.TextView",
        bbox=None,
        editable=False,
        visible=True,
        clickable=True,
        scrollable=False,
        pkg="com.example.app",
    ):
        self.text = text
        self.content_description = desc
        self.resource_id = rid
        self.class_name = cls
        self.bbox_pixels = _BBox(*bbox) if bbox else None
        self.is_editable = editable
        self.is_visible = visible
        self.is_clickable = clickable
        self.is_scrollable = scrollable
        self.package_name = pkg


class GenericGuardsTests(unittest.TestCase):
    def setUp(self):
        self._prev_app_skills = os.environ.get("HOPA_APP_SKILLS")
        os.environ["HOPA_APP_SKILLS"] = "1"

    def tearDown(self):
        if self._prev_app_skills is None:
            os.environ.pop("HOPA_APP_SKILLS", None)
        else:
            os.environ["HOPA_APP_SKILLS"] = self._prev_app_skills

    def test_intent_level_vlm_first_distinguishes_create_vs_delete(self):
        markor = next(s for s in app_skills.load_skills() if s.name == "markor")
        self.assertFalse(markor.vlm_first)
        self.assertFalse(gg.goal_requires_vlm_first("Create a new note in Markor named a.md", markor, "create"))
        self.assertTrue(gg.goal_requires_vlm_first("Delete the note in Markor named a.md", markor, "delete"))
        self.assertTrue(gg.goal_requires_vlm_first("Delete all my notes in Markor.", markor, "delete"))
        self.assertTrue(gg.goal_requires_vlm_first("Create a new folder in Markor named work", markor, "create"))
        self.assertTrue(gg.goal_requires_vlm_first("Add expenses from Gallery in Pro Expense", None, None))

        sms = next(s for s in app_skills.load_skills() if s.name == "simple_sms_messenger")
        self.assertFalse(gg.goal_requires_vlm_first("Send an SMS to +1555 saying hi", sms, "send"))
        self.assertTrue(gg.goal_requires_vlm_first("Resend the message I just sent to Bob", sms, None))

    def test_toolbar_action_hints_and_dirty_editor_terminate_redirect(self):
        els = [
            _El(text="Ignorance is bliss.", editable=True, bbox=[40, 220, 1000, 900]),
            _El(desc="Undo", rid="net.gsantner.markor:id/action_undo", cls="android.widget.ActionMenuItemView", bbox=[680, 70, 780, 170]),
            _El(desc="Save", rid="net.gsantner.markor:id/action_save", cls="android.widget.ActionMenuItemView", bbox=[860, 70, 960, 170]),
        ]
        hint = gg.toolbar_action_hints(els, screen=(1080, 2400))
        self.assertIn("Save (#action_save)=[842, 50]", hint)

        res = {"stop": False, "action": {"action": "terminate", "status": "success"}, "raw_response": "{}"}
        prior = [{"action_type": "input_text", "text": "Ignorance is bliss."}]
        out = gg.redirect_vlm_result_if_needed(
            res,
            els=els,
            prior=prior,
            goal="Create a new note in Markor named a.md with text: Ignorance is bliss.",
            allow_commit=True,
            prohibited_verbs_fn=skill_v1.prohibited_commit_verbs,
            goal_verb_fn=skill_v1.goal_verb,
            screen=(1080, 2400),
        )
        self.assertEqual(out["action"]["action"], "click")
        self.assertEqual(out["action"]["pixel_coordinate"], [910, 120])
        self.assertIn('"action": "click"', out["raw_response"])

        # Draft goal must NOT redirect to Save!
        out_draft = gg.redirect_vlm_result_if_needed(
            res,
            els=els,
            prior=prior,
            goal="Create a draft contact and do not save",
            allow_commit=True,
            prohibited_verbs_fn=skill_v1.prohibited_commit_verbs,
            goal_verb_fn=skill_v1.goal_verb,
            screen=(1080, 2400),
        )
        self.assertEqual(out_draft["action"]["action"], "terminate")

    def test_selection_mode_hint_and_repeat_long_press_redirect(self):
        els = [
            _El(text="1 selected", rid="android:id/action_bar_title", bbox=[120, 80, 380, 160]),
            _El(desc="Delete", rid="com.google.android.documentsui:id/action_menu_delete", cls="android.widget.ActionMenuItemView", bbox=[840, 70, 940, 170]),
        ]
        hint = gg.selection_mode_hint(els, screen=(1080, 2400))
        self.assertIn("Selection mode is ALREADY ACTIVE", hint)

        res = {"stop": False, "action": {"action": "long_press", "coordinate": [275, 790]}, "raw_response": "{}"}
        out = gg.redirect_vlm_result_if_needed(
            res,
            els=els,
            prior=[{"action_type": "long_press"}],
            goal="Delete the file foo.mp3",
            allow_commit=True,
            goal_verb_fn=skill_v1.goal_verb,
            screen=(1080, 2400),
        )
        self.assertEqual(out["action"]["action"], "click")
        self.assertEqual(out["action"]["pixel_coordinate"], [890, 120])

    def test_picker_and_scrollable_unfilled_hints(self):
        els = [
            _El(cls="android.widget.TimePicker", rid="com.android:id/timePicker", bbox=[100, 400, 980, 1400]),
            _El(desc="Switch to text input mode", rid="com.android:id/material_timepicker_mode_button", bbox=[80, 1450, 200, 1570]),
        ]
        pk = gg.picker_mode_hint(els, screen=(1080, 2400))
        self.assertIn("Picker dialog open", pk)
        self.assertIn("[130, 629]", pk)

        scroll_els = [
            _El(cls="android.widget.ScrollView", scrollable=True, bbox=[0, 100, 1080, 2200]),
            _El(text="Chicken Wrap", editable=True, bbox=[50, 300, 900, 400]),
        ]
        sc_hint = gg.scrollable_unfilled_hint(scroll_els, ["1 cup lettuce"], [scroll_els[1]])
        self.assertIn("below the fold", sc_hint)

        # Wide shallow horizontal strip: emits horizontal hint, does NOT trigger vertical "below the fold".
        h_els = [
            _El(cls="androidx.recyclerview.widget.RecyclerView", scrollable=True, bbox=[0, 1000, 1080, 1240]),
            _El(text="Filled", editable=True, bbox=[50, 300, 900, 400]),
        ]
        h_hint = gg.horizontal_scrollable_hint(h_els, screen=(1080, 2400))
        self.assertIn("Horizontal scrollable row at y=466", h_hint)
        self.assertIn("swipe left along y=466", h_hint)
        self.assertEqual(gg.scrollable_unfilled_hint(h_els, ["Health Care"], [h_els[1]], screen=(1080, 2400)), "")
        # Full-screen vertical ScrollView is never treated as a horizontal row.
        self.assertEqual(gg.horizontal_scrollable_hint(scroll_els, screen=(1080, 2400)), "")
        # Explicit HorizontalScrollView wins over a wide-shallow scrollable band.
        both_h = [
            _El(cls="androidx.recyclerview.widget.RecyclerView", scrollable=True, bbox=[0, 800, 1080, 1000]),
            _El(cls="android.widget.HorizontalScrollView", scrollable=True, bbox=[40, 1200, 1040, 1360]),
        ]
        self.assertIn("Horizontal scrollable row at y=533", gg.horizontal_scrollable_hint(both_h, screen=(1080, 2400)))

    def test_multi_item_queue_advances_cleanly(self):
        q = gg.MultiItemQueue.from_raw_lists(
            {"name": ["Coffee", "Lunch"], "amount": ["5.00", "12.50"], "category": ["Food", "Others"]}
        )
        self.assertIsNotNone(q)
        self.assertEqual(q.active_item(), {"name": "Coffee", "amount": "5.00", "category": "Food"})
        self.assertIn("active item 1/2", q.prompt_hint())

        # While EditText still visible -> do not advance yet
        advanced = q.advance_if_saved(
            prior=[{"action_type": "click"}],
            prior_labels={0: "SAVE"},
            screen_hash="H1",
            els=[_El(text="Coffee", editable=True)],
        )
        self.assertFalse(advanced)

        # Returned to list screen (no editables) -> advance cleanly to item 2
        advanced2 = q.advance_if_saved(
            prior=[{"action_type": "click"}],
            prior_labels={0: "SAVE"},
            screen_hash="H2",
            els=[_El(text="Logs", editable=False)],
        )
        self.assertTrue(advanced2)
        self.assertEqual(q.active_item(), {"name": "Lunch", "amount": "12.50", "category": "Others"})
        self.assertIn("active item 2/2", q.prompt_hint())

        # "Add to playlist" opens the dialog; it must NOT prematurely advance the queue.
        q_pl = gg.MultiItemQueue.from_raw_lists({"playlist_files": ["clip1.mp4", "clip2.mp4", "clip3.mp4"]})
        self.assertFalse(
            q_pl.advance_if_saved(
                prior=[{"action_type": "click"}],
                prior_labels={0: "Add to playlist"},
                screen_hash="H3",
                els=[],
            )
        )
        self.assertTrue(
            q_pl.advance_if_saved(
                prior=[{"action_type": "click"}, {"action_type": "click"}],
                prior_labels={0: "Add to playlist", 1: "SAVE"},
                screen_hash="H4",
                els=[],
            )
        )
        self.assertEqual(q_pl.active_item(), {"playlist_files": "clip2.mp4"})
        # After all items are saved, queue marks COMPLETE and stops re-prompting the last item.
        self.assertTrue(
            q.advance_if_saved(
                prior=[{"action_type": "click"}, {"action_type": "click"}],
                prior_labels={0: "SAVE", 1: "SAVE"},
                screen_hash="H5",
                els=[],
            )
        )
        self.assertTrue(q.is_complete())
        self.assertEqual(q.active_item(), {})
        self.assertIn("COMPLETE (2/2 items saved)", q.prompt_hint())

    def test_composed_path_basename_grounding(self):
        import param_extractor as pe

        goal = (
            'Create a playlist titled "Series" with the following files '
            "(located in Internal Memory/Videos), in order: clip_1.mp4, clip_2.mp4"
        )
        raw = (
            '{"title": "Series", "playlist_files": '
            '["Internal Memory/Videos/clip_1.mp4", "Internal Memory/Videos/clip_2.mp4"]}'
        )
        ex = pe.ParamExtractor(type("L", (), {"complete": lambda _s, *a, **k: type("R", (), {"text": raw})()})())
        ex.ensure_goal_values(goal)
        self.assertEqual(ex._multi_item_slots["playlist_files"], ["clip_1.mp4", "clip_2.mp4"])

    def test_multi_item_queue_from_numbered_dict(self):
        q = gg.MultiItemQueue.from_numbered_dict({
            "expense_1_name": "Social Club Dues",
            "expense_1_amount": "67.41",
            "expense_2_name": "Legal Fees",
            "expense_2_amount": "10.14",
            "expense_3_name": "Stationery",
            "expense_3_amount": "5.00",
        })
        self.assertIsNotNone(q)
        self.assertEqual(len(q.items), 3)
        self.assertEqual(q.active_item(), {"name": "Social Club Dues", "amount": "67.41"})
        self.assertIn("active item 1/3", q.prompt_hint())
        self.assertIsNone(gg.MultiItemQueue.from_numbered_dict({"expense_1_name": "Only one"}))

    def test_query_observation_buffer_accumulates_prior_screens(self):
        buf = gg.QueryObservationBuffer()
        buf.record("H1", [_El(text="Oct 01"), _El(text="Running 5.2 km")])
        buf.record("H2", [_El(text="Oct 02"), _El(text="Cycling 12 km")])
        hint_h2 = buf.format_hint(current_hash="H2")
        self.assertIn("Screen #1: Oct 01 | Running 5.2 km", hint_h2)
        self.assertNotIn("Cycling 12 km", hint_h2)

    def test_satisfied_date_row_indices_matches_iso_date_forms(self):
        self.assertTrue(gg.date_text_matches_iso("October 15 (Sun)", "2023-10-15"))
        self.assertTrue(gg.date_text_matches_iso("Oct 15, 2023", "2023-10-15"))
        self.assertTrue(gg.date_text_matches_iso("15 October", "2023-10-15"))
        self.assertTrue(gg.date_text_matches_iso("10/15/2023", "2023-10-15"))
        self.assertFalse(gg.date_text_matches_iso("October 15 (Sun)", "2023-10-16"))
        self.assertFalse(gg.date_text_matches_iso("October 15 (Sun)", "2023-10-29"))
        els = [
            _El(text="October 15 (Sun)", rid="com.simplemobiletools.calendar.pro:id/event_start_date"),
            _El(text="October 15 (Sun)", rid="com.simplemobiletools.calendar.pro:id/list_item_title"),
        ]
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}]
        self.assertEqual(gg.satisfied_date_row_indices(cands, els, {"start_date": "2023-10-15"}), [0])
        self.assertEqual(gg.satisfied_date_row_indices(cands, els, {"start_date": "2023-10-16"}), [])

    def test_satisfied_time_row_indices_matches_24h_and_12h(self):
        self.assertTrue(gg.time_text_matches_hhmm("14:00", "14:00"))
        self.assertTrue(gg.time_text_matches_hhmm("2:00 PM", "14:00"))
        self.assertFalse(gg.time_text_matches_hhmm("2:00 AM", "14:00"))
        self.assertFalse(gg.time_text_matches_hhmm("15:00", "14:00"))
        els = [
            _El(text="14:00", rid="com.simplemobiletools.calendar.pro:id/event_start_time"),
            _El(text="15:00", rid="com.simplemobiletools.calendar.pro:id/event_end_time"),
            _El(text="14:00", rid="com.simplemobiletools.calendar.pro:id/list_item_title"),
        ]
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "node", "ref": "i2"}]
        self.assertEqual(
            gg.satisfied_time_row_indices(cands, els, start_24="14:00", end_24="15:00"),
            [0, 1],
        )
        self.assertEqual(
            gg.satisfied_time_row_indices(cands, els, start_24="14:00", end_24="14:30"),
            [0],
        )

    def test_unsatisfied_datetime_rows_and_save_button_indices(self):
        els = [
            _El(text="Save", desc="Save", rid="com.app:id/save", bbox=[900, 80, 1020, 180]),
            _El(text="October 15 (Sun)", rid="com.app:id/event_start_date"),
            _El(text="13:00", rid="com.app:id/event_start_time"),
            _El(text="13:30", rid="com.app:id/event_end_time"),
            _El(text="OK", rid="android:id/button1"),
        ]
        cands = [{"kind": "node", "ref": f"i{i}"} for i in range(len(els))]
        self.assertEqual(gg.unsatisfied_date_row_indices(cands, els, {"date": "2023-10-29"}), [1])
        self.assertEqual(gg.unsatisfied_date_row_indices(cands, els, {"date": "2023-10-15"}), [])
        self.assertEqual(gg.unsatisfied_time_row_indices(cands, els, start_24="13:00", end_24="14:00"), [3])
        self.assertEqual(gg.unsatisfied_time_row_indices(cands, els, start_24="13:00", end_24="13:30"), [])
        self.assertEqual(gg.form_save_button_indices(cands, els), [0])
        msg = gg.unsatisfied_datetime_summary(els, {"date": "2023-10-29"}, start_24="13:00", end_24="14:00")
        self.assertIn("event_start_date", msg)
        self.assertIn("2023-10-29", msg)
        self.assertIn("event_end_time", msg)
        self.assertIn("14:00", msg)
        self.assertNotIn("event_start_time", msg)


if __name__ == "__main__":
    unittest.main()
