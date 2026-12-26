"""Unit tests for the generic Material TimePicker controller (`picker_rule.py`)."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import picker_rule as pr


class _El:
    def __init__(
        self,
        *,
        text="",
        desc="",
        hint="",
        rid="",
        cls="android.view.View",
        pkg="com.example.app",
        bbox=None,
        editable=False,
        clickable=True,
        visible=True,
        checked=False,
        selected=False,
    ):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.resource_id = rid
        self.class_name = cls
        self.package_name = pkg
        self.bbox_pixels = None
        if bbox is not None:
            self.bbox_pixels = type(
                "BBox", (), {"x_min": bbox[0], "y_min": bbox[1], "x_max": bbox[2], "y_max": bbox[3]}
            )()
        self.is_editable = editable
        self.is_clickable = clickable
        self.is_visible = visible
        self.is_checked = checked
        self.is_selected = selected


class TimePickerRuleTests(unittest.TestCase):
    def test_resolve_target_times_from_duration_and_explicit_end(self):
        self.assertEqual(
            pr.resolve_target_times({"start_time": "5:00", "duration": "60"}),
            {"start_24": "05:00", "end_24": "06:00", "duration_mins": 60},
        )
        self.assertEqual(
            pr.resolve_target_times({"start_time": "23:30", "duration": 60}),
            {"start_24": "23:30", "end_24": "00:30", "duration_mins": 60},
        )
        self.assertEqual(
            pr.resolve_target_times({"start_time": "09:00", "end_time": "10:15"}),
            {"start_24": "09:00", "end_24": "10:15", "duration_mins": None},
        )
        self.assertIsNone(pr.resolve_target_times({"title": "Coffee"}))

    def test_date_picker_is_ignored(self):
        els = [
            _El(cls="android.widget.DatePicker", rid="android:id/datePicker", bbox=[100, 400, 980, 1600]),
            _El(text="OK", rid="android:id/button1", bbox=[700, 1700, 900, 1820]),
        ]
        self.assertFalse(pr.is_time_picker_open(els))
        sess = pr.TimePickerSession()
        self.assertIsNone(sess.plan_next_action(els, {"start_time": "05:00", "duration": 60}))

    def test_full_24h_start_and_end_time_picker_flow(self):
        params = {"start_time": "05:00", "duration": 60}
        sess = pr.TimePickerSession()

        clock_els = [
            _El(cls="android.view.ViewGroup", rid="com.app:id/material_timepicker_container", bbox=[100, 400, 980, 1900]),
            _El(
                desc="Switch to text input mode",
                rid="com.app:id/material_timepicker_mode_button",
                cls="android.widget.ImageButton",
                bbox=[180, 1750, 290, 1870],
            ),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[760, 1750, 910, 1870]),
        ]

        # 1. Start picker opens in clock mode -> switch to text input
        a1 = sess.plan_next_action(clock_els, params, last_tap_rid="com.app:id/event_start_time")
        self.assertIsNotNone(a1)
        self.assertEqual(a1["action"]["action"], "click")
        self.assertEqual(a1["action"]["pixel_coordinate"], [235, 1810])

        # 2. Text mode opens showing 16:00 -> type hour "05"
        text_els_16 = [
            _El(cls="android.widget.EditText", text="16", rid="com.app:id/edt_0", editable=True, bbox=[200, 800, 420, 960]),
            _El(cls="android.widget.EditText", text="00", rid="com.app:id/edt_1", editable=True, bbox=[520, 800, 740, 960]),
            _El(cls="android.view.ViewGroup", rid="com.app:id/material_timepicker_container", bbox=[100, 400, 980, 1900]),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[760, 1750, 910, 1870]),
        ]
        a2 = sess.plan_next_action(text_els_16, params)
        self.assertEqual(a2["action"], {"action": "type", "text": "05", "ref": "i0"})

        # 3. Hour now 05, minute already 00 -> click OK
        text_els_05 = [
            _El(cls="android.widget.EditText", text="05", rid="com.app:id/edt_0", editable=True, bbox=[200, 800, 420, 960]),
            _El(cls="android.widget.EditText", text="00", rid="com.app:id/edt_1", editable=True, bbox=[520, 800, 740, 960]),
            _El(cls="android.view.ViewGroup", rid="com.app:id/material_timepicker_container", bbox=[100, 400, 980, 1900]),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[760, 1750, 910, 1870]),
        ]
        a3 = sess.plan_next_action(text_els_05, params)
        self.assertEqual(a3["action"]["action"], "click")
        self.assertEqual(a3["action"]["pixel_coordinate"], [835, 1810])

        # 4. Back on form -> returns None and clears session
        form_els = [_El(text="Save", rid="com.app:id/save", bbox=[960, 120, 1060, 220])]
        self.assertIsNone(sess.plan_next_action(form_els, params))

        # 5. End picker opens -> switches to text input, types "06", clicks OK
        e1 = sess.plan_next_action(clock_els, params, last_tap_rid="com.app:id/event_end_time")
        self.assertEqual(e1["action"]["action"], "click")
        self.assertIn("end time picker", e1["thinking"])

        e2 = sess.plan_next_action(text_els_05, params)
        self.assertEqual(e2["action"], {"action": "type", "text": "06", "ref": "i0"})

        text_els_06 = [
            _El(cls="android.widget.EditText", text="06", rid="com.app:id/edt_0", editable=True, bbox=[200, 800, 420, 960]),
            _El(cls="android.widget.EditText", text="00", rid="com.app:id/edt_1", editable=True, bbox=[520, 800, 740, 960]),
            _El(cls="android.view.ViewGroup", rid="com.app:id/material_timepicker_container", bbox=[100, 400, 980, 1900]),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[760, 1750, 910, 1870]),
        ]
        e3 = sess.plan_next_action(text_els_06, params)
        self.assertEqual(e3["action"]["action"], "click")
        self.assertIn("confirm end time 06:00", e3["thinking"])

    def test_12h_pm_selection(self):
        sess = pr.TimePickerSession()
        els = [
            _El(cls="android.widget.EditText", text="05", rid="com.app:id/material_hour_text_input", editable=True, bbox=[200, 800, 420, 960]),
            _El(cls="android.widget.EditText", text="30", rid="com.app:id/material_minute_text_input", editable=True, bbox=[520, 800, 740, 960]),
            _El(text="AM", rid="com.app:id/material_clock_period_am_button", checked=True, bbox=[800, 800, 940, 880]),
            _El(text="PM", rid="com.app:id/material_clock_period_pm_button", checked=False, bbox=[800, 880, 940, 960]),
            _El(cls="android.view.ViewGroup", rid="com.app:id/material_timepicker_container", bbox=[100, 400, 980, 1900]),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[760, 1750, 910, 1870]),
        ]
        a = sess.plan_next_action(els, {"start_time": "17:30"})
        self.assertEqual(a["action"]["action"], "click")
        self.assertEqual(a["action"]["pixel_coordinate"], [870, 920])

    def test_underscore_rid_role_and_behind_dialog_edittexts(self):
        self.assertEqual(pr._infer_opener_role("", "com.app:id/event_end_time"), "end")
        self.assertEqual(pr._infer_opener_role("", "com.app:id/event_start_time"), "start")
        # Full-width form EditTexts behind the dialog must be ignored in favor of the two compact numeric boxes.
        els = [
            _El(cls="android.widget.EditText", text="Call with Team", rid="com.app:id/event_title", editable=True, bbox=[40, 300, 1040, 420]),
            _El(cls="android.widget.EditText", text="Notes", rid="com.app:id/event_desc", editable=True, bbox=[40, 440, 1040, 560]),
            _El(cls="android.widget.EditText", text="16", rid="", editable=True, bbox=[200, 800, 420, 960]),
            _El(cls="android.widget.EditText", text="00", rid="", editable=True, bbox=[520, 800, 740, 960]),
            _El(cls="android.view.ViewGroup", rid="com.app:id/material_timepicker_container", bbox=[100, 400, 980, 1900]),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[760, 1750, 910, 1870]),
        ]
        self.assertEqual(pr._find_time_inputs(els, screen=(1080, 2400)), (2, 3))

    def test_single_focused_edittext_auto_advance_flow(self):
        # Matches real Simple Calendar Pro Material TimePicker A11y tree: only 1 EditText visible at a time.
        params = {"start_time": "05:00", "duration": 60}
        sess = pr.TimePickerSession()
        hour_only = [
            _El(cls="android.widget.EditText", text="16", editable=True, bbox=[256, 723, 508, 933]),
            _El(desc="Switch to clock mode", rid="com.app:id/material_timepicker_mode_button", bbox=[225, 1039, 352, 1165]),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[697, 1044, 865, 1170]),
        ]
        a1 = sess.plan_next_action(hour_only, params, last_tap_rid="com.app:id/event_start_time")
        self.assertEqual(a1["action"], {"action": "type", "text": "05", "ref": "i0"})

        # After typing "05", Material TimePicker auto-advances focus to the right (minute) box reading "00".
        min_only = [
            _El(cls="android.widget.EditText", text="00", editable=True, bbox=[571, 723, 823, 933]),
            _El(desc="Switch to clock mode", rid="com.app:id/material_timepicker_mode_button", bbox=[225, 1039, 352, 1165]),
            _El(text="OK", rid="com.app:id/material_timepicker_ok_button", bbox=[697, 1044, 865, 1170]),
        ]
        a2 = sess.plan_next_action(min_only, params)
        self.assertEqual(a2["action"]["action"], "click")
        self.assertIn("confirm start time 05:00", a2["thinking"])

        # Same sequence with non-zero minutes ("06:30") types minute before clicking OK.
        sess2 = pr.TimePickerSession()
        params2 = {"start_time": "06:30"}
        self.assertEqual(
            sess2.plan_next_action(hour_only, params2)["action"],
            {"action": "type", "text": "06", "ref": "i0"},
        )
        self.assertEqual(
            sess2.plan_next_action(min_only, params2)["action"],
            {"action": "type", "text": "30", "ref": "i0"},
        )
        min_30 = [_El(cls="android.widget.EditText", text="30", editable=True, bbox=[571, 723, 823, 933])] + min_only[1:]
        self.assertIn("confirm start time 06:30", sess2.plan_next_action(min_30, params2)["thinking"])

        # When hour already matches target (20 == 20) and target minute is non-zero (30),
        # focus the right-side minute box instead of clicking OK prematurely.
        sess3 = pr.TimePickerSession()
        params3 = {"start_time": "20:00", "duration": 30}
        hour_20 = [_El(cls="android.widget.EditText", text="20", editable=True, bbox=[256, 723, 508, 933])] + hour_only[1:]
        f1 = sess3.plan_next_action(hour_20, params3, last_tap_rid="com.app:id/event_end_time")
        self.assertEqual(f1["action"]["action"], "click")
        self.assertEqual(f1["action"]["pixel_coordinate"], [697, 828])
        self.assertIn("focus end minute box for 30", f1["thinking"])
        f2 = sess3.plan_next_action(min_only, params3)
        self.assertEqual(f2["action"], {"action": "type", "text": "30", "ref": "i0"})
        # Even if hour box reappears empty/stale after typing minute, don't re-type hour.
        hour_stale = [_El(cls="android.widget.EditText", text="", editable=True, bbox=[256, 723, 508, 933])] + hour_only[1:]
        f3 = sess3.plan_next_action(hour_stale, params3)
        self.assertIn("confirm end time 20:30", f3["thinking"])

    def test_date_picker_selects_day_navigates_month_and_confirms(self):
        oct_els = [
            _El(cls="android.widget.DatePicker", rid="android:id/datePicker", bbox=[100, 400, 980, 1600]),
            _El(text="15", desc="15 October 2023", bbox=[200, 900, 300, 1000], selected=True),
            _El(text="19", desc="19 October 2023", bbox=[500, 900, 600, 1000]),
            _El(text="29", desc="29 October 2023", bbox=[200, 1100, 300, 1200]),
            _El(desc="Next month", rid="android:id/next", bbox=[820, 600, 920, 700]),
            _El(text="OK", rid="android:id/button1", bbox=[700, 1700, 900, 1820]),
        ]
        self.assertTrue(pr.is_date_picker_open(oct_els))
        sess = pr.DatePickerSession()
        a1 = sess.plan_next_action(oct_els, {"date": "2023-10-29"})
        self.assertEqual(a1["action"]["action"], "click")
        self.assertEqual(a1["action"]["pixel_coordinate"], [250, 1150])
        self.assertIn("select date 2023-10-29", a1["thinking"])

        a2 = sess.plan_next_action(oct_els, {"date": "2023-10-29"})
        self.assertEqual(a2["action"]["pixel_coordinate"], [800, 1760])
        self.assertIn("confirm date 2023-10-29", a2["thinking"])

        # Target in November -> navigate Next month first.
        sess2 = pr.DatePickerSession()
        n1 = sess2.plan_next_action(oct_els, {"date": "2023-11-05"})
        self.assertEqual(n1["action"]["pixel_coordinate"], [870, 650])
        self.assertIn("navigate next month", n1["thinking"])

        # Main calendar screen without OK button must NOT trigger DatePickerSession.
        main_cal = [
            _El(cls="android.widget.TextView", text="October", rid="com.app:id/top_value"),
            _El(text="15", desc="15 October 2023", bbox=[200, 900, 300, 1000]),
        ]
        self.assertFalse(pr.is_date_picker_open(main_cal))


if __name__ == "__main__":
    unittest.main()
