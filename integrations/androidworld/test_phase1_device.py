"""Offline unit tests for Phase 1 device primitives, safe typing, and runner budgets."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from android_env.proto import adb_pb2
from android_world.env import representation_utils as ru

import aw_agent_p3_fix1 as p3
import hopa_rpc
import run_batch
import run_task


def _ok_resp(output=b""):
    return adb_pb2.AdbResponse(
        status=adb_pb2.AdbResponse.Status.OK,
        generic=adb_pb2.AdbResponse.GenericResponse(output=output),
    )


def _err_resp():
    return adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.Status.INTERNAL_ERROR)


def _elem(
    text=None,
    hint=None,
    desc=None,
    rid=None,
    cls="android.widget.EditText",
    bbox=(0, 100, 1080, 220),
    scrollable=False,
    editable=True,
):
    return ru.UIElement(
        text=text,
        hint_text=hint,
        content_description=desc,
        resource_id=rid,
        class_name=cls,
        bbox_pixels=ru.BoundingBox(bbox[0], bbox[2], bbox[1], bbox[3]),
        is_scrollable=scrollable,
        is_editable=editable,
    )


class _FakeEnv:
    def __init__(self, screen=(1080, 2400)):
        self.logical_screen_size = screen
        self.controller = object()
        self.foreground_activity_name = "net.gsantner.markor/.MainActivity"
        self.hidden = 0

    def hide_automation_ui(self):
        self.hidden += 1


class HopaRpcTests(unittest.TestCase):
    def test_base_device_does_not_fallback_to_tap(self):
        dev = hopa_rpc.Device()
        with self.assertRaises(NotImplementedError):
            dev.double_tap("i0", 10, 20)
        with self.assertRaises(NotImplementedError):
            dev.long_press("i0", 10, 20)
        with self.assertRaises(NotImplementedError):
            dev.press_key("enter")

    def test_dispatch_routes_new_methods(self):
        calls = []

        class StubDev(hopa_rpc.Device):
            def double_tap(self, ref, x, y):
                calls.append(("double_tap", ref, x, y))

            def long_press(self, ref, x, y):
                calls.append(("long_press", ref, x, y))

            def press_key(self, key):
                calls.append(("press_key", key))

            def apps(self):
                return [{"package": "net.gsantner.markor", "label": "markor"}]

        d = StubDev()
        self.assertEqual(
            hopa_rpc._dispatch("device.double_tap", {"ref": "i1", "x": 5, "y": 6}, d, None, None, None, None),
            {},
        )
        self.assertEqual(
            hopa_rpc._dispatch("device.long_press", {"ref": "i2", "x": 7, "y": 8}, d, None, None, None, None),
            {},
        )
        self.assertEqual(
            hopa_rpc._dispatch("device.key", {"key": "menu"}, d, None, None, None, None),
            {},
        )
        self.assertEqual(
            hopa_rpc._dispatch("device.apps", {}, d, None, None, None, None),
            {"apps": [{"package": "net.gsantner.markor", "label": "markor"}]},
        )
        self.assertEqual(
            calls,
            [
                ("double_tap", "i1", 5, 6),
                ("long_press", "i2", 7, 8),
                ("press_key", "menu"),
            ],
        )


class AWDevicePrimitivesTests(unittest.TestCase):
    def setUp(self):
        self.env = _FakeEnv()
        self.dev = p3.AWDevice(self.env)
        self.dev.sigs = ["sig0"]
        self.dev.els = [_elem(text="Note 1", bbox=(100, 200, 300, 400), editable=False)]

    def test_long_press_and_double_tap_use_adb_utils_not_tap(self):
        with mock.patch("aw_agent_p3_fix1.adb_utils.long_press") as m_lp, \
             mock.patch("aw_agent_p3_fix1.adb_utils.double_tap") as m_dt, \
             mock.patch("aw_agent_p3_fix1.adb_utils.tap_screen") as m_tap:
            self.dev.long_press("i0", None, None)
            self.dev.double_tap(None, 42, 84)

        m_tap.assert_not_called()
        m_lp.assert_called_once_with(200, 300, self.env.controller)
        m_dt.assert_called_once_with(42, 84, self.env.controller)
        self.assertEqual([a["action_type"] for a in self.dev.prior], ["long_press", "double_tap"])
        self.assertEqual(self.dev.last_tap, "Note 1")

    def test_long_press_missing_coords_raises(self):
        with self.assertRaises(ValueError):
            self.dev.long_press(None, None, None)
        with self.assertRaises(ValueError):
            self.dev.double_tap("i99", None, None)

    def test_press_key_enter_and_menu(self):
        with mock.patch("aw_agent_p3_fix1.adb_utils.press_keyboard_generic") as m_key:
            self.dev.press_key("enter")
            self.dev.press_key("MENU")
        self.assertEqual(
            m_key.call_args_list,
            [
                mock.call("KEYCODE_ENTER", self.env.controller),
                mock.call("KEYCODE_MENU", self.env.controller),
            ],
        )
        with self.assertRaises(ValueError):
            self.dev.press_key("power")

    def test_apps_combines_installed_and_pattern_and_caches(self):
        installed = [
            "com.android.internal.systemui.navbar.gestural",
            "com.example.theme.overlay",
            "net.gsantner.markor",
            "com.simplemobiletools.smsmessenger",
            "com.example.customtool",
        ]
        with mock.patch("aw_agent_p3_fix1.adb_utils.get_all_package_names", return_value=installed) as m_pkgs:
            first = self.dev.apps()
            second = self.dev.apps()

        m_pkgs.assert_called_once_with(self.env.controller)
        self.assertEqual(first, second)
        pkgs = [x["package"] for x in first]
        self.assertEqual(
            pkgs,
            ["net.gsantner.markor", "com.simplemobiletools.smsmessenger", "com.example.customtool"],
        )
        by_pkg = {x["package"]: x["label"] for x in first}
        self.assertEqual(by_pkg["net.gsantner.markor"], "markor")
        self.assertEqual(by_pkg["com.simplemobiletools.smsmessenger"], "simple sms messenger")
        self.assertEqual(by_pkg["com.example.customtool"], "customtool")

    def test_apps_bounded_and_fallback_when_empty(self):
        many = [f"com.vendor.app{i}" for i in range(150)]
        with mock.patch("aw_agent_p3_fix1.adb_utils.get_all_package_names", return_value=many):
            res = self.dev.apps()
        self.assertEqual(len(res), p3.AWDevice.MAX_APPS)

        dev2 = p3.AWDevice(self.env)
        with mock.patch("aw_agent_p3_fix1.adb_utils.get_all_package_names", side_effect=RuntimeError("adb err")):
            fallback = dev2.apps()
        self.assertTrue(any(x["package"] == "net.gsantner.markor" and x["label"] == "markor" for x in fallback))


class AWDeviceSafeTypeTests(unittest.TestCase):
    def setUp(self):
        self.env = _FakeEnv()
        self.dev = p3.AWDevice(self.env)
        self.dev.sigs = ["sig0"]

    def _run_type(self, el, text, ref="i0"):
        self.dev.els = [el] if el is not None else []
        with mock.patch("aw_agent_p3_fix1.adb_utils.tap_screen") as m_tap, \
             mock.patch("aw_agent_p3_fix1.adb_utils.issue_generic_request") as m_req, \
             mock.patch("aw_agent_p3_fix1.adb_utils.type_text") as m_type, \
             mock.patch("aw_agent_p3_fix1.adb_utils.press_enter_button") as m_enter, \
             mock.patch("aw_agent_p3_fix1.time.sleep"):
            self.dev.type(text, ref)
        return m_tap, m_req, m_type, m_enter

    def test_markor_existing_note_never_wiped_and_no_forced_enter(self):
        editor = _elem(
            text="Existing Title\nExisting body line",
            rid="net.gsantner.markor:id/document__fragment__edit__content_editor",
            bbox=(0, 260, 1080, 2100),
            scrollable=True,
        )
        m_tap, m_req, m_type, m_enter = self._run_type(editor, "# New Header\n")
        m_tap.assert_called_once_with(540, 1180, self.env.controller)
        m_req.assert_not_called()
        m_type.assert_called_once_with("# New Header\n", self.env.controller, timeout_sec=10)
        m_enter.assert_not_called()

    def test_markor_single_line_existing_note_in_content_editor_not_wiped(self):
        editor = _elem(
            text="Single line note without newline yet",
            rid="net.gsantner.markor:id/document__fragment__edit__content_editor",
            bbox=(0, 260, 1080, 2100),
            scrollable=True,
        )
        _m_tap, m_req, m_type, m_enter = self._run_type(editor, " appended")
        m_req.assert_not_called()
        m_type.assert_called_once_with(" appended", self.env.controller, timeout_sec=10)
        m_enter.assert_not_called()

    def test_contacts_empty_with_hint_no_redundant_clear_and_no_enter(self):
        first_name = _elem(text=None, hint="First name", bbox=(40, 500, 1040, 620))
        m_tap, m_req, m_type, m_enter = self._run_type(first_name, "Hugo")
        m_tap.assert_called_once_with(540, 560, self.env.controller)
        m_req.assert_not_called()
        m_type.assert_called_once_with("Hugo", self.env.controller, timeout_sec=10)
        m_enter.assert_not_called()

    def test_contacts_placeholder_in_text_is_cleared(self):
        first_name = _elem(text="First name", hint="First name", bbox=(40, 500, 1040, 620))
        m_tap, m_req, m_type, m_enter = self._run_type(first_name, "Hugo")
        m_tap.assert_called_once_with(540, 560, self.env.controller)
        m_req.assert_called_once()
        m_type.assert_called_once_with("Hugo", self.env.controller, timeout_sec=10)
        m_enter.assert_not_called()

    def test_simple_sms_placeholder_in_text_without_hint_is_cleared(self):
        msg_box = _elem(text="Type a message", hint=None, bbox=(40, 2000, 900, 2120))
        _m_tap, m_req, m_type, m_enter = self._run_type(msg_box, "On my way")
        m_req.assert_called_once()
        m_type.assert_called_once_with("On my way", self.env.controller, timeout_sec=10)
        m_enter.assert_not_called()

    def test_markor_new_file_single_line_default_cleared_and_empty_body_untouched(self):
        fname = _elem(text="Untitled", hint="Name", bbox=(100, 900, 980, 1020))
        _m_tap, m_req, m_type, _m_enter = self._run_type(fname, "todo.md")
        m_req.assert_called_once()
        m_type.assert_called_once_with("todo.md", self.env.controller, timeout_sec=10)

        body = _elem(text="", hint=None, bbox=(0, 260, 1080, 2100), scrollable=True)
        _m_tap2, m_req2, m_type2, _m_enter2 = self._run_type(body, "Buy milk")
        m_req2.assert_not_called()
        m_type2.assert_called_once_with("Buy milk", self.env.controller, timeout_sec=10)

    def test_type_without_ref_never_wipes_or_presses_enter(self):
        _m_tap, m_req, m_type, m_enter = self._run_type(None, "hello", ref=None)
        _m_tap.assert_not_called()
        m_req.assert_not_called()
        m_type.assert_called_once_with("hello", self.env.controller, timeout_sec=10)
        m_enter.assert_not_called()

    def test_compact_numeric_timepicker_selects_all_without_delete(self):
        minute_chip = _elem(text="00", rid=None, bbox=(571, 723, 823, 933))
        m_tap, m_req, m_type, m_enter = self._run_type(minute_chip, "30", ref="i0")
        m_tap.assert_called_once_with(697, 828, self.env.controller)
        # Must send Ctrl+A only (no KEYCODE_DEL=67, which jumps focus back to hour).
        m_req.assert_called_once_with(
            ["shell", "input", "keycombination", "113", "29"],
            self.env.controller,
        )
        m_type.assert_called_once_with("30", self.env.controller, timeout_sec=10)
        m_enter.assert_not_called()


class AWDeviceRecoveryAndLaunchTests(unittest.TestCase):
    def test_launch_resolves_package_and_retries_start_activity(self):
        env = _FakeEnv()
        dev = p3.AWDevice(env)
        with mock.patch(
            "aw_agent_p3_fix1.adb_utils.start_activity",
            side_effect=[_err_resp(), _ok_resp()],
        ) as m_start, mock.patch("aw_agent_p3_fix1.time.sleep"):
            dev.launch("net.gsantner.markor")
        self.assertEqual(m_start.call_count, 2)
        self.assertEqual(m_start.call_args[0][0], "net.gsantner.markor/net.gsantner.markor.activity.MainActivity")
        self.assertEqual(m_start.call_args[1]["timeout_sec"], 10)

    def test_get_state_with_recovery_retries_transient_a11y_failure(self):
        env = _FakeEnv()
        sentinel = object()
        env.get_state = mock.Mock(side_effect=[RuntimeError("Could not get a11y tree."), sentinel])
        dev = p3.AWDevice(env)
        with mock.patch("aw_agent_p3_fix1.time.sleep"):
            got = dev._get_state_with_recovery()
        self.assertIs(got, sentinel)
        self.assertEqual(env.get_state.call_count, 2)
        self.assertEqual(dev.log[-1]["kind"], "a11y_retry")


class RunnerBudgetAndBaselineTests(unittest.TestCase):
    def test_arg_parsers_default_max_steps_none(self):
        a1 = run_task.build_arg_parser().parse_args(
            ["--task", "SystemWifiTurnOff", "--binary", "awbridge.bat", "--adb", "adb", "--vlm-only"]
        )
        a2 = run_batch.build_arg_parser().parse_args(
            ["--tasks", "SystemWifiTurnOff", "--binary", "awbridge.bat", "--adb", "adb"]
        )
        self.assertIsNone(a1.max_steps)
        self.assertIsNone(a2.max_steps)

    def test_compute_max_steps_dynamic_and_explicit(self):
        self.assertEqual(run_task.compute_max_steps(1.0), 15)
        self.assertEqual(run_task.compute_max_steps(2.5), 25)
        self.assertEqual(run_task.compute_max_steps(6.0), 60)
        self.assertEqual(run_task.compute_max_steps(None), 15)
        self.assertEqual(run_task.compute_max_steps(6.0, explicit_max_steps=12), 12)
        self.assertEqual(run_task.compute_max_steps(1.0, explicit_max_steps=30), 30)

    def test_bind_step_budget_respects_dynamic_and_explicit(self):
        agent = SimpleNamespace(max_steps=15)
        agent.set_max_steps = lambda n: setattr(agent, "max_steps", n)

        run_task.bind_step_budget(agent, explicit_max_steps=None, default_min=15)
        agent.set_max_steps(10)  # easy task complexity=1.0 -> floor 15
        self.assertEqual(agent.max_steps, 15)
        agent.set_max_steps(42)  # hard task complexity=4.2 -> 42 (not clamped to 15)
        self.assertEqual(agent.max_steps, 42)

        run_task.bind_step_budget(agent, explicit_max_steps=9, default_min=15)
        agent.set_max_steps(42)
        self.assertEqual(agent.max_steps, 9)

    def test_setup_emulator_baseline_retries_and_grants_installed(self):
        env = _FakeEnv()
        installed = ["com.simplemobiletools.smsmessenger", "net.gsantner.markor"]
        with mock.patch("run_task.adb_utils.set_default_app", side_effect=[RuntimeError("transient"), _ok_resp()]) as m_def, \
             mock.patch("run_task.adb_utils.issue_generic_request", return_value=_ok_resp()) as m_req, \
             mock.patch("run_task.adb_utils.get_all_package_names", return_value=installed), \
             mock.patch("run_task.adb_utils.grant_permissions") as m_grant, \
             mock.patch("run_task.time.sleep"):
            res = run_task.setup_emulator_baseline(env, retries=2)

        self.assertTrue(res["accessibility_enabled"])
        self.assertTrue(res["sms_role"])
        self.assertEqual(m_def.call_count, 2)
        self.assertEqual(res["granted"], 5)  # 5 SMS permissions; non-installed packages skipped
        self.assertEqual(res["appops"], 1)   # markor MANAGE_EXTERNAL_STORAGE
        self.assertEqual(m_grant.call_count, 5)
        self.assertEqual(m_req.call_count, 3)  # accessibility_enabled + role + appops
        self.assertIn(
            mock.call(["shell", "settings", "put", "secure", "accessibility_enabled", "1"], env.controller),
            m_req.call_args_list,
        )

    def test_setup_emulator_baseline_retries_accessibility_enabled(self):
        env = _FakeEnv()
        with mock.patch("run_task.adb_utils.set_default_app", return_value=_ok_resp()), \
             mock.patch(
                 "run_task.adb_utils.issue_generic_request",
                 side_effect=[RuntimeError("transient"), _ok_resp(), _ok_resp()],
             ) as m_req, \
             mock.patch("run_task.adb_utils.get_all_package_names", return_value=[]), \
             mock.patch("run_task.adb_utils.grant_permissions"), \
             mock.patch("run_task.time.sleep"):
            res = run_task.setup_emulator_baseline(env, retries=2)

        self.assertTrue(res["accessibility_enabled"])
        self.assertEqual(
            m_req.call_args_list[:2],
            [
                mock.call(["shell", "settings", "put", "secure", "accessibility_enabled", "1"], env.controller),
                mock.call(["shell", "settings", "put", "secure", "accessibility_enabled", "1"], env.controller),
            ],
        )


if __name__ == "__main__":
    unittest.main()
