#!/usr/bin/env python3
"""Offline unit tests for Phase 2 toggle skills, generalized probes, composite goals,
and skill_v1 delete target parsing + soft-keyboard backspace guard."""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from android_env.proto import adb_pb2
from android_env.proto.a11y import android_accessibility_forest_pb2 as fp

import aw_agent_p5 as p5
import aw_agent_p6 as p6
import aw_policy_p4
import p4_set_toggle as st
import skill_v0
import skill_v1 as v1
import skill_v1_hook as hook
from p4_context import ForestCtx


def _make_toggle_forest(row_specs, window_id=1, pkg="com.android.settings", window_type=1):
    """Build a synthetic AndroidAccessibilityForest with clickable rows and optional checkable Switch."""
    forest = fp.AndroidAccessibilityForest()
    w = forest.windows.add()
    w.id = window_id
    w.window_type = window_type
    uid = 1
    nodes_meta = []
    for idx, spec in enumerate(row_specs):
        row_uid = uid
        uid += 1
        rn = w.tree.nodes.add()
        rn.unique_id = row_uid
        rn.window_id = window_id
        rn.package_name = spec.get("pkg", pkg)
        rn.class_name = spec.get("cls", "android.widget.LinearLayout")
        rn.text = spec.get("text", "")
        if spec.get("rid"):
            rn.view_id_resource_name = spec["rid"]
        rn.is_visible_to_user = True
        rn.is_clickable = spec.get("clickable", True)
        rn.is_enabled = True
        rn.is_editable = spec.get("editable", False)
        b = spec.get("bounds", [0, 100 + idx * 150, 1080, 240 + idx * 150])
        rn.bounds_in_screen.left, rn.bounds_in_screen.top, rn.bounds_in_screen.right, rn.bounds_in_screen.bottom = b
        if "checked" in spec:
            sw_uid = uid
            uid += 1
            rn.child_ids.append(sw_uid)
            sn = w.tree.nodes.add()
            sn.unique_id = sw_uid
            sn.window_id = window_id
            sn.package_name = spec.get("pkg", pkg)
            sn.class_name = "android.widget.Switch"
            sn.is_visible_to_user = True
            sn.is_checkable = True
            sn.is_checked = bool(spec["checked"])
            sn.is_enabled = True
            sn.bounds_in_screen.left, sn.bounds_in_screen.top, sn.bounds_in_screen.right, sn.bounds_in_screen.bottom = [
                900, b[1] + 20, 1040, b[3] - 20
            ]
        ref = "i%d" % idx
        nodes_meta.append((ref, rn, b, spec))
    return forest, nodes_meta


def _nodes_and_cands(nodes_meta, extra_cands=True):
    nodes = {}
    cands = []
    for ref, rn, b, spec in nodes_meta:
        rid_tail = (rn.view_id_resource_name or "").split("/")[-1]
        node_txt = spec.get("node_text") or (
            "%s | %s" % (rn.text, rid_tail) if (rn.text and rid_tail) else (rn.text or rid_tail)
        )
        nodes[ref] = dict(
            node_text=node_txt,
            cls=rn.class_name.split(".")[-1],
            bounds=list(b),
            uid=rn.unique_id,
            rid=rn.view_id_resource_name or None,
            pkg=rn.package_name,
            scrollable=False,
            tap_ok=True,
        )
        cands.append(dict(kind="node", ref=ref))
    if extra_cands:
        cands += [
            dict(kind="scroll", id="scroll:up"),
            dict(kind="scroll", id="scroll:down"),
            dict(kind="back", id="back"),
            dict(kind="home", id="home"),
            dict(kind="open_app", id="open_app"),
            dict(kind="finish", id="finish"),
        ]
    return nodes, cands


class _FakeElem:
    def __init__(self, rn, b, node_text):
        self.text = rn.text or None
        self.content_description = None
        self.hint_text = None
        self.tooltip = None
        self.resource_id = rn.view_id_resource_name or None
        self.package_name = rn.package_name
        self.class_name = rn.class_name
        self.bbox_pixels = types.SimpleNamespace(x_min=b[0], y_min=b[1], x_max=b[2], y_max=b[3],
                                                 center=((b[0] + b[2]) // 2, (b[1] + b[3]) // 2))
        self.is_editable = rn.is_editable
        self.is_scrollable = False
        self.is_clickable = rn.is_clickable
        self.is_long_clickable = False
        self.is_enabled = True
        self.is_checked = False
        self.is_focused = False
        self.is_visible = True
        rec = [node_text, "o", rn.class_name.split(".")[-1], list(b), 1, 1, rn.unique_id]
        self.metadata = {"rec": rec}


class CompositeToggleParseTests(unittest.TestCase):
    def test_parse_goal_preserved_for_existing_callers(self):
        self.assertEqual(st.parse_goal("Turn wifi off."), dict(status="ok", target="wifi", desired="off"))
        self.assertEqual(
            st.parse_goal("Turn off WiFi, then enable bluetooth"),
            dict(status="unsupported", reason="multiple_intents"),
        )
        self.assertEqual(
            st.parse_goal("Turn off Wi-Fi and turn on Bluetooth."),
            dict(status="unsupported", reason="multiple_intents"),
        )

    def test_parse_goal_sequence_composite_intents(self):
        self.assertIs(st.parse_subgoals, st.parse_goal_sequence)

        r1 = st.parse_goal_sequence("Turn off WiFi, then enable bluetooth")
        self.assertEqual(r1["status"], "ok")
        self.assertFalse(r1["has_non_toggle"])
        self.assertEqual(
            r1["subgoals"],
            [{"target": "wifi", "desired": "off"}, {"target": "bluetooth", "desired": "on"}],
        )

        r2 = st.parse_goal_sequence("Turn off Wi-Fi and turn on Bluetooth.")
        self.assertEqual(r2["status"], "ok")
        self.assertEqual(
            r2["subgoals"],
            [{"target": "wifi", "desired": "off"}, {"target": "bluetooth", "desired": "on"}],
        )

        # Inherited verb/direction across ", then Y" and "and Y"
        r3 = st.parse_goal_sequence("Turn off WiFi, then Bluetooth")
        self.assertEqual(r3["status"], "ok")
        self.assertEqual(
            r3["subgoals"],
            [{"target": "wifi", "desired": "off"}, {"target": "bluetooth", "desired": "off"}],
        )

        r4 = st.parse_goal_sequence("Enable Bluetooth and Airplane mode")
        self.assertEqual(r4["status"], "ok")
        self.assertEqual(
            r4["subgoals"],
            [{"target": "bluetooth", "desired": "on"}, {"target": "airplane", "desired": "on"}],
        )

        # Mixed toggle + non-toggle tail
        r5 = st.parse_goal_sequence("Turn on Wifi, then open the Clock app")
        self.assertEqual(r5["status"], "ok")
        self.assertTrue(r5["has_non_toggle"])
        self.assertEqual(r5["subgoals"], [{"target": "wifi", "desired": "on"}])

        # Polite phrasing must not count as non_toggle remainder
        r6 = st.parse_goal_sequence("Turn off Wi-Fi, please.")
        self.assertEqual(r6["status"], "ok")
        self.assertFalse(r6["has_non_toggle"])

        # DND with "not" inside alias + second toggle
        r7 = st.parse_goal_sequence("Turn on Do Not Disturb, then turn off Wi-Fi")
        self.assertEqual(r7["status"], "ok")
        self.assertEqual(
            r7["subgoals"],
            [{"target": "dnd", "desired": "on"}, {"target": "wifi", "desired": "off"}],
        )

    def test_parse_goal_sequence_fail_closed_and_non_toggle(self):
        self.assertEqual(st.parse_goal_sequence("Do not turn off WiFi and turn on Bluetooth")["status"], "unsupported")
        self.assertEqual(st.parse_goal_sequence("Turn off WiFi unless Bluetooth is on")["status"], "unsupported")
        self.assertEqual(st.parse_goal_sequence("Turn off WiFi and turn on Foobar")["status"], "unsupported")
        self.assertEqual(st.parse_goal_sequence("Open the Clock app")["status"], "non_toggle")
        self.assertEqual(st.parse_goal_sequence("Turn brightness to max")["status"], "non_toggle")


class GeneralizedProbeAndSkillV0Tests(unittest.TestCase):
    def test_settings_key_map_and_make_setting_transport(self):
        self.assertEqual(
            p5.SETTINGS_KEY_MAP,
            {
                "wifi": ("global", "wifi_on"),
                "bluetooth": ("global", "bluetooth_on"),
                "airplane": ("global", "airplane_mode_on"),
                "brightness": ("system", "screen_brightness"),
            },
        )
        calls = []

        def fake_issue(cmd, env):
            calls.append(cmd)
            key = cmd[-1]
            vals = {"wifi_on": b"2\n", "bluetooth_on": b"1\n", "airplane_mode_on": b"0\n", "screen_brightness": b"180\n"}
            if key == "boom":
                return types.SimpleNamespace(status=adb_pb2.AdbResponse.Status.FAILED_PRECONDITION, generic=types.SimpleNamespace(output=b""))
            return types.SimpleNamespace(status=adb_pb2.AdbResponse.Status.OK, generic=types.SimpleNamespace(output=vals[key]))

        stub_env = object()
        with mock.patch("android_world.env.adb_utils.issue_generic_request", side_effect=fake_issue):
            reader = p5.make_setting_transport(stub_env)
            self.assertEqual(reader("wifi_on").strip(), "2")
            self.assertEqual(reader("bluetooth").strip(), "1")
            self.assertEqual(reader("airplane_mode_on").strip(), "0")
            self.assertEqual(reader("screen_brightness").strip(), "180")
            self.assertEqual(reader("system", "screen_brightness").strip(), "180")
            self.assertIsNone(reader("boom"))

        self.assertEqual(
            calls,
            [
                ["shell", "settings", "get", "global", "wifi_on"],
                ["shell", "settings", "get", "global", "bluetooth_on"],
                ["shell", "settings", "get", "global", "airplane_mode_on"],
                ["shell", "settings", "get", "system", "screen_brightness"],
                ["shell", "settings", "get", "system", "screen_brightness"],
                ["shell", "settings", "get", "global", "boom"],
            ],
        )

        self.assertTrue(p5.parse_toggle_setting("wifi", "2"))
        self.assertFalse(p5.parse_toggle_setting("wifi", "0"))
        self.assertTrue(p5.parse_toggle_setting("bluetooth", "1"))
        self.assertFalse(p5.parse_toggle_setting("bluetooth", "0"))
        self.assertIsNone(p5.parse_toggle_setting("bluetooth", "2"))
        self.assertTrue(p5.parse_toggle_setting("airplane", "1"))
        self.assertIsNone(p5.parse_toggle_setting("airplane", "null"))
        self.assertEqual(p5.parse_brightness_setting(" 255\r\n"), 255)
        self.assertIsNone(p5.parse_brightness_setting("null"))

    def test_bluetooth_and_airplane_composed_probes_and_landmarks(self):
        self.assertIn("bluetooth", skill_v0.LANDMARKS)
        self.assertIn("airplane", skill_v0.LANDMARKS)

        # Bluetooth panel: UI switch ON + setting '1' -> holds -> finish promoted
        forest, meta = _make_toggle_forest([{"text": "Use Bluetooth", "checked": True}])
        nodes, cands = _nodes_and_cands(meta)
        scores = [-2.0, -5.0, -5.0, -5.0, -5.0, -5.0, skill_v0.NEG]
        factory = lambda fc, rows: p5.make_toggle_probe(fc, rows, read_setting=lambda k: "1" if k == "bluetooth_on" else "0", require_setting=True)
        out, dec = p5.skill_hook("Turn bluetooth on.", {"candidates": cands}, list(scores), nodes, ForestCtx(forest), "obs1", app="com.android.settings", probe_factory=factory)
        self.assertEqual(dec["probe"], "holds")
        self.assertEqual(dec["probe_reading"]["method"], "ui_switch_state+bluetooth_on_setting")
        self.assertEqual(out[0], skill_v0.NEG)
        self.assertEqual(out[-1], skill_v0.FINISH_PROMOTE_SCORE)

        # Airplane panel: UI switch ON vs setting '0' -> disagreement -> control_veto
        forest_ap, meta_ap = _make_toggle_forest([{"text": "Airplane mode", "checked": True}])
        nodes_ap, cands_ap = _nodes_and_cands(meta_ap)
        factory_disagree = lambda fc, rows: p5.make_toggle_probe(fc, rows, read_setting=lambda k: "0", require_setting=True)
        out_ap, dec_ap = p5.skill_hook("Turn airplane mode on.", {"candidates": cands_ap}, list(scores), nodes_ap, ForestCtx(forest_ap), "obs2", app="com.android.settings", probe_factory=factory_disagree)
        self.assertEqual(dec_ap["probe"], "unknown")
        self.assertEqual(out_ap[0], skill_v0.NEG)
        self.assertEqual(out_ap[-1], skill_v0.NEG)

    def test_composite_goal_end_to_end_steering_and_completion(self):
        goal = "Turn off WiFi, then enable bluetooth"
        state = {"wifi_on": "1", "bluetooth_on": "0"}
        reader = lambda k: state[k]
        factory = lambda fc, rows: p5.make_toggle_probe(fc, rows, read_setting=reader, require_setting=True)

        # 1. Settings home while wifi_on='1': steers to Network & internet (subgoal 0)
        f_home, m_home = _make_toggle_forest([
            {"text": "Network & internet"},
            {"text": "Connected devices"},
        ])
        n_home, c_home = _nodes_and_cands(m_home)
        sc = [-3.0, -3.5, -5.0, -5.0, -4.0, -5.0, -5.0, skill_v0.NEG]
        out1, dec1 = p5.skill_hook(goal, {"candidates": c_home}, list(sc), n_home, ForestCtx(f_home), "o1", app="com.android.settings", probe_factory=factory)
        self.assertEqual(dec1["target"], "wifi")
        self.assertEqual(dec1["steering"], "next_landmark:i0")
        self.assertEqual(out1[1], skill_v0.NEG)
        self.assertEqual(out1[-1], skill_v0.NEG)

        # 2. Internet panel after Wi-Fi toggled off (wifi_on='0', bluetooth_on='0'):
        #    active subgoal switches to bluetooth; Internet panel is foreign -> back promoted (5e7)
        state["wifi_on"] = "0"
        f_inet, m_inet = _make_toggle_forest([{"text": "Wi-Fi", "checked": False}])
        n_inet, c_inet = _nodes_and_cands(m_inet)
        sc_inet = [-1.0, -5.0, -5.0, -2.0, -5.0, -5.0, skill_v0.NEG]
        out2, dec2 = p5.skill_hook(goal, {"candidates": c_inet}, list(sc_inet), n_inet, ForestCtx(f_inet), "o2", app="com.android.settings", probe_factory=factory)
        self.assertEqual(dec2["target"], "bluetooth")
        self.assertEqual(dec2["screen"], "foreign")
        self.assertEqual(dec2["steering"], "recover:system_actions")
        self.assertEqual(out2[0], skill_v0.NEG)
        self.assertEqual(out2[3], skill_v0.BACK_PROMOTE_SCORE)  # back promoted above 1e6 low_confidence gate
        self.assertLess(skill_v0.BACK_PROMOTE_SCORE, 1e8)       # below open_app tier

        # 3. Settings home while wifi_on='0', bluetooth_on='0': steers to Connected devices (i1)
        out3, dec3 = p5.skill_hook(goal, {"candidates": c_home}, list(sc), n_home, ForestCtx(f_home), "o3", app="com.android.settings", probe_factory=factory)
        self.assertEqual(dec3["target"], "bluetooth")
        self.assertEqual(dec3["steering"], "next_landmark:i1")
        self.assertEqual(out3[0], skill_v0.NEG)

        # 4. Bluetooth panel after Bluetooth enabled (wifi_on='0', bluetooth_on='1'): finish promoted!
        state["bluetooth_on"] = "1"
        f_bt, m_bt = _make_toggle_forest([{"text": "Use Bluetooth", "checked": True}])
        n_bt, c_bt = _nodes_and_cands(m_bt)
        out4, dec4 = p5.skill_hook(goal, {"candidates": c_bt}, list(sc_inet), n_bt, ForestCtx(f_bt), "o4", app="com.android.settings", probe_factory=factory)
        self.assertEqual(dec4["target"], "bluetooth")
        self.assertEqual(dec4["probe"], "holds")
        self.assertEqual(out4[0], skill_v0.NEG)
        self.assertEqual(out4[-1], skill_v0.FINISH_PROMOTE_SCORE)

    def test_fallback_when_subgoal_lacks_probe_or_non_toggle_remainder(self):
        # Mixed goal: once Wi-Fi is on, skill_v0 falls back instead of prematurely finishing
        f_wifi, m_wifi = _make_toggle_forest([{"text": "Wi-Fi", "checked": True}])
        n_wifi, c_wifi = _nodes_and_cands(m_wifi)
        sc = [-1.0, -5.0, -5.0, -2.0, -5.0, -5.0, skill_v0.NEG]
        factory_on = lambda fc, rows: p5.make_toggle_probe(fc, rows, read_setting=lambda k: "1", require_setting=True)
        out, dec = p5.skill_hook("Turn on Wifi, then open the Clock app", {"candidates": c_wifi}, list(sc), n_wifi, ForestCtx(f_wifi), "o1", app="com.android.settings", probe_factory=factory_on)
        self.assertEqual(dec["status"], "inactive")
        self.assertTrue(dec.get("fallback_to_non_toggle"))
        self.assertEqual(out, sc)

        # Unprobable subgoal (nfc) after wifi completed -> falls back cleanly instead of deadlocking
        f_wifi_off, m_wifi_off = _make_toggle_forest([{"text": "Wi-Fi", "checked": False}])
        n_wifi_off, c_wifi_off = _nodes_and_cands(m_wifi_off)
        factory_comp = lambda fc, rows: p5.make_toggle_probe(fc, rows, read_setting=lambda k: "0", require_setting=True)
        out2, dec2 = p5.skill_hook("Turn off WiFi and turn on NFC", {"candidates": c_wifi_off}, list(sc), n_wifi_off, ForestCtx(f_wifi_off), "o2", app="com.android.settings", probe_factory=factory_comp)
        self.assertEqual(dec2["status"], "inactive")
        self.assertTrue(dec2.get("fallback_to_non_toggle"))
        self.assertEqual(out2, sc)

        # Foreign screen with no system recovery candidates -> abstains rather than deadlocking
        c_no_rec = [dict(kind="node", ref="i0"), dict(kind="finish", id="finish")]
        out3, dec3 = p5.skill_hook("Turn bluetooth on.", {"candidates": c_no_rec}, [-1.0, skill_v0.NEG], n_wifi, ForestCtx(f_wifi), "o3", app="com.android.settings", probe_factory=factory_comp)
        self.assertEqual(dec3["steering"], "abstain:foreign_no_recovery")
        self.assertEqual(out3[0], -1.0)

    def test_p5_and_p6_rank_scope_p4_guard_for_composite_goal(self):
        goal = "Turn off WiFi, then enable bluetooth"
        forest, meta = _make_toggle_forest([
            {"text": "Wi-Fi", "checked": True},
            {"text": "Bluetooth", "checked": False},
        ])
        nodes_info, cands = _nodes_and_cands(meta)
        els = [_FakeElem(rn, b, nodes_info[ref]["node_text"]) for ref, rn, b, _ in meta]

        agent = p6.HopaAWAgentP6.__new__(p6.HopaAWAgentP6)
        agent.max_steps = 15
        agent.app = "settings"
        agent.allow_commit = True
        agent.setting_reader = lambda k: {"wifi_on": "1", "bluetooth_on": "0"}[k]
        agent.tracker = v1.Tracker()
        agent.state = p6.p5.p4.PolicyState()
        agent.rank_log = []
        agent.used = set()
        agent.unsupported = []
        agent.scorer = types.SimpleNamespace(last={})
        agent.dev = types.SimpleNamespace(
            els=els,
            prior=[],
            sigs=["S0"],
            last_tap="",
            last_obs_complete=True,
            empty_retries=[{"fg_match": True}],
            CAND_MODE="raw",
            last_forest=forest,
            foreground=lambda: "com.android.settings",
        )

        orig_parse = aw_policy_p4.parse_goal
        with mock.patch.dict(os.environ, {"HOPA_SKILLS_V1": "1"}), \
             mock.patch("aw_agent_p3_fix1.build_inputs", return_value=("g", "h", "s")), \
             mock.patch("shared_policy.step_view", return_value={"rows": ["r0", "r1"] + ["f"] * 7, "scored": [0, 1]}):
            agent._score_with_timeout = lambda g, h, s, rows: [-1.0, -2.0] + [-5.0] * 7
            scores = agent._rank({"goal": goal, "step": 1, "candidates": cands})

        # aw_policy_p4.parse_goal must be restored after _rank
        self.assertIs(aw_policy_p4.parse_goal, orig_parse)
        # Wi-Fi (index 0) was NOT blocked by p4 multiple_intents; Bluetooth (index 1) was vetoed
        self.assertEqual(scores[0], -1.0)
        self.assertEqual(scores[1], p6.NEG)
        self.assertEqual(agent.state.coverage[-1]["p4"]["target"], "wifi")
        self.assertEqual(agent.state.coverage[-1]["skill_v0"]["target"], "wifi")
        self.assertIn("skill_v0", agent.state.coverage[-1]["skill_v1"]["status"])

        # Now test P6 passing toggle_status='non_toggle' to v1_hook when skill_v0 falls back
        forest_off, meta_off = _make_toggle_forest([
            {"text": "Wi-Fi", "checked": False},
            {"text": "Bluetooth", "checked": False},
        ])
        nodes_off, cands_off = _nodes_and_cands(meta_off)
        agent.dev.els = [_FakeElem(rn, b, nodes_off[ref]["node_text"]) for ref, rn, b, _ in meta_off]
        agent.dev.last_forest = forest_off
        agent.setting_reader = lambda k: "0"
        agent.state = p6.p5.p4.PolicyState()
        agent.rank_log = []
        with mock.patch.dict(os.environ, {"HOPA_SKILLS_V1": "1"}), \
             mock.patch("aw_agent_p3_fix1.build_inputs", return_value=("g", "h", "s")), \
             mock.patch("shared_policy.step_view", return_value={"rows": ["r0", "r1"] + ["f"] * 7, "scored": [0, 1]}):
            agent._score_with_timeout = lambda g, h, s, rows: [-1.0, -2.0] + [-5.0] * 7
            agent._rank({"goal": "Turn off WiFi and turn on NFC", "step": 1, "candidates": cands_off})
        self.assertTrue(agent.state.coverage[-1]["skill_v0"].get("fallback_to_non_toggle"))
        self.assertIn("overrides", agent.state.coverage[-1]["skill_v1"])
        self.assertEqual(agent.state.coverage[-1]["skill_v1"]["dialog"]["status"], "no_dialog")

    def test_foreign_back_promote_guards_settings_home_and_repeats(self):
        goal = "Turn off WiFi, then enable bluetooth"
        factory = lambda fc, rows: p5.make_toggle_probe(
            fc, rows, read_setting=lambda k: {"wifi_on": "0", "bluetooth_on": "0"}[k], require_setting=True
        )
        # Settings home (scrolled past Connected devices, showing Search settings) -> NEVER promote back
        f_home_scrolled, m_home_scrolled = _make_toggle_forest([
            {"text": "Search settings", "rid": "com.android.settings:id/search_action_bar"},
            {"text": "Battery"},
        ])
        n_hs, c_hs = _nodes_and_cands(m_home_scrolled)
        sc_hs = [-3.0, -3.5, -5.0, -5.0, -4.0, -5.0, -5.0, skill_v0.NEG]
        out_hs, dec_hs = p5.skill_hook(goal, {"candidates": c_hs}, list(sc_hs), n_hs, ForestCtx(f_home_scrolled), "o_hs", app="com.android.settings", probe_factory=factory)
        self.assertEqual(dec_hs["screen"], "foreign")
        self.assertIsNone(dec_hs.get("promote"))
        self.assertEqual(out_hs[4], -4.0)  # back NOT promoted on Settings home

        # Repeated / stuck back in HopaAWAgentP5._rank -> back promotion suppressed
        f_sub, m_sub = _make_toggle_forest([{"text": "Wi-Fi", "checked": False}])
        n_sub, c_sub = _nodes_and_cands(m_sub)
        els = [_FakeElem(rn, b, n_sub[ref]["node_text"]) for ref, rn, b, _ in m_sub]
        agent = p6.HopaAWAgentP6.__new__(p6.HopaAWAgentP6)
        agent.max_steps = 15
        agent.app = "settings"
        agent.allow_commit = True
        agent.setting_reader = lambda k: {"wifi_on": "0", "bluetooth_on": "0"}[k]
        agent.tracker = v1.Tracker()
        agent.state = p6.p5.p4.PolicyState()
        agent.rank_log = []
        agent.used = set()
        agent.unsupported = []
        agent.scorer = types.SimpleNamespace(last={})
        agent.dev = types.SimpleNamespace(
            els=els,
            prior=[{"action_type": "navigate_back"}],
            sigs=["S1", "S1"],  # last back did not change screen signature
            last_tap="",
            last_obs_complete=True,
            empty_retries=[{"fg_match": True}],
            CAND_MODE="raw",
            last_forest=f_sub,
            foreground=lambda: "com.android.settings",
        )
        with mock.patch("aw_agent_p3_fix1.build_inputs", return_value=("g", "h", "s")), \
             mock.patch("shared_policy.step_view", return_value={"rows": ["r0"] + ["f"] * 7, "scored": [0]}):
            agent._score_with_timeout = lambda g, h, s, rows: [-1.0] + [-5.0] * 7
            scores_stuck = agent._rank({"goal": goal, "step": 2, "candidates": c_sub})
        self.assertIsNone(agent.state.coverage[-1]["skill_v0"].get("promote"))
        self.assertEqual(scores_stuck[3], -5.0)

        # Fresh sig change on sub-screen with <3 backs -> back IS promoted to 5e7
        agent.dev.sigs = ["S1", "S2"]
        agent.state = p6.p5.p4.PolicyState()
        agent.rank_log = []
        with mock.patch("aw_agent_p3_fix1.build_inputs", return_value=("g", "h", "s")), \
             mock.patch("shared_policy.step_view", return_value={"rows": ["r0"] + ["f"] * 7, "scored": [0]}):
            agent._score_with_timeout = lambda g, h, s, rows: [-1.0] + [-5.0] * 7
            scores_ok = agent._rank({"goal": goal, "step": 2, "candidates": c_sub})
        self.assertEqual(scores_ok[3], skill_v0.BACK_PROMOTE_SCORE)


class DeleteTargetAndKeyboardGuardTests(unittest.TestCase):
    def test_named_target_dots_files_and_following(self):
        self.assertEqual(v1.named_target("Delete the note in Markor named bold_king_edited.md."), "bold_king_edited.md")
        self.assertEqual(v1.named_target("Delete the note named my.note.v2.txt in Markor."), "my.note.v2.txt")
        self.assertEqual(
            v1.named_target(
                "Delete the file 2023_05_01_note.md from the Android filesystem located in the Downloads folder within the sdk_gphone_x86_64 storage area."
            ),
            "2023_05_01_note.md",
        )
        self.assertEqual(v1.named_target("Delete the following expenses from pro expense: Coffee."), "Coffee")
        self.assertEqual(v1.named_target("Delete the following recipes from Broccoli app: Recipe 1, Recipe 2."), "Recipe 1, Recipe 2")
        self.assertIsNone(v1.named_target("Delete the file from Downloads"))
        self.assertIsNone(v1.named_target("Delete all my notes in Markor."))
        # Existing cases remain green
        self.assertEqual(v1.named_target("Delete the note named Budget."), "Budget")
        self.assertEqual(v1.named_target('Delete the file "report.txt" from Files'), "report.txt")
        self.assertIsNone(v1.named_target("Delete the newest note in Markor"))

    def test_keyboard_delete_key_vetoed_on_delete_goals(self):
        goal = "Delete the note in Markor named bold_king_edited.md."
        cands = [
            {"kind": "node", "ref": "i0"},
            {"kind": "node", "ref": "i1"},
            {"kind": "node", "ref": "i2"},
            {"kind": "back", "id": "back"},
            {"kind": "finish", "id": "finish"},
        ]
        rows = [
            {"text": "Note content | content_editor", "ref": "i0", "cls": "EditText", "rid": "net.gsantner.markor:id/document__fragment__edit__content"},
            {"text": "Delete | key_pos_del", "ref": "i1", "cls": "FrameLayout", "rid": "com.google.android.inputmethod.latin:id/key_pos_del", "pkg": "com.google.android.inputmethod.latin"},
            {"text": "Save | action_save", "ref": "i2", "cls": "ActionMenuItemView", "rid": "net.gsantner.markor:id/action_save"},
        ]
        dec = v1.decide_v1(goal, cands, rows, [], v1.Tracker(), "SIG")
        self.assertIn(1, dec["overrides"])
        self.assertNotIn(0, dec["overrides"])
        self.assertNotIn(2, dec["overrides"])

        # Through v1_hook: backspace key is vetoed before node_low_confidence checks
        sc = [-5.0, -0.5, -5.1, -4.0, v1.NEG]
        out, rec = hook.v1_hook(goal, {"candidates": cands}, list(sc), rows, None, v1.Tracker(), "SIG", 0, env={"HOPA_SKILLS_V1": "1"})
        self.assertEqual(out[1], v1.NEG)
        self.assertTrue(hook._node_low_confidence(out, cands))

        # Toolbar Delete and confirm dialog Delete are NOT vetoed
        toolbar_rows = [
            {"text": "Search | search_src_text", "ref": "i0", "cls": "EditText"},
            {"text": "Delete | action_delete", "ref": "i1", "cls": "ActionMenuItemView", "rid": "net.gsantner.markor:id/action_delete"},
            {"text": "Notes", "ref": "i2", "cls": "TextView"},
        ]
        dec_tb = v1.decide_v1(goal, cands, toolbar_rows, [], v1.Tracker(), "SIG")
        self.assertNotIn(1, dec_tb["overrides"])

        dlg_rows = [
            {"text": "Note", "ref": "i0", "cls": "EditText"},
            {"text": "Delete", "ref": "i1", "cls": "Button", "rid": "android:id/button1"},
            {"text": "Cancel", "ref": "i2", "cls": "Button", "rid": "android:id/button2"},
        ]
        dec_dlg = v1.decide_v1(goal, cands, dlg_rows, ["Delete bold_king_edited.md?"], v1.Tracker(), "SIG")
        self.assertNotIn(1, dec_dlg["overrides"])
        self.assertIn(2, dec_dlg["overrides"])  # Cancel vetoed by dialog_policy

        # Non-delete goal does NOT trigger delete-goal keyboard veto
        dec_create = v1.decide_v1("Create a note in Markor named foo.md", cands, rows, [], v1.Tracker(), "SIG")
        self.assertNotIn(1, dec_create["overrides"])

    def test_v1_hook_enriches_ime_metadata_from_forest_ctx(self):
        # Even when row lacks rid/pkg/key_pos_del text, IME window_type=2 + view_id_resource_name
        # in ForestCtx lets v1_hook identify and veto the keyboard Delete key.
        forest = fp.AndroidAccessibilityForest()
        w_app = forest.windows.add()
        w_app.id = 1
        w_app.window_type = 1
        n0 = w_app.tree.nodes.add()
        n0.unique_id = 10
        n0.window_id = 1
        n0.class_name = "android.widget.EditText"
        n0.package_name = "net.gsantner.markor"
        n0.is_visible_to_user = True

        w_ime = forest.windows.add()
        w_ime.id = 2
        w_ime.window_type = 2  # TYPE_INPUT_METHOD
        n1 = w_ime.tree.nodes.add()
        n1.unique_id = 20
        n1.window_id = 2
        n1.class_name = "android.widget.FrameLayout"
        n1.package_name = "com.google.android.inputmethod.latin"
        n1.view_id_resource_name = "com.google.android.inputmethod.latin:id/key_pos_del"
        n1.content_description = "Delete"
        n1.is_visible_to_user = True
        n1.is_clickable = True

        fc = ForestCtx(forest)
        rows = [
            {"text": "Body", "ref": "i0", "cls": "EditText", "uid": 10},
            {"text": "Delete", "ref": "i1", "cls": "FrameLayout", "uid": 20},
        ]
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish", "id": "finish"}]
        out, _ = hook.v1_hook(
            "Delete the note in Markor named bold_king_edited.md.",
            {"candidates": cands},
            [-4.0, -0.5, v1.NEG],
            rows,
            fc,
            v1.Tracker(),
            "SIG",
            0,
            env={"HOPA_SKILLS_V1": "1"},
        )
        self.assertEqual(out[1], v1.NEG)


if __name__ == "__main__":
    unittest.main()
