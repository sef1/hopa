"""Offline unit tests for Phase 1 policy, guard, and fallback routing changes."""
from __future__ import annotations

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import aw_agent_mai_fallback as amf
import aw_policy_p3 as p3
import form_guard
import skill_v1
from mai_ui_client import MaiUiCompletion
from mai_ui_fallback import (
    MaiUiConfig,
    MaiUiFallbackController,
    find_prohibited_commit_hit,
    select_type_target_ref,
)


class _BBox:
    def __init__(self, x_min, y_min, x_max, y_max):
        self.x_min = x_min
        self.y_min = y_min
        self.x_max = x_max
        self.y_max = y_max

    @property
    def center(self):
        return ((self.x_min + self.x_max) // 2, (self.y_min + self.y_max) // 2)


class _Elem:
    def __init__(
        self,
        text=None,
        desc=None,
        hint=None,
        rid=None,
        cls="android.widget.TextView",
        bbox=None,
        editable=False,
        focused=False,
        visible=True,
        enabled=True,
        clickable=True,
        scrollable=False,
        checked=False,
    ):
        self.text = text
        self.content_description = desc
        self.hint_text = hint
        self.tooltip = None
        self.resource_id = rid
        self.class_name = cls
        self.bbox_pixels = _BBox(*bbox) if bbox is not None else None
        self.is_editable = editable
        self.is_focused = focused
        self.is_visible = visible
        self.is_enabled = enabled
        self.is_clickable = clickable
        self.is_long_clickable = False
        self.is_scrollable = scrollable
        self.is_checked = checked
        self.package_name = "com.example.app"
        self.metadata = {"rec": [text or desc or "", "", cls.split(".")[-1], list(bbox) if bbox else [0, 0, 10, 10], 0, 0, rid or ""]}


class _StubVlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, images_b64, max_tokens=384, temperature=0.0, top_p=0.8, top_k=20):
        self.calls.append((messages, images_b64))
        txt = self.replies.pop(0) if self.replies else '<tool_call>{"name":"mobile_use","arguments":{"action":"terminate","status":"success"}}</tool_call>'
        return MaiUiCompletion(text=txt)


class _StubParamExtractor:
    def __init__(self, slots=None):
        self.slots = dict(slots or {})
        self.calls = 0

    def reset(self):
        pass

    def ensure_goal_values(self, goal, **kw):
        self.calls += 1
        return dict(self.slots)

    def map_fields(self, goal, labels, used, **kw):
        self.calls += 1
        return dict(self.slots)

    def pending_values(self, goal, used, **kw):
        used_set = set(used or ())
        return [v for v in self.slots.values() if v not in used_set]


def _make_stub_agent(els, goal, sigs, prior=None, vlm_replies=None, rank_fn=None, param_slots=None, used=None):
    """Build a HopaAWAgentWithMaiFallback instance wired purely with offline fakes."""
    agent = amf.HopaAWAgentWithMaiFallback.__new__(amf.HopaAWAgentWithMaiFallback)
    agent.bin = "unused"
    agent.max_steps = 15
    agent.scorer = None
    agent.mai_config = MaiUiConfig(confidence_threshold=0.30, min_margin=0.10)
    agent.telemetry_logger = None
    agent.vlm_only = False
    agent.vlm_client = _StubVlm(vlm_replies or [])
    agent.vlm_controller = MaiUiFallbackController(agent.vlm_client, config=agent.mai_config)
    agent.param_extractor = _StubParamExtractor(param_slots) if param_slots is not None else None
    agent._extracted_params = None
    agent.allow_commit = True
    agent._current_run_id = "test-run"
    agent.state = p3.PolicyState()
    agent.state.allow_stuck_finish = False
    agent.tracker = skill_v1.Tracker()
    agent.rank_log = []
    agent.used = set(used or ())
    agent.unsupported = []
    agent.app = "example"

    dev = types.SimpleNamespace()
    dev.els = els
    dev.sigs = list(sigs)
    dev.prior = list(prior or [])
    dev.last_tap = ""
    dev.screen = (1080, 2400)
    dev.last_pixels = None
    dev._last_png_bytes = b"\x89PNG\r\n\x1a\n"
    dev.screenshot = lambda: b"\x89PNG\r\n\x1a\n"
    dev.foreground = lambda: "com.example.app"
    dev.CAND_MODE = "raw"
    agent.dev = dev

    if rank_fn is not None:
        agent._rank = rank_fn
    return agent


class Phase1PolicyTests(unittest.TestCase):
    def test_max_scrolls_raised_to_10(self):
        self.assertEqual(skill_v1.MAX_SCROLLS, 10)
        cands = [
            {"kind": "node", "ref": "i0"},
            {"kind": "scroll", "id": "scroll:up"},
            {"kind": "scroll", "id": "scroll:down"},
            {"kind": "back", "id": "back"},
            {"kind": "finish", "id": "finish"},
        ]
        rows = [{"text": "Unrelated", "ref": "i0"}]
        d9 = skill_v1.decide_v1("Set display brightness", cands, rows, [], skill_v1.Tracker(), "S", scrolls_used=9)
        self.assertEqual(d9["scroll"]["status"], "promote_scroll_down")
        self.assertIsNotNone(d9["promote"])
        d10 = skill_v1.decide_v1("Set display brightness", cands, rows, [], skill_v1.Tracker(), "S", scrolls_used=10)
        self.assertEqual(d10["scroll"]["status"], "cap_reached")
        self.assertIsNone(d10["promote"])

    def test_policy_p3_stuck_respects_allow_stuck_finish_and_commit_priority(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]
        nodes = {"i0": {"node_text": "Start", "scrollable": False, "tap_ok": True}}
        ranker = lambda cs: {"node": [2.0], "fixed": [p3.NEG] * 7}

        # Default PolicyState forces finish=1e9 on stuck.
        st_default = p3.PolicyState()
        st_default.sigs = ["S1", "S1", "S1"]
        sc_default = p3.rank_scores({"candidates": cands, "step": 3}, st_default, nodes, ranker, 15, "clock")
        self.assertEqual(sc_default[1], 1e9)
        self.assertEqual(st_default.coverage[-1]["stop"], "no_change")

        # When allow_stuck_finish=False, stuck is flagged but ranker still runs.
        st_vlm = p3.PolicyState()
        st_vlm.allow_stuck_finish = False
        st_vlm.sigs = ["S1", "S1", "S1"]
        sc_vlm = p3.rank_scores({"candidates": cands, "step": 3}, st_vlm, nodes, ranker, 15, "clock")
        self.assertEqual(sc_vlm[0], 2.0)
        self.assertEqual(sc_vlm[1], p3.NEG)
        self.assertTrue(st_vlm.coverage[-1]["stuck"])
        self.assertNotIn("stop", st_vlm.coverage[-1])

        # Valid COMMIT wins when the commit tap changed the screen signature, even if
        # prior screens were identical and allow_stuck_finish=False.
        st_commit = p3.PolicyState()
        st_commit.allow_stuck_finish = False
        st_commit.sigs = ["S1", "S1", "S2"]
        st_commit.typed_any = True
        st_commit.last_action_kind = "tap"
        st_commit.last_tap_label = "Save"
        sc_commit = p3.rank_scores({"candidates": cands, "step": 3}, st_commit, nodes, ranker, 15, "contacts")
        self.assertEqual(sc_commit[1], 1e9)
        self.assertEqual(st_commit.coverage[-1]["stop"], "commit")
        self.assertIsNone(st_commit.last_max_node_score)

        # No-op COMMIT tap (sigs[-1] == sigs[-2]) must suppress commit=1e9.
        st_noop = p3.PolicyState()
        st_noop.allow_stuck_finish = False
        st_noop.sigs = ["S1", "S1", "S1"]
        st_noop.typed_any = True
        st_noop.last_action_kind = "tap"
        st_noop.last_tap_label = "Save"
        sc_noop = p3.rank_scores({"candidates": cands, "step": 3}, st_noop, nodes, ranker, 15, "contacts")
        self.assertEqual(sc_noop[0], 2.0)
        self.assertEqual(sc_noop[1], p3.NEG)
        self.assertTrue(st_noop.coverage[-1]["stuck"])
        self.assertNotEqual(st_noop.coverage[-1].get("stop"), "commit")

    def test_commit_suppressed_when_tap_was_ood(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]
        ranker = lambda cs: {"node": [2.0], "fixed": [p3.NEG] * 7}
        nodes = {"i0": {"node_text": "Done", "scrollable": False, "tap_ok": True}}

        def st_commit_tap(last_score):
            st = p3.PolicyState()
            st.sigs = ["S1", "S2"]
            st.typed_any = True
            st.last_action_kind = "tap"
            st.last_tap_label = "Save"
            st.last_max_node_score = last_score
            return st

        # In-distribution tap -> commit fires finish=1e9.
        st = st_commit_tap(-5.0)
        sc = p3.rank_scores({"candidates": cands, "step": 3}, st, nodes, ranker, 15, "contacts")
        self.assertEqual(sc[1], 1e9)
        self.assertEqual(st.coverage[-1]["stop"], "commit")
        self.assertIsNone(st.last_max_node_score)

        # OOD tap (top raw logit below the floor) -> commit suppressed, ranker runs.
        st2 = st_commit_tap(-16.17)
        sc2 = p3.rank_scores({"candidates": cands, "step": 3}, st2, nodes, ranker, 15, "contacts")
        self.assertEqual(sc2[0], 2.0)                     # ranker's node score, not finish
        self.assertNotEqual(st2.coverage[-1].get("stop"), "commit")

    def test_two_step_rank_scores_propagates_max_score_same_sig_suppresses_and_search_list_passes(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        # 1. Step 1 OOD score (-16.5) propagates to st.last_max_node_score -> suppresses step 2 commit.
        st_ood = p3.PolicyState()
        st_ood.sigs = ["S1"]
        st_ood.typed_any = True
        nodes_save = {"i0": {"node_text": "Save", "scrollable": False, "tap_ok": True}}
        p3.rank_scores({"candidates": cands, "step": 2}, st_ood, nodes_save, lambda cs: {"node": [-16.5], "fixed": [p3.NEG] * 7}, 15, "markor")
        self.assertEqual(st_ood.last_max_node_score, -16.5)

        st_ood.sigs.append("S2")
        st_ood.last_action_kind = "tap"
        st_ood.last_tap_label = "Save"
        sc_ood_2 = p3.rank_scores({"candidates": cands, "step": 3}, st_ood, nodes_save, lambda cs: {"node": [1.5], "fixed": [p3.NEG] * 7}, 15, "markor")
        self.assertEqual(sc_ood_2[0], 1.5)
        self.assertNotEqual(st_ood.coverage[-1].get("stop"), "commit")

        # 2. Step 1 in-distribution score (-2.0) propagates -> same-sig Save tap is suppressed.
        st_same = p3.PolicyState()
        st_same.sigs = ["S1"]
        st_same.typed_any = True
        p3.rank_scores({"candidates": cands, "step": 2}, st_same, nodes_save, lambda cs: {"node": [-2.0], "fixed": [p3.NEG] * 7}, 15, "markor")
        self.assertEqual(st_same.last_max_node_score, -2.0)

        st_same.sigs.append("S1")  # unchanged sig: Save button had no effect (e.g. in-place editor/subdialog)
        st_same.last_action_kind = "tap"
        st_same.last_tap_label = "Save"
        sc_same_2 = p3.rank_scores({"candidates": cands, "step": 3}, st_same, nodes_save, lambda cs: {"node": [1.5], "fixed": [p3.NEG] * 7}, 15, "markor")
        self.assertEqual(sc_same_2[0], 1.5)
        self.assertNotEqual(st_same.coverage[-1].get("stop"), "commit")

        # 3. Step 1 in-distribution score (-2.0) + changed sig onto list with Search EditText -> commit=1e9 passes!
        st_list = p3.PolicyState()
        st_list.sigs = ["S1"]
        st_list.typed_any = True
        p3.rank_scores({"candidates": cands, "step": 2}, st_list, nodes_save, lambda cs: {"node": [-2.0], "fixed": [p3.NEG] * 7}, 15, "markor")
        self.assertEqual(st_list.last_max_node_score, -2.0)

        st_list.sigs.append("S_LIST")
        st_list.last_action_kind = "tap"
        st_list.last_tap_label = "Save"
        nodes_search_list = {"i0": {"node_text": "Search notes", "scrollable": False, "tap_ok": True, "editable": True}}
        sc_list_2 = p3.rank_scores({"candidates": cands, "step": 3}, st_list, nodes_search_list, lambda cs: {"node": [1.5], "fixed": [p3.NEG] * 7}, 15, "markor")
        self.assertEqual(sc_list_2[1], 1e9)
        self.assertEqual(st_list.coverage[-1]["stop"], "commit")
        self.assertIsNone(st_list.last_max_node_score)

    def test_early_non_ranker_tiers_clear_last_max_node_score(self):
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "open_app", "id": "open_app"}, {"kind": "finish", "id": "finish"}]
        nodes = {"i0": {"node_text": "Item", "scrollable": False, "tap_ok": True}}
        ranker = lambda cs: {"node": [1.0], "fixed": [p3.NEG] * 7}

        # obs_invalid, cap, stuck finish, open_app, empty_tree (relaunch + finish) all clear last_max_node_score.
        cases = [
            dict(step=2, sigs=["S1", "S2"], obs_invalid=True, n_elements=1, app_goal="markor"),
            dict(step=14, sigs=["S1", "S2"], obs_invalid=False, n_elements=1, app_goal="markor"),
            dict(step=3, sigs=["S1", "S1", "S1"], obs_invalid=False, n_elements=1, app_goal="markor"),
            dict(step=0, sigs=["S0"], obs_invalid=False, n_elements=1, app_goal="markor"),
            dict(step=2, sigs=["S1", "S2"], obs_invalid=False, n_elements=0, app_goal="markor"),
            dict(step=2, sigs=["S1", "S2"], obs_invalid=False, n_elements=0, app_goal=None),
        ]
        for kw in cases:
            st = p3.PolicyState()
            st.sigs = list(kw["sigs"])
            st.last_max_node_score = -16.5
            p3.rank_scores(
                {"candidates": cands, "step": kw["step"]},
                st,
                nodes,
                ranker,
                15,
                kw["app_goal"],
                n_elements=kw["n_elements"],
                obs_invalid=kw["obs_invalid"],
            )
            self.assertIsNone(st.last_max_node_score, msg=f"failed to clear for {kw}")

    def test_timed_rank_routes_stuck_confident_wrong_to_vlm(self):
        els = [_Elem(text="Stopwatch", bbox=[10, 10, 200, 100])]
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        def confident_wrong_rank(req):
            agent.state.coverage.append({"step": req["step"], "stuck": True})
            agent.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v1": {}})
            return [5.0, p3.NEG]  # confident wrong node, finish not forced

        agent = _make_stub_agent(els, "Run the stopwatch.", ["S1", "S1", "S1"], rank_fn=confident_wrong_rank)
        res = agent._timed_rank({"goal": "Run the stopwatch.", "step": 3, "candidates": cands})
        self.assertEqual(res, {"fallback": True, "fallback_reason": "unresolved_action"})

    def test_timed_rank_preserves_valid_finishes_over_stuck(self):
        els = [_Elem(text="Wi-Fi", bbox=[10, 10, 200, 100])]
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        # 1) skill_v0 holds (finish=5e8)
        def v0_rank(req):
            agent.state.coverage.append({"step": req["step"], "stuck": True})
            agent.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v1": {}, "skill_v0": {"promote": {"index": 1}}})
            return [p3.NEG, skill_v1.FINISH_PROMOTE]

        agent = _make_stub_agent(els, "Turn wifi off.", ["S1", "S1", "S1"], rank_fn=v0_rank)
        res_v0 = agent._timed_rank({"goal": "Turn wifi off.", "step": 3, "candidates": cands})
        self.assertEqual(res_v0[1], skill_v1.FINISH_PROMOTE)

        # 2) COMMIT stop preserved
        def commit_rank(req):
            agent.state.coverage.append({"step": req["step"], "stop": "commit"})
            agent.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v1": {}})
            return [p3.NEG, 1e9]

        agent._rank = commit_rank
        res_commit = agent._timed_rank({"goal": "Create a note", "step": 3, "candidates": cands})
        self.assertEqual(res_commit[1], 1e9)

        # 3) delete_verify holds on stuck -> finishes cleanly
        def del_rank(req):
            agent.state.coverage.append({"step": req["step"], "stuck": True})
            agent.rank_log.append({"step": req["step"], "form_guard": {}, "skill_v1": {"delete_probe": {"state": "holds"}}})
            return [2.0, p3.NEG]

        agent._rank = del_rank
        res_del = agent._timed_rank({"goal": "Delete the note named foo.md", "step": 3, "candidates": cands})
        self.assertEqual(res_del[1], skill_v1.FINISH_PROMOTE)

    def test_delete_goal_skips_param_extractor_form_guard_and_text(self):
        goal = "Delete the note named 2023_05_01_note.md in Markor"
        editor = _Elem(hint="Body", cls="android.widget.EditText", bbox=[0, 100, 1080, 1000], editable=True)
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}]

        # form_guard must stay inactive and never fill the EditText with the filename.
        self.assertFalse(form_guard.pending_fields(goal, [editor], set()))
        fg = form_guard.decide(goal, cands, {"i0": editor}, [editor], set(), scores=[1.0, p3.NEG])
        self.assertEqual(fg["status"], "inactive")
        self.assertEqual(fg["promote"], {})

        # Agent skips ParamExtractor and _text returns None.
        agent = _make_stub_agent([editor], goal, ["S1"], param_slots={"filename": "2023_05_01_note.md"})
        agent._prepare_param_slots({"goal": goal, "step": 1, "candidates": cands})
        self.assertEqual(agent.param_extractor.calls, 0)
        self.assertIsNone(agent._extracted_params)
        self.assertIsNone(agent._text(goal, "i0"))

    def test_prohibited_commit_verbs_parser(self):
        self.assertEqual(skill_v1.prohibited_commit_verbs("Create a new contact. Do NOT hit save."), {"save"})
        self.assertEqual(skill_v1.prohibited_commit_verbs("Create a timer with 16 hours, 35 minutes. Do not start the timer."), {"start"})
        self.assertEqual(skill_v1.prohibited_commit_verbs("Fill form. Don't submit or save it."), {"submit", "save"})
        self.assertEqual(skill_v1.prohibited_commit_verbs("Turn on Do Not Disturb."), set())
        self.assertEqual(skill_v1.prohibited_commit_verbs("Turn on Do Not Disturb. Start the stopwatch."), set())
        self.assertTrue(skill_v1.matches_prohibited_commit("Save", {"save"}))
        self.assertTrue(skill_v1.matches_prohibited_commit("Start timer", {"start"}))
        self.assertFalse(skill_v1.matches_prohibited_commit("Discard", {"save"}))
        self.assertFalse(skill_v1.matches_prohibited_commit("Do not save", {"save"}))

    def test_negative_commit_guard_in_skill_v1_and_form_guard(self):
        goal = "Create a new contact for Hugo Pereira. Their number is +13920741751. Do NOT hit save."
        first = _Elem(hint="First name", cls="android.widget.EditText", bbox=[0, 100, 500, 200], editable=True)
        last = _Elem(hint="Last name", cls="android.widget.EditText", bbox=[0, 220, 500, 320], editable=True)
        phone = _Elem(hint="Phone", cls="android.widget.EditText", bbox=[0, 340, 500, 440], editable=True)
        start_edit = _Elem(hint="Start date", cls="android.widget.EditText", bbox=[0, 460, 500, 560], editable=True)
        save_btn = _Elem(text="Save", cls="android.widget.Button", bbox=[800, 50, 1050, 150], editable=False)

        cands = [
            {"kind": "node", "ref": "i0"},
            {"kind": "node", "ref": "i1"},
            {"kind": "node", "ref": "i2"},
            {"kind": "node", "ref": "i3"},
            {"kind": "node", "ref": "i4"},
            {"kind": "finish", "id": "finish"},
        ]
        node_els = {"i0": first, "i1": last, "i2": phone, "i3": start_edit, "i4": save_btn}

        # While fields are unfilled, Save is vetoed and unfilled field is promoted.
        dec_unfilled = form_guard.decide(goal, cands, node_els, [first, last, phone], {"Hugo", "+13920741751"}, scores=[0, 0, 0, 0, 10.0, p3.NEG])
        self.assertIn(4, dec_unfilled["overrides"])
        self.assertEqual(dec_unfilled["promote"], {1: "Pereira"})

        # After all fields are filled, Save is STILL vetoed, finish is NOT vetoed.
        dec_filled = form_guard.decide(goal, cands, node_els, [first, last, phone], {"Hugo", "Pereira", "+13920741751"}, scores=[0, 0, 0, 0, 10.0, p3.NEG])
        self.assertIn(4, dec_filled["overrides"])
        self.assertNotIn(5, dec_filled["overrides"])
        self.assertTrue(dec_filled["prohibited_vetoed"])

        # skill_v1 vetoes Save/Start buttons, never EditText like "Start date".
        rows = [
            {"text": "Start date", "ref": "i3", "cls": "EditText"},
            {"text": "Start", "ref": "i4", "cls": "ImageButton"},
        ]
        c_timer = [{"kind": "node", "ref": "i3"}, {"kind": "node", "ref": "i4"}, {"kind": "finish", "id": "finish"}]
        d_v1 = skill_v1.decide_v1("Create a timer with 16 hours, 35 minutes. Do not start the timer.", c_timer, rows, [], skill_v1.Tracker(), "S")
        self.assertNotIn(0, d_v1["overrides"])
        self.assertIn(1, d_v1["overrides"])

    def test_negative_commit_contacts_draft_finishes_when_filled_and_suppresses_commit(self):
        goal = "Create a new contact for Hugo Pereira. Their number is +13920741751. Do NOT hit save."
        first = _Elem(hint="First name", cls="android.widget.EditText", editable=True, bbox=[0, 100, 500, 200])
        last = _Elem(hint="Last name", cls="android.widget.EditText", editable=True, bbox=[0, 220, 500, 320])
        phone = _Elem(hint="Phone", cls="android.widget.EditText", editable=True, bbox=[0, 340, 500, 440])
        save_btn = _Elem(text="Save", cls="android.widget.Button", editable=False, bbox=[800, 50, 1050, 150])
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "node", "ref": "i2"}, {"kind": "node", "ref": "i3"}, {"kind": "finish", "id": "finish"}]

        used = {"Hugo", "Pereira", "+13920741751"}
        prior = [{"action_type": "input_text", "text": t} for t in ("Hugo", "Pereira", "+13920741751")]

        def mock_rank(req):
            fg = form_guard.decide(req["goal"], req["candidates"], {"i0": first, "i1": last, "i2": phone, "i3": save_btn}, [first, last, phone], used, scores=[0.1, 0.1, 0.1, 9.0, p3.NEG])
            agent.state.coverage.append({"step": req["step"]})
            agent.rank_log.append({"step": req["step"], "form_guard": fg, "skill_v1": {}})
            sc = [0.1, 0.1, 0.1, p3.NEG, p3.NEG]
            return sc

        agent = _make_stub_agent([first, last, phone, save_btn], goal, ["S1", "S2"], prior=prior, rank_fn=mock_rank, used=used)
        agent.state.typed_any = True
        out = agent._timed_rank({"goal": goal, "step": 5, "candidates": cands})
        self.assertFalse(agent.allow_commit)
        self.assertEqual(out[4], skill_v1.FINISH_PROMOTE)

    def test_vlm_blocks_prohibited_save_or_start_click_but_allows_digits(self):
        goal = "Create a timer with 16 hours, 35 minutes. Do not start the timer."
        els = [
            _Elem(text="1", cls="android.widget.Button", bbox=[100, 500, 300, 700]),
            _Elem(desc="Start", cls="android.widget.ImageButton", bbox=[400, 1800, 680, 2100]),
        ]
        # Click on digit "1" at normalized (185, 250) -> px (200, 600) is allowed.
        # Click on "Start" at normalized (500, 812) -> px (540, 1948) is blocked.
        vlm = _StubVlm([
            '<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[185,250]}}</tool_call>',
            '<tool_call>{"name":"mobile_use","arguments":{"action":"click","coordinate":[500,812]}}</tool_call>',
        ])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig())
        r1 = ctrl.decide(
            request_id="r1", goal=goal, step=1,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n", screen_width=1080, screen_height=2400,
            elements=els,
        )
        self.assertFalse(r1["stop"])
        self.assertIsNone(find_prohibited_commit_hit(els, r1["action"]["pixel_coordinate"], {"start"}))

        r2 = ctrl.decide(
            request_id="r1", goal=goal, step=2,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n", screen_width=1080, screen_height=2400,
            elements=els,
        )
        self.assertTrue(r2["stop"])
        self.assertEqual(r2["reason"], "negative_commit_blocked:start")

    def test_auto_target_edit_text_for_vlm_type_without_coordinates(self):
        e0 = _Elem(hint="Recipient", cls="android.widget.EditText", editable=True, focused=False, bbox=[50, 200, 900, 300])
        e1 = _Elem(hint="Message", cls="android.widget.EditText", editable=True, focused=True, bbox=[50, 1800, 900, 1950])

        # Focused EditText wins over multiple EditTexts.
        self.assertEqual(select_type_target_ref([e0, e1]), "i1")

        # Multiple unfocused EditTexts -> fall back to None.
        e1_unfocused = _Elem(hint="Message", cls="android.widget.EditText", editable=True, focused=False, bbox=[50, 1800, 900, 1950])
        self.assertIsNone(select_type_target_ref([e0, e1_unfocused]))

        # Single visible EditText -> auto-targeted even when unfocused.
        e_hidden = _Elem(hint="Hidden", cls="android.widget.EditText", editable=True, visible=False, bbox=[50, 400, 900, 500])
        self.assertEqual(select_type_target_ref([e_hidden, e1_unfocused]), "i1")

        # MaiUiFallbackController.decide populates act["ref"] when elements provided.
        vlm = _StubVlm(['<tool_call>{"name":"mobile_use","arguments":{"action":"type","text":"Hello world"}}</tool_call>'])
        ctrl = MaiUiFallbackController(vlm, config=MaiUiConfig())
        dec = ctrl.decide(
            request_id="r1", goal="Send SMS", step=1,
            screenshot_bytes=b"\x89PNG\r\n\x1a\n", screen_width=1080, screen_height=2400,
            elements=[e0, e1],
        )
        self.assertEqual(dec["action"]["ref"], "i1")

        # AWDeviceWithScreenshot.type resolves ref=None via select_type_target_ref before super().type.
        from unittest import mock

        dev = amf.AWDeviceWithScreenshot.__new__(amf.AWDeviceWithScreenshot)
        dev._pending_vlm_type_coord = None
        seen = []

        def fake_super_type(self_arg, text, ref):
            seen.append((text, ref))

        with mock.patch.object(amf.p6.p5.p4.AWDeviceP4, "type", fake_super_type):
            dev.els = [e0, e1]
            dev.type("Hello!", None)
            dev.els = [e0, e1_unfocused]
            dev.type("Ambiguous", None)
            dev.els = [e_hidden, e1_unfocused]
            dev.type("Single", None)
        self.assertEqual(seen, [("Hello!", "i1"), ("Ambiguous", None), ("Single", "i1")])

    def test_pre_form_search_edit_text_not_promoted_on_calendar_create_goal(self):
        goal = (
            "In Simple Calendar Pro, create a calendar event on 2023-10-15 at 14h "
            "with the title 'Team Sync' and the description 'Quarterly review'. "
            "The event should last for 30 mins."
        )
        search_bar = _Elem(
            hint="Search",
            rid="com.simplemobiletools.calendar.pro:id/top_toolbar_search",
            cls="android.widget.EditText",
            bbox=[100, 100, 900, 180],
            editable=True,
        )
        cal_fab = _Elem(
            desc="New Event",
            rid="com.simplemobiletools.calendar.pro:id/calendar_fab",
            cls="android.widget.ImageButton",
            bbox=[880, 2000, 1020, 2140],
            editable=False,
        )
        cands = [{"kind": "node", "ref": "i0"}, {"kind": "node", "ref": "i1"}, {"kind": "finish", "id": "finish"}]

        # Month grid: Search bar must NOT be promoted over New Event FAB.
        self.assertFalse(form_guard.pending_fields(goal, [search_bar], set()))
        fg = form_guard.decide(goal, cands, {"i0": search_bar, "i1": cal_fab}, [search_bar], set(), scores=[-8.0, -5.27, p3.NEG])
        self.assertEqual(fg["status"], "inactive")
        self.assertEqual(fg["promote"], {})

        agent = _make_stub_agent([search_bar, cal_fab], goal, ["S1"], param_slots={"title": "Team Sync"})
        agent._prepare_param_slots({"goal": goal, "step": 1, "candidates": cands})
        self.assertEqual(agent.param_extractor.calls, 0)
        self.assertIsNone(agent._text(goal, "i0"))

        # Event creation form: Title EditText IS promoted normally.
        title_box = _Elem(
            hint="Title",
            rid="com.simplemobiletools.calendar.pro:id/event_title",
            cls="android.widget.EditText",
            bbox=[50, 250, 1000, 350],
            editable=True,
        )
        fg_form = form_guard.decide(goal, [{"kind": "node", "ref": "i0"}, {"kind": "finish", "id": "finish"}], {"i0": title_box}, [title_box], set(), scores=[-3.0, p3.NEG])
        self.assertEqual(fg_form["status"], "active")
        self.assertEqual(fg_form["promote"], {0: "Team Sync"})

        # Actual search goal: Search bar IS allowed.
        search_goal = "Search for 'Team Sync' in Simple Calendar Pro"
        self.assertTrue(form_guard.pending_fields(search_goal, [search_bar], set()))
        fg_search = form_guard.decide(search_goal, cands, {"i0": search_bar, "i1": cal_fab}, [search_bar], set(), scores=[-8.0, -5.27, p3.NEG])
        self.assertEqual(fg_search["promote"], {0: "Team Sync"})


if __name__ == "__main__":
    unittest.main()
