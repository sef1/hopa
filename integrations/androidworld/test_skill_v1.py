#!/usr/bin/env python3
"""Offline tests for skill_v1 + hook. Evidence classes printed separately: RECORDED (real Settings-home screen and real
scores from the 29 Nov P5 run, obs02) and SYNTHETIC (hand-built, labelled). No device, no scorer, no network."""
import json, os, unittest
from unittest import mock

import skill_v1 as s
import skill_v1_hook as h

HERE = os.path.dirname(os.path.abspath(__file__))
REC = json.load(open(os.path.join(HERE, "obs02_recs.json")))
RANK = json.loads(open(os.path.join(HERE, "rank_step_obs02.jsonl")).readline())["rank"]

def recorded_screen():
    """RECORDED: real Settings home rows, refs and scores. Candidates: the 9 node refs the scorer saw, then the 7 fixed rows
    in p3 FIXED_IDS order, then finish (rule-only, NEG when no forced tier)."""
    refs = RANK["refs"]
    texts = [r[0] for r in REC["recs"]]
    by = {"i%d" % i: r for i, r in enumerate(REC["recs"])}
    rows = [dict(text=by[ref][0], ref=ref, cls=by[ref][2], bounds=by[ref][3], uid=by[ref][6]) for ref in refs]
    cands = [dict(kind="node", ref=ref) for ref in refs]
    for sid in ("scroll:up", "scroll:down", "scroll:left", "scroll:right"):
        cands.append(dict(kind="scroll", id=sid))
    cands += [dict(kind="back", id="back"), dict(kind="home", id="home"), dict(kind="open_app", id="open_app"), dict(kind="finish", id="finish")]
    scores = list(RANK["inputs"]["cands"] and RANK["scores"]) + [s.NEG]
    return rows, cands, scores

def syn(texts, start=0):
    return [dict(text=t, ref="i%d" % (start + i)) for i, t in enumerate(texts)]

def syn_cands(n_nodes, with_scroll=True, with_finish=True):
    c = [dict(kind="node", ref="i%d" % i) for i in range(n_nodes)]
    if with_scroll:
        c += [dict(kind="scroll", id="scroll:up"), dict(kind="scroll", id="scroll:down")]
    c += [dict(kind="back", id="back")]
    if with_finish:
        c += [dict(kind="finish", id="finish")]
    return c

class Recorded(unittest.TestCase):
    def test_recorded_brightness_case_promotes_scroll_down(self):
        rows, cands, scores = recorded_screen()
        self.assertEqual(len(cands), len(scores))
        t = s.Tracker()
        dec = s.decide_v1("Set the screen brightness to max", cands, rows, [], t, "SIG")
        self.assertEqual(cands[dec["promote"]["index"]]["id"], "scroll:down")
        out = s.apply_v1(list(scores), dec)
        best = max(range(len(out)), key=lambda k: out[k])
        self.assertEqual(cands[best].get("id"), "scroll:down")
        self.assertEqual(out[-1], s.NEG)                    # finish untouched (still NEG, never un-vetoed)

    def test_recorded_no_scroll_when_goal_visible(self):
        rows, cands, scores = recorded_screen()
        dec = s.decide_v1("Open Battery settings", cands, rows, [], s.Tracker(), "SIG")
        self.assertIsNone(dec["promote"])
        self.assertEqual(s.apply_v1(list(scores), dec), scores)

    def test_recorded_wifi_goal_inert_in_hook(self):
        rows, cands, scores = recorded_screen()
        req = dict(candidates=cands)
        out, rec = h.v1_hook("Turn wifi off.", req, list(scores), rows, None, s.Tracker(), "SIG", 0,
                             toggle_status="ok", env={"HOPA_SKILLS_V1": "1"})
        self.assertEqual(out, scores); self.assertIn("skill_v0", rec["status"])

    def test_hook_off_without_flag(self):
        rows, cands, scores = recorded_screen()
        out, rec = h.v1_hook("Set the screen brightness to max", dict(candidates=cands), list(scores), rows, None,
                             s.Tracker(), "SIG", 0, env={})
        self.assertEqual(out, scores); self.assertEqual(rec["status"], "off")

    def test_hook_on_changes_scores_for_non_toggle(self):
        rows, cands, scores = recorded_screen()
        out, rec = h.v1_hook("Set the screen brightness to max", dict(candidates=cands), list(scores), rows, None,
                             s.Tracker(), "SIG", 0, env={"HOPA_SKILLS_V1": "1"})
        self.assertNotEqual(out, scores)

    def test_forced_tier_untouched(self):
        # p3 forced finish tier: everything NEG except finish at 1e9. v1 must not change it.
        rows, cands, _ = recorded_screen()
        scores = [s.NEG] * len(cands); scores[-1] = 1e9
        dec = s.decide_v1("Set the screen brightness to max", cands, rows, [], s.Tracker(), "SIG")
        out = s.apply_v1(list(scores), dec)
        self.assertEqual(out, scores)
        self.assertNotIn(len(cands) - 1, dec["overrides"])  # finish never vetoed (cap must end the episode)

class Synthetic(unittest.TestCase):
    def setUp(self):
        # The edited_<target> distractor guard is an app-specific optimization gated
        # on the non-generic flag; enable it so these offline logic tests exercise
        # the exact-boundary behavior (a dedicated test covers OFF/ON gating).
        self._orig_env = {
            k: os.environ.get(k) for k in ("HOPA_NON_GENERIC", "HOPA_APP_SKILLS")
        }
        os.environ["HOPA_NON_GENERIC"] = "1"
        os.environ.pop("HOPA_APP_SKILLS", None)

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_tokens_verb_target(self):
        self.assertEqual(s.goal_verb("Delete the note named Budget"), "delete")
        self.assertEqual(s.goal_verb("Create a folder called X"), "create")
        self.assertEqual(s.goal_verb("Open the clock"), "other")
        self.assertEqual(s.named_target("Delete the note named Budget."), "Budget")
        self.assertEqual(s.named_target('Delete the file "report.txt" from Files'), "report.txt")
        self.assertIsNone(s.named_target("Delete the newest note in Markor"))

    def test_dialog_delete(self):
        c = syn_cands(2, with_scroll=False)
        r = syn(["Cancel", "Delete"])
        ov, _, info = s.dialog_policy("Delete the note named Budget", ["Delete note Budget?"], r, c)
        self.assertEqual(set(ov), {0}); self.assertFalse(info["wrong_target"])

    def test_dialog_unrelated_destructive(self):
        c = syn_cands(2, with_scroll=False)
        r = syn(["Cancel", "Delete"])
        ov, _, info = s.dialog_policy("Delete the note named Budget", ["Delete all data and reset?"], r, c)
        self.assertEqual(set(ov), {1}); self.assertTrue(info["wrong_target"])

    def test_dialog_create_and_abstain(self):
        c = syn_cands(2, with_scroll=False)
        r = syn(["Discard", "Save"])
        self.assertEqual(set(s.dialog_policy("Create a folder named X", ["Save changes?"], r, c)[0]), {0})
        self.assertEqual(s.dialog_policy("Open the clock", ["Hi"], r, c)[0], {})
        self.assertEqual(s.dialog_policy("Delete X", [], r, c)[0], {})

    def test_delete_verify(self):
        gone, present = syn(["Ideas"]), syn(["Budget", "Ideas"])
        self.assertEqual(s.delete_verify("Budget", present, [])["state"], "not_holds")
        self.assertEqual(s.delete_verify("Budget", gone, [], delete_triggered=True)["state"], "holds")
        self.assertEqual(s.delete_verify("Budget", gone, ["Delete?"], delete_triggered=True)["state"], "unknown")
        self.assertEqual(s.delete_verify("Budget", [], [], delete_triggered=True)["state"], "unknown")
        self.assertEqual(s.delete_verify("", gone, [], delete_triggered=True)["state"], "unknown")
        self.assertEqual(s.delete_verify("Budget", gone, [], list_screen_ok=False, delete_triggered=True)["state"], "unknown")
        # Without a delete/confirm tap, "holds" must never fire (the bug fix).
        self.assertEqual(s.delete_verify("Budget", gone, [])["state"], "unknown")

    def test_delete_finish_promoted_only_when_verified_and_never_vetoed(self):
        c = syn_cands(2, with_scroll=False)
        fin = len(c) - 1
        d = s.decide_v1("Delete the note named Budget", c, syn(["Budget", "Ideas"]), [], s.Tracker(), "S")
        self.assertIsNone(d["promote"]); self.assertNotIn(fin, d["overrides"])
        # Target never seen on screen -> no false "holds" -> no finish promotion.
        d0 = s.decide_v1("Delete the note named Budget", c, syn(["Ideas", "Todo"]), [], s.Tracker(), "S")
        self.assertIsNone(d0["promote"])
        # Target seen then absent, but no delete tap -> still no "holds".
        t0 = s.Tracker(); t0.mark_seen(["Budget"])
        d0b = s.decide_v1("Delete the note named Budget", c, syn(["Ideas", "Todo"]), [], t0, "S")
        self.assertIsNone(d0b["promote"])
        self.assertEqual(d0b["delete_probe"]["state"], "unknown")
        # Target seen then absent AND a delete tap fired on a different screen -> holds -> finish promoted.
        t = s.Tracker(); t.mark_seen(["Budget"]); t.note("PREV", "tap", "Delete")
        d2 = s.decide_v1("Delete the note named Budget", c, syn(["Ideas", "Todo"]), [], t, "S")
        self.assertEqual(d2["promote"]["index"], fin)
        sc = [-5.0, -6.0, -7.0, s.NEG]
        self.assertEqual(s.apply_v1(sc, d2)[fin], s.NEG)   # finish was NEG (no forced tier): not resurrected

    def test_finish_promote_when_p3_made_finish_available(self):
        c = syn_cands(2, with_scroll=False); fin = len(c) - 1
        t = s.Tracker(); t.mark_seen(["Budget"]); t.note("PREV", "tap", "Delete")
        d = s.decide_v1("Delete the note named Budget", c, syn(["Ideas"]), [], t, "S")
        out = s.apply_v1([-5.0, -6.0, -7.0, 2e9], d)
        self.assertEqual(out[fin], 2e9)                     # max(): never lowers a forced tier

    def test_delete_verify_target_not_seen(self):
        gone = syn(["Ideas"])
        self.assertEqual(s.delete_verify("Budget", gone, [], target_seen=False)["state"], "unknown")
        self.assertEqual(s.delete_verify("Budget", gone, [], target_seen=True, delete_triggered=True)["state"], "holds")

    def test_delete_verify_requires_exact_filename_token_not_prefix_variant(self):
        # "edited_q2a8_fancy_banana.mp3" must NOT satisfy target_seen or still-visible
        # for "q2a8_fancy_banana.mp3".
        t = s.Tracker()
        t.mark_seen(["edited_q2a8_fancy_banana.mp3 | 12 KB"])
        self.assertFalse(t.target_seen("q2a8_fancy_banana.mp3"))
        t.note("PREV", "tap", "Delete")
        d = s.decide_v1(
            "Delete the file q2a8_fancy_banana.mp3 from Files",
            syn_cands(1, with_scroll=False),
            syn(["Other.mp3"]),
            [],
            t,
            "S_AFTER",
        )
        self.assertEqual(d["delete_probe"]["state"], "unknown")
        self.assertIsNone(d["promote"])

        # Exact filename token ("q2a8_fancy_banana.mp3 | 12 KB") DOES match.
        t_exact = s.Tracker()
        t_exact.mark_seen(["q2a8_fancy_banana.mp3 | 12 KB"])
        self.assertTrue(t_exact.target_seen("q2a8_fancy_banana.mp3"))
        self.assertEqual(
            s.delete_verify(
                "q2a8_fancy_banana.mp3",
                syn(["edited_q2a8_fancy_banana.mp3 | 12 KB"]),
                [],
                target_seen=True,
                delete_triggered=True,
            )["state"],
            "holds",
        )
        self.assertEqual(
            s.delete_verify(
                "q2a8_fancy_banana.mp3",
                syn(["q2a8_fancy_banana.mp3 | 12 KB"]),
                [],
                target_seen=True,
                delete_triggered=True,
            )["state"],
            "not_holds",
        )

    def test_edited_filename_distractor_guard_gated_by_flag(self):
        # The edited_<target> distractor guard is app-specific: it is inert when the
        # non-generic flag is OFF (plain substring match) and active when ON (exact
        # token boundary rejects the prefixed variant).
        target = "q2a8_fancy_banana.mp3"
        edited = "edited_q2a8_fancy_banana.mp3"
        with mock.patch.dict(os.environ, {"HOPA_NON_GENERIC": "0", "HOPA_APP_SKILLS": "0"}):
            self.assertTrue(s._target_in_text(target, edited))
        with mock.patch.dict(os.environ, {"HOPA_NON_GENERIC": "1", "HOPA_APP_SKILLS": "1"}):
            self.assertFalse(s._target_in_text(target, edited))
            self.assertTrue(s._target_in_text(target, target))

    def test_tracker_delete_triggered(self):
        t = s.Tracker()
        self.assertFalse(t.delete_triggered("S1"))
        t.note("S0", "tap", "Delete")
        self.assertTrue(t.delete_triggered("S1"))    # delete tap + screen changed
        self.assertFalse(t.delete_triggered("S0"))   # same screen -> not changed
        t2 = s.Tracker(); t2.note("S0", "tap", "File bold_king_edited")
        self.assertFalse(t2.delete_triggered("S1"))  # non-delete tap

    def test_delete_triggered_non_confirm_tap_after_confirm_resets(self):
        # A confirm tap followed by a non-confirm tap (e.g. navigating into a detail
        # screen) must NOT count as delete-triggered.
        t = s.Tracker()
        t.note("S0", "tap", "OK")                       # confirm tap
        t.note("S1", "tap", "File bold_king_edited")    # then a non-confirm tap
        self.assertFalse(t.delete_triggered("S2"))

    def test_delete_triggered_unlabeled_tap_after_confirm_resets(self):
        # An intervening unlabeled tap (e.g. VLM coordinate tap with no matched label)
        # must also reset delete_triggered instead of leaking an earlier confirm tap.
        t = s.Tracker()
        t.note("S0", "tap", "OK")
        t.note("S1", "tap", None)
        self.assertFalse(t.delete_triggered("S2"))

        t2 = s.Tracker()
        t2.note("S0", "tap", "Delete")
        t2.note("S1", "tap", "")
        self.assertFalse(t2.delete_triggered("S2"))

    def test_delete_verify_no_delete_tap_on_detail_screen(self):
        # Navigating into a detail screen (tap on the note name) must NOT declare
        # "holds" even though the target is absent from the now-detail tree.
        c = syn_cands(1, with_scroll=False); fin = len(c) - 1
        t = s.Tracker(); t.mark_seen(["Budget"]); t.note("PREV", "tap", "File bold_king_edited")
        d = s.decide_v1("Delete the note named Budget", c, syn(["Ideas"]), [], t, "S")
        self.assertIsNone(d["promote"])
        self.assertEqual(d["delete_probe"]["state"], "unknown")

    def test_scroll_not_promoted_twice_on_same_sig(self):
        c = syn_cands(1)
        t = s.Tracker()
        t.note("S", "scroll", None)                         # already scrolled on this screen (no change)
        d = s.decide_v1("Set display brightness", c, syn(["Sound"]), [], t, "S")
        self.assertIsNone(d["promote"])
        self.assertEqual(d["scroll"]["status"], "inactive:already_scrolled_this_screen")

    def test_scroll_cap_vetoes_scrolls(self):
        c = syn_cands(1)
        d = s.decide_v1("Set display brightness", c, syn(["Sound"]), [], s.Tracker(), "S", scrolls_used=s.MAX_SCROLLS)
        self.assertEqual({c[k]["kind"] for k in d["overrides"]}, {"scroll"}); self.assertIsNone(d["promote"])

    def test_no_scroll_promote_on_launcher(self):
        c = syn_cands(1)
        d = s.decide_v1("Run the stopwatch.", c, syn(["Phone", "Messages"]), [], s.Tracker(), "S", foreground="com.google.android.apps.nexuslauncher/.NexusLauncherActivity")
        self.assertIsNone(d["promote"]); self.assertEqual(d["scroll"]["status"], "inactive:launcher_foreground")
        d2 = s.decide_v1("Run the stopwatch.", c, syn(["Phone", "Messages"]), [], s.Tracker(), "S", foreground="com.android.settings/.Settings")
        self.assertIsNotNone(d2["promote"])

    def test_scroll_needs_down_candidate(self):
        c = [dict(kind="node", ref="i0"), dict(kind="scroll", id="scroll:up"), dict(kind="back", id="back")]
        d = s.decide_v1("Set display brightness", c, syn(["Sound"]), [], s.Tracker(), "S")
        self.assertIsNone(d["promote"])

    def test_loop_breaker_by_label(self):
        t = s.Tracker()
        t.note("S1", "tap", "Network & internet"); t.note("S1", "tap", "Network & internet")
        c = syn_cands(2, with_scroll=False)
        r = syn(["Network & internet | Mobile, Wi-Fi", "Battery | 100%"])
        ov, _ = s.loop_breaker(t, "S1", r, c)
        self.assertEqual(set(ov), {0})
        self.assertEqual(s.loop_breaker(t, "S2", r, c)[0], {})

    def test_apply_never_resurrects_guard_block(self):
        out = s.apply_v1([s.NEG, 0.1], dict(overrides={}, promote=dict(index=0, score=5e7)))
        self.assertEqual(out[0], s.NEG)
        out = s.apply_v1([0.0, 0.1], dict(overrides={}, promote=dict(index=0, score=5e7)))
        self.assertEqual(out[0], 5e7)

    def test_tier_order(self):
        self.assertLess(s.SCROLL_PROMOTE, 1e8); self.assertLess(s.FINISH_PROMOTE, 1e9); self.assertLess(s.SCROLL_PROMOTE, s.FINISH_PROMOTE)

class AppHint(unittest.TestCase):
    def test_hints_dev_generic(self):
        self.assertEqual(s.app_hint("Run the stopwatch."), "clock")
        self.assertEqual(s.app_hint("Create a timer with 16 hours, 35 minutes. Do not start the timer."), "clock")
        self.assertEqual(s.app_hint("What events do I have in the calendar next week?"), "simple calendar pro")
        self.assertEqual(s.app_hint("Delete the file notes.txt from the Android filesystem."), "files")

    def test_no_hint_for_unlisted_apps_or_unknown(self):
        for g in ("Open the zorbl app", "Delete the quux named Taxi", "Frobnicate the widget.", "Turn the screen blue"):
            self.assertIsNone(s.app_hint(g), g)

    def test_original_wins_and_vocab_guard(self):
        f = s.with_hint(lambda g: "settings" if "wifi" in g else None, lambda: ["Clock", "settings"])
        self.assertEqual(f("Turn wifi off. stopwatch"), "settings")
        self.assertEqual(f("Run the stopwatch."), "clock")
        g = s.with_hint(lambda g: None, lambda: ["settings"])
        self.assertIsNone(g("Run the stopwatch."))
        self.assertEqual(s.with_hint(lambda g: None)("Run the stopwatch."), "clock")


class FakeNode:
    def __init__(self): self.x = 0
class FakeWin:
    def __init__(self, i, n): self.id = i; self.tree = type("T", (), {"nodes": [FakeNode() for _ in range(n)]})()
class FakeForest:
    """SYNTHETIC double of ForestCtx: main window 30 nodes, dialog window 5 nodes."""
    def __init__(self, dialog=True):
        self.windows = [FakeWin(1, 30)] + ([FakeWin(2, 5)] if dialog else [])
        self.dialog = dialog
    def confirm_context(self, text, cls=None, bounds=None, uid=None, window_id=None):
        if self.dialog and text.lower() in ("delete", "cancel"):
            return dict(status="ok", window_id=2, texts=[dict(text="Delete note Budget?")])
        return dict(status="ok", window_id=1, texts=[dict(text="Notes")])

class Hook(unittest.TestCase):
    def test_dialog_adapter_sees_dialog_window_only(self):
        rows = syn(["Notes", "Cancel", "Delete"])
        self.assertEqual(h.dialog_texts_from_forest(FakeForest(True), rows), ["Delete note Budget?"])
        self.assertEqual(h.dialog_texts_from_forest(FakeForest(False), syn(["Notes", "Battery"])), [])
        self.assertEqual(h.dialog_texts_from_forest(FakeForest(True), syn(["Notes", "Delete"])), [])  # no cancel+confirm pair

    def test_hook_dialog_delete_end_to_end(self):
        rows = syn(["Notes", "Cancel", "Delete"]); c = syn_cands(3, with_scroll=False)
        sc = [-9.0, -4.0, -5.0, -6.0, s.NEG]
        out, rec = h.v1_hook("Delete the note named Budget", dict(candidates=c), list(sc), rows, FakeForest(True),
                             s.Tracker(), "S", 0, env={"HOPA_SKILLS_V1": "1"})
        self.assertEqual(out[1], s.NEG)           # Cancel vetoed
        self.assertGreater(out[2], s.NEG / 2)     # Delete still available

    def test_hook_skips_scroll_promote_on_low_confidence(self):
        # 4 nodes + scroll:up + scroll:down + back + finish = 8 candidates.
        c = syn_cands(4)
        rows = syn(["Start a conversation", "a", "b", "c"])
        # flat node scores: node-only softmax top_p ~ 0.29 < 0.30
        sc = [-15.0, -15.1, -15.2, -15.3, -15.4, -15.5, -15.6, s.NEG]
        out, rec = h.v1_hook("Send a text message to +123 with message: Hi", dict(candidates=c), list(sc), rows, None,
                             s.Tracker(), "S", 0, env={"HOPA_SKILLS_V1": "1"})
        self.assertEqual(rec["scroll"]["status"], "promote_scroll_down")
        self.assertTrue(rec["scroll"].get("low_confidence_skip"))
        self.assertLess(out[5], s.SCROLL_PROMOTE)   # scroll:down (index 5) not promoted

    def test_hook_keeps_scroll_promote_on_high_confidence(self):
        c = syn_cands(4)
        rows = syn(["Sound", "x", "y", "z"])
        # one dominant node -> node-only high confidence
        sc = [-1.5, -5.0, -5.1, -5.2, -5.3, -5.4, -5.5, s.NEG]
        out, rec = h.v1_hook("Set display brightness", dict(candidates=c), list(sc), rows, None,
                             s.Tracker(), "S", 0, env={"HOPA_SKILLS_V1": "1"})
        self.assertEqual(rec["scroll"]["status"], "promote_scroll_down")
        self.assertFalse(rec["scroll"].get("low_confidence_skip"))
        self.assertEqual(out[5], s.SCROLL_PROMOTE)  # scroll:down still promoted

    def test_hook_skips_scroll_promote_on_low_margin(self):
        c = syn_cands(2)
        rows = syn(["Start a conversation", "b"])
        # ambiguous 2-way node tie: margin ~0.02 < 0.10
        sc = [0.0, -0.05, -5.0, -5.1, -5.2, s.NEG]
        out, rec = h.v1_hook("Send a text message to +123 with message: Hi", dict(candidates=c), list(sc), rows, None,
                             s.Tracker(), "S", 0, env={"HOPA_SKILLS_V1": "1"})
        self.assertEqual(rec["scroll"]["status"], "promote_scroll_down")
        self.assertTrue(rec["scroll"].get("low_confidence_skip"))
        self.assertLess(out[3], s.SCROLL_PROMOTE)  # scroll:down (index 3) not promoted (low margin)

    def test_node_low_confidence_ignores_fixed_rows(self):
        # flat node scores + a dominant fixed-row score: the FULL softmax looks
        # confident (scroll:down wins), but node-only is flat -> must route to VLM.
        c = [dict(kind="node", ref="i0"), dict(kind="node", ref="i1"),
             dict(kind="scroll", id="scroll:down"), dict(kind="back", id="back")]
        sc = [-16.0, -16.1, -2.0, -17.0]            # scroll:down dominates the full softmax
        self.assertFalse(h._low_confidence(sc, {}))          # full softmax: confident
        self.assertTrue(h._node_low_confidence(sc, c, {}))   # node-only: flat -> low confidence

    def test_node_low_confidence_all_nodes_vetoed(self):
        # >= 2 node candidates all vetoed to NEG -> no viable pick -> low confidence
        # (the strongest signal), not the degenerate (1.0, 0.0) softmax.
        c = [dict(kind="node", ref="i0"), dict(kind="node", ref="i1"),
             dict(kind="scroll", id="scroll:down"), dict(kind="back", id="back")]
        sc = [s.NEG, s.NEG, -2.0, -17.0]                     # fixed row dominates, no node survives
        self.assertTrue(h._node_low_confidence(sc, c, {}))

    def test_low_confidence_reads_env_threshold(self):
        sc = [-15.0, -15.1, -15.2, -15.3]          # top_p ~0.29
        self.assertTrue(h._low_confidence(sc, {}))  # default 0.30 -> low confidence
        self.assertFalse(h._low_confidence(sc, {"HOPA_MAI_UI_CONFIDENCE_THRESHOLD": "0.10",
                                                "HOPA_MAI_UI_MIN_MARGIN": "0.01"}))

if __name__ == "__main__":
    unittest.main(verbosity=1)
