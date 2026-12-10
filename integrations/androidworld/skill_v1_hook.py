#!/usr/bin/env python3
"""Hook + agent wiring for skill_v1. NEW FILE. Same pattern as aw_agent_p5.skill_hook.
Flag: env HOPA_SKILLS_V1 = '1' enables v1; anything else = v1 off (the scorer + skill_v0 column). A third setting
HOPA_SKILLS_ALL_OFF='1' is read by the P6 agent and bypasses skill_v0 too (the scorer-alone column; p3 tiers and the p4
guard stay because they are part of the scorer harness, and are listed as such in the table notes).
Inert (v1) on Settings toggle goals that skill_v0 owns: p4_set_toggle.parse_goal status != 'non_toggle'."""
import math
import os
import skill_v1 as v1

CONFIRM_CANCEL = v1.CONFIRM_LABELS + v1.CANCEL_LABELS

# Matches MaiUiConfig.confidence_threshold default. When the pre-skill scorer
# softmax is flatter than this, scroll_to_find's SCROLL_PROMOTE (5e7) would hide
# the low confidence from ScorerConfidence.assess, so the VLM fallback never runs.
CONFIDENCE_THRESHOLD = 0.30


def _softmax_top_p(scores):
    """Softmax top probability over the finite scores (mirrors ScorerConfidence.assess)."""
    finite = [float(s) for s in scores if math.isfinite(float(s)) and float(s) > -1e29]
    if not finite:
        return 1.0
    m = max(finite)
    exps = [math.exp(s - m) for s in finite]
    total = sum(exps)
    if total <= 0.0:
        return 1.0
    return max(exps) / total


def dialog_texts_from_forest(forest_ctx, rows):
    """Texts of a dialog window, or []. Rule (revised after the real SIM-dialog forest was only 2.2 KB, i.e. a lone dialog
    window, so 'differs from the main window' cannot work): a dialog is present iff a cancel-like AND a confirm-like
    clickable row both resolve (ForestCtx.confirm_context, identity-bound, status ok) to the SAME window.
    Known false-positive risk: a full editor window with both Cancel and OK. Needs validation on real dialog forests."""
    found = {}
    for r in rows:
        lab = v1.first_seg(r.get("text"))
        kind = "cancel" if v1._label_is(r.get("text"), v1.CANCEL_LABELS) else ("confirm" if v1._label_is(r.get("text"), v1.CONFIRM_LABELS) else None)
        if not kind:
            continue
        try:
            ctx = forest_ctx.confirm_context(lab, cls=r.get("cls"), bounds=r.get("bounds"), uid=r.get("uid"))
        except Exception:
            continue
        if ctx.get("status") != "ok":
            continue
        found.setdefault(ctx.get("window_id"), {})[kind] = [t["text"] for t in ctx.get("texts", [])]
    for wid, d in found.items():
        if "cancel" in d and "confirm" in d:
            return d["confirm"]
    return []


def enabled(env=None):
    return (env if env is not None else os.environ).get("HOPA_SKILLS_V1") == "1"


def v1_hook(goal, req, scores, rows, forest_ctx, tracker, sig, scrolls_used, toggle_status="non_toggle", env=None, foreground=None):
    """-> (scores, record). toggle_status: p4_set_toggle.parse_goal(goal)['status']."""
    if not enabled(env):
        return scores, dict(status="off")
    if toggle_status != "non_toggle":
        return scores, dict(status="inactive:toggle_goal_owned_by_skill_v0")
    dialog = dialog_texts_from_forest(forest_ctx, rows) if forest_ctx is not None else []
    dec = v1.decide_v1(goal, req["candidates"], rows, dialog, tracker, sig, scrolls_used=scrolls_used, foreground=foreground)
    # Don't let scroll_to_find hide mmbert's low confidence: when the pre-skill scorer
    # is unconfident, skip the scroll promotion so ScorerConfidence.assess can see the
    # low confidence and fall back to the VLM (instead of blindly scrolling).
    if dec.get("promote") and dec.get("scroll", {}).get("status") == "promote_scroll_down":
        if _softmax_top_p(scores) < CONFIDENCE_THRESHOLD:
            dec["promote"] = None
            dec["scroll"]["low_confidence_skip"] = True
    v1.apply_v1(scores, dec)
    dec["dialog_texts"] = dialog[:6]
    return scores, dec
