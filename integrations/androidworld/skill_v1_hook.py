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

def _thresholds(env=None):
    """(confidence_threshold, min_margin) mirroring MaiUiConfig.from_env (read by the
    Python fallback controller and, via the same env vars, the Kotlin ScorerConfidence)."""
    e = env if env is not None else os.environ
    return (float(e.get("HOPA_MAI_UI_CONFIDENCE_THRESHOLD", "0.30")),
            float(e.get("HOPA_MAI_UI_MIN_MARGIN", "0.10")))


def _softmax_top_two(scores):
    """(top_p, runner_up_p) softmax probabilities over the finite scores. Mirrors
    ScorerConfidence.assess's softmax so the skip decision matches the VLM routing."""
    finite = [float(s) for s in scores if math.isfinite(float(s)) and float(s) > -1e29]
    if not finite:
        return 1.0, 0.0
    m = max(finite)
    exps = [math.exp(s - m) for s in finite]
    total = sum(exps)
    if total <= 0.0:
        return 1.0, 0.0
    probs = sorted((e / total for e in exps), reverse=True)
    return probs[0], (probs[1] if len(probs) >= 2 else 0.0)


def _low_confidence(scores, env=None):
    """True when the scorer distribution would route to the VLM: top_p < confidence
    threshold OR (top_p - runner_up) < min_margin (matches ScorerConfidence.assess)."""
    conf, margin = _thresholds(env)
    top_p, runner_up = _softmax_top_two(scores)
    return top_p < conf or (top_p - runner_up) < margin


def _node_low_confidence(scores, candidates, env=None, conf=None, margin=None):
    """True when the NODE-ONLY softmax is flat/thin-margin.

    ScorerConfidence.assess computes its softmax over the FULL array (nodes + fixed
    rows: scroll:up|down|left|right, back, home, open_app, finish). On an unfamiliar
    screen the fixed rows' raw scores are often less negative than the flat node scores,
    so the full softmax looks confident (a fixed row like scroll:down wins) even though
    mmbert cannot distinguish one node from another. Excluding the fixed rows gives the
    "can mmbert pick a node?" signal that actually matters for routing to the VLM.

    Vetoed nodes (NEG) are excluded from the count first: if every node was vetoed by
    loop_breaker/p4/scroll_only there is no viable pick, which is the strongest
    low-confidence signal, not (1.0, 0.0)."""
    if conf is None or margin is None:
        conf, margin = _thresholds(env)
    node_scores = [float(s) for k, s in enumerate(scores)
                   if candidates[k]["kind"] == "node" and float(s) > -1e29]
    if not node_scores:
        return True                       # every node vetoed -> no viable pick
    if len(node_scores) < 2:
        return False                      # a single viable node -> nothing to disambiguate
    top_p, runner_up = _softmax_top_two(node_scores)
    return top_p < conf or (top_p - runner_up) < margin


def _node_ood(scores, candidates, threshold):
    """True when the top node's RAW logit is below `threshold`.

    mmbert's shift-invariant softmax subtracts the max logit, so a screen whose raw
    logits are all very negative (out-of-distribution) still produces a "confident"
    distribution (e.g. (-16.17, -18.25) -> ~0.9). That confident-looking pick then
    taps a random control. The raw-logit floor catches this: node-only (fixed rows'
    own scores can mask it), and a screen with no viable node is treated as OOD."""
    node_scores = [float(s) for k, s in enumerate(scores)
                   if candidates[k]["kind"] == "node" and float(s) > -1e29]
    if not node_scores:
        return True                       # no viable node -> OOD
    return max(node_scores) < threshold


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


def _enrich_rows_from_forest(forest_ctx, rows):
    """Attach pkg/rid from forest_ctx onto a shallow copy of rows when missing, so
    soft-keyboard detection sees IME window/package/resource-id metadata."""
    if forest_ctx is None or not rows:
        return rows
    by_uid = {}
    for w in getattr(forest_ctx, "windows", ()) or ():
        win_type = getattr(w, "window_type", None)
        tree = getattr(w, "tree", None)
        for n in getattr(tree, "nodes", ()) or ():
            uid = getattr(n, "unique_id", None)
            if uid is None:
                continue
            by_uid[uid] = (
                getattr(n, "package_name", None) or ("inputmethod" if win_type == 2 else None),
                getattr(n, "view_id_resource_name", None),
            )
    if not by_uid:
        return rows
    out = []
    for r in rows:
        uid = r.get("uid")
        if uid in by_uid and (r.get("pkg") is None or r.get("rid") is None):
            pkg, rid = by_uid[uid]
            nr = dict(r)
            if nr.get("pkg") is None and pkg is not None:
                nr["pkg"] = pkg
            if nr.get("rid") is None and rid is not None:
                nr["rid"] = rid
            out.append(nr)
        else:
            out.append(r)
    return out


def v1_hook(goal, req, scores, rows, forest_ctx, tracker, sig, scrolls_used, toggle_status="non_toggle", env=None, foreground=None):
    """-> (scores, record). toggle_status: p4_set_toggle.parse_goal(goal)['status']."""
    if not enabled(env):
        return scores, dict(status="off")
    if toggle_status != "non_toggle":
        return scores, dict(status="inactive:toggle_goal_owned_by_skill_v0")
    dialog = dialog_texts_from_forest(forest_ctx, rows) if forest_ctx is not None else []
    enriched_rows = _enrich_rows_from_forest(forest_ctx, rows)
    dec = v1.decide_v1(goal, req["candidates"], enriched_rows, dialog, tracker, sig, scrolls_used=scrolls_used, foreground=foreground)
    # Apply the NEG vetoes first so the confidence check below scores the SAME
    # post-veto distribution that ScorerConfidence.assess will (a top node that v1 is
    # about to veto must not inflate the confidence).
    for k in dec["overrides"]:
        scores[k] = v1.NEG
    # Don't let scroll_to_find hide low confidence / low margin: skip the scroll
    # promotion so ScorerConfidence.assess can route to the VLM instead of a blind
    # scroll (mirrors ScorerConfidence.assess's low_confidence + low_margin reasons).
    if dec.get("promote") and dec.get("scroll", {}).get("status") == "promote_scroll_down":
        if _node_low_confidence(scores, req["candidates"], env):
            dec["promote"] = None
            dec["scroll"]["low_confidence_skip"] = True
    # Apply the (possibly dropped) promotion.
    p = dec.get("promote")
    if p and p["index"] not in dec["overrides"] and scores[p["index"]] > v1.NEG / 2:
        scores[p["index"]] = max(scores[p["index"]], p["score"])
    dec["dialog_texts"] = dialog[:6]
    return scores, dec
