#!/usr/bin/env python3
"""P4 policy: aw_policy_p3 + set_toggle target/direction guard. NEW FILE; p3 untouched.
After p3 scoring, a parsed set_toggle(target, desired) intent makes off-target or
direction-wrong state-changing rows ineligible (NEG; the live awbridge ScorerPolicy skips
scores <= -1e29, bytecode-verified, and all-blocked resolves to Decision.NoPath).
An UNSUPPORTED toggle intent (negative phrasing, multiple targets, no known target) blocks
every state-changing row with an explicit recorded reason instead of silently bypassing.
Trained ranker strings are NOT touched: the guard only overrides scores after ranking.
Confirm controls need dialog context from a ForestCtx (identity-bound window texts); with
forest_ctx=None they are blocked (fail-closed on unknown). On-target switch rows need an
associated checked state from the same ForestCtx; without it they are blocked too."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aw_policy_p3 as p3
from p4_set_toggle import parse_goal, is_state_changing, is_confirm, first_seg, gate_row, parse_dialog_intent

def rank_scores_p4(req, st, nodes, ranker, max_steps, app_goal, n_elements=None, obs_invalid=False, forest_ctx=None, allow_commit=True):
    """nodes: ref -> dict(node_text, scrollable, tap_ok, cls, bounds). forest_ctx: per-observation
    p4_context.ForestCtx or None. Extra coverage under st.coverage[-1]['p4'] (parse status,
    blocked refs with reasons, confirm context provenance, checked associations)."""
    scores = p3.rank_scores(req, st, nodes, ranker, max_steps, app_goal, n_elements=n_elements, obs_invalid=obs_invalid, allow_commit=allow_commit)
    p = parse_goal(req.get('goal', ''))
    if p['status'] == 'non_toggle':
        if st.coverage: st.coverage[-1]['p4'] = 'inactive'
        return scores
    rec = dict(status=p['status'], target=p.get('target'), desired=p.get('desired'), reason=p.get('reason'))
    if forest_ctx is None:
        rec['detection_limit'] = 'text heuristic only: toggle rows whose switch carries no text/rid marker are not guarded'
    blocked = []
    for k, c in enumerate(req['candidates']):
        if c['kind'] != 'node' or scores[k] <= p3.NEG / 2: continue
        info = nodes.get(c['ref']) or {}
        txt = info.get('node_text', '')
        if not txt: continue
        sc = is_state_changing(txt)
        det = 'text'
        if not sc and forest_ctx is not None and not is_confirm(txt):
            rc = forest_ctx.row_checkables(uid=info.get('uid'), bounds=info.get('bounds'), label=first_seg(txt))
            if rc.get('count'): sc, det = True, 'forest_checkable'
        if not sc: continue
        if p['status'] == 'unsupported':
            scores[k] = p3.NEG
            blocked.append(dict(ref=c['ref'], why='unsupported toggle goal (%s)' % p['reason'], det=det))
            continue
        label = first_seg(txt)
        if is_confirm(txt):
            dialog = None
            if forest_ctx is not None:
                prov = forest_ctx.confirm_context(label, info.get('cls'), info.get('bounds'), uid=info.get('uid'))
                rec['confirm_context'] = prov
                if prov.get('status') == 'ok':
                    dialog = parse_dialog_intent([t['text'] for t in prov['texts']])
            ok, why = gate_row(p, txt, dialog=dialog)
        else:
            checked = forest_ctx.checked_state(label=label, bounds=info.get('bounds'), uid=info.get('uid')) if forest_ctx is not None else None
            if checked is not None: rec.setdefault('checked', {})[c['ref']] = checked
            ok, why = gate_row(p, txt, checked=checked)
        if not ok:
            scores[k] = p3.NEG; blocked.append(dict(ref=c['ref'], why=why, det=det))
    rec['blocked'] = blocked
    if st.coverage: st.coverage[-1]['p4'] = rec
    return scores
