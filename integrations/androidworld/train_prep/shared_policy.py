"""ONE function for training data and the live agent: from the canonical, window-tagged candidate list of a step it decides
(a) the screen text given to the model, (b) which candidates are scored rows, (c) the fixed rows.  No label, goal or evaluator input.
Policy P1 (set before any model evaluation, mirrors the existing live ranker policy):
  - candidate record = [text, src, cls, bbox, flags, window_type, nid, pid, depth] as produced from cand_repair.build (flags: clickable 1, long 2, editable 4, scrollable 8, focused 16)
  - canonical order: application windows (window_type 1) first, then other windows, within a window original tree order
  - scored rows = tap-eligible candidates (flags & 7 != 0) with non-empty text, ALL windows (keyboard keys included), plus the 7 fixed actions
  - scroll-only candidates (flags & 7 == 0, scrollable) are neither scored nor in the screen text
  - screen text = scored candidates of window_type 1 in canonical order (all scored candidates if there is no app window), joined ' ; ', cut at 800 chars"""
import json
FLAG = dict(clickable=1, long=2, editable=4, scrollable=8, focused=16)
FIX = ['scroll up', 'scroll down', 'scroll left', 'scroll right', 'navigate back', 'navigate home', 'open app']
CAPS = dict(goal=80, hist=255, screen=192, cand=77)
HIST_N = 6
def flags(c): return (FLAG['clickable'] * c['clickable'] + FLAG['long'] * c['long_clickable'] + FLAG['editable'] * c['editable'] + FLAG['scrollable'] * c['scrollable'] + FLAG['focused'] * c['focused'])
def rec_from_cand(c): return [c['text'], 'o' if c['text_source'] == 'own' else 'd', c['cls'], list(c['bbox']), flags(c), c['wt'], c['nid'], c['pid'], c['dp']]
def canonical_order(recs): return [i for _, i in sorted(((0 if r[5] == 1 else 1, i) for i, r in enumerate(recs)))]
def scored_indices(recs):
    """indices into recs (original order) of scored candidates, in canonical order"""
    return [i for i in canonical_order(recs) if (recs[i][4] & 7) and recs[i][0]]
def step_view(recs):
    sc = scored_indices(recs); app = [i for i in sc if recs[i][5] == 1] or sc
    return dict(scored=sc, screen=' ; '.join(recs[i][0] for i in app)[:800], rows=['candidate: ' + recs[i][0] for i in sc] + ['candidate: action: ' + f for f in FIX])
def hist_text(actions): return ' | prior_actions: ' + ' ; '.join(json.dumps(x, ensure_ascii=False, separators=(',', ':'), sort_keys=True) for x in actions)
def prefix_texts(goal, prior_actions, recs):
    v = step_view(recs); return 'task: ' + goal, hist_text(prior_actions[-HIST_N:] if prior_actions else []), ' | screen: ' + v['screen']
