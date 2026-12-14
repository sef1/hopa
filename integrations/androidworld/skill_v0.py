#!/usr/bin/env python3
"""skill v0: controller-enforced shared target/state for Settings toggle goals. NEW FILE; originals unchanged.

Design: the reviewed gen-2 proposal (deterministic controller, no new model), corrected after
review round 2 (active steering, ambiguity fail-closed, probe freshness contract).

 1. Goal contract: reuses p4_set_toggle.parse_goal (target, desired). LANDMARKS is data, one
    entry per target. Adding a target means a table row AND a wired state probe for it;
    probes exist today for wifi, airplane and SIM only (SIM gated separately), so a target
    without a probe is not completable, only steerable.
 2. Wrong-screen detection, steering and recovery: classify_screen matches the current screen
    against the goal's landmark table. Steering restricts NODE rows and SCROLLS only: on a
    path landmark screen every node candidate except the unique next-landmark row is vetoed,
    so the ranker cannot repeat an irrelevant control (the 29 Nov gear tap is the case this
    fixes); on the goal panel every node candidate except the unique on-target control is
    vetoed; on a foreign screen every node candidate and scroll is vetoed. The system actions
    back, home and open_app are never vetoed: they stay checkpoint-ranked, and on the
    recorded foreign screen the recorded scores rank back clearly first (positive selection
    by the checkpoint, not a forced action). Vetoes only ever set NEG after the guard ran: a
    guard block is never un-done, and a guard-blocked required row leaves the controller
    abstaining.
 3. Completion enforcement: the 'finish' candidate is vetoed unless the state probe holds
    (probe unknown, stale or unidentified => veto, fail-closed), and when the probe holds the
    on-target control is vetoed too, so a low finish score can never toggle the desired state
    back off. Feasibility source-verified in awbridge ScorerPolicy.kt: 'finish' is always one
    of the candidates and scores <= -1e29 are skipped, so the veto needs no Kotlin or wrapper
    change; all-blocked ends as an explicit Decision.NoPath (honest failure). Limits outside
    this channel stay documented: Kotlin's own stagnation stop can fire first, and the AW
    wrapper reports done=True regardless.

Ambiguity is fail-closed: a goal panel needs exactly one on-target row with exactly one
associated checkable; zero or more-than-one makes the controller abstain (no steering), with
the reason recorded, and completion still gated.

Probe contract: probe(target, desired, obs_id) -> dict(state='holds'|'not_holds'|'unknown',
obs_id=<the id it measured>). The controller passes the current observation id and accepts the
reading only when both ids are present and equal; anything else counts as 'unknown'. The
CALLER owns making the reading fresh (read the state against the current observation); the
controller enforces the association and can never see staleness the caller hides.

Row-ref contract: every row carries the live candidate ref of its screen element. A steering
keep is applied only when exactly one node candidate binds that ref; zero or several bindings
(or a missing ref) make the controller abstain from steering, with completion still gated, so
a wrong control can never be kept by index coincidence.

Scope: the controller is inert outside the Settings app (recorded). That means the finish
gate applies inside the Settings toggle flow only; outside it, episode end is exactly what it
was before v0 (wrapper done, cap, stagnation). No universal completion claim.

Pure logic: no I/O, no android imports. Forest access through the ForestCtx interface
(p4_context.ForestCtx or a test double), probes through a callable.

Wiring seam (not built here): after rank_scores_p4 returns scores, apply
    dec = decide(goal, req['candidates'], rows, forest_ctx, probe, app=foreground, obs_id=obs)
    for k in dec['overrides']: scores[k] = NEG
and append dec to st.coverage[-1]['skill_v0']. rows must carry the live ref of their element
('i%d' % rec index, the same alignment the guard relies on); decide re-checks each kept ref
against the actual candidate list and abstains when the binding is not unique."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p4_set_toggle as st

NEG = -1e30
BACK_PROMOTE_SCORE = 5e7   # above checkpoint scores and 1e6 low_confidence gate, below open_app 1e8 and finish 5e8
# Finish promotion score: sits above ordinary checkpoint scores (small magnitudes) and
# p3's open_app tier (1e8), below p3's own rule-based finish tiers (stuck/commit 1e9,
# cap 1e10), so a promoted finish wins mid-episode but never outranks p3's rule finishes.
# Applied only by decide() under the conditions documented there; never a default.
FINISH_PROMOTE_SCORE = 5e8

# Landmark table: ordered path rows from the Settings home screen toward the goal panel.
# A landmark matches when a row's first segment EQUALS the label (same normalization as the
# guard's tokenizer); that row is also the steering target (tapping it navigates forward).
# The goal panel is detected generically by an on-target row with exactly one associated
# checkable. Data, not code: a new target adds one dict entry plus its state probe.
LANDMARKS = {
    'wifi': {
        'path': [('settings_home', 'network & internet'),
                 ('network_internet', 'internet')],
    },
    'bluetooth': {
        'path': [('settings_home', 'connected devices'),
                 ('connected_devices', 'connection preferences')],
    },
    'airplane': {
        'path': [('settings_home', 'network & internet')],
    },
}


def _norm(s):
    s = (s or '').lower()
    for h in ('‒', '‑', '‐', '‑', '‐'):
        s = s.replace(h, '-')
    return ' '.join(s.split())


def _row_label(r):
    return _norm(st.first_seg(r.get('text')))


def _target_rows(target, rows, forest):
    """On-target rows (row_binding == target) with their live ref and checkable count."""
    out = []
    if forest is None:
        return out
    for r in rows:
        if st.row_binding(r.get('text')) != target:
            continue
        rc = forest.row_checkables(uid=r.get('uid'), bounds=r.get('bounds'),
                                   label=st.first_seg(r.get('text')))
        out.append((r.get('ref'), r, rc.get('count') or 0))
    return out


def classify_screen(target, rows, forest):
    """rows: list of dict(text, uid, bounds, cls) for the current screen. forest: ForestCtx
    interface or None. -> (screen_id, evidence). screen_id is 'goal_panel', a path landmark
    id, 'ambiguous' (panel evidence not unique; abstain) or 'foreign'."""
    tr = _target_rows(target, rows, forest)
    good = [(ref, r) for ref, r, c in tr if c == 1]
    if len(good) == 1:
        return 'goal_panel', dict(rule='on_target_checkable', row=st.first_seg(good[0][1].get('text'))[:60],
                                  row_ref=good[0][0])
    if tr:
        return 'ambiguous', dict(rule='target_control_not_unique',
                                 target_rows=len(tr), with_single_checkable=len(good))
    labels = [_row_label(r) for r in rows]
    table = LANDMARKS.get(target) or {}
    matches = [(i, sid) for i, (sid, lab) in enumerate(table.get('path', [])) if lab in labels]
    if matches:
        i, sid = matches[-1]
        return sid, dict(rule='landmark_label', depth=i, matched=[m[1] for m in matches])
    return 'foreign', dict(rule='no_landmark')


def _probe_state(probe, target, desired, obs_id):
    """Enforce the freshness contract: the reading must name the observation it measured.
    Returns (state, note, reading); the reading is the probe's full dict (or None when the
    contract itself rejected it), so decide() can honor fail-closed flags it carries, such
    as control_veto (the on-target state-changing control is unsafe while the composed
    probe cannot prove state: disagreement, unreadable or missing independent evidence)."""
    try:
        r = probe(target, desired, obs_id)
    except Exception as ex:
        return 'unknown', 'probe raised: %s' % type(ex).__name__, None
    if not isinstance(r, dict) or r.get('state') not in ('holds', 'not_holds', 'unknown'):
        return 'unknown', 'probe returned no usable state', None
    if obs_id is None or r.get('obs_id') is None:
        return 'unknown', 'probe reading carries no observation identity (missing id counts as unknown)', None
    if r.get('obs_id') != obs_id:
        return 'unknown', 'probe reading not associated with the current observation (stale)', None
    return r['state'], 'ok', r


def _is_composed_probe(probe_reading):
    """True when probe_reading combines UI switch state with an independent system setting."""
    if not isinstance(probe_reading, dict) or probe_reading.get('ui_only_interim'):
        return False
    m = probe_reading.get('method') or ''
    return m.startswith('ui_switch_state+') and m.endswith('_setting')


def _subgoal_satisfied(probe_state, probe_reading, desired):
    """Evaluate whether a subgoal is satisfied (either on-screen holds or independent
    system setting holds without UI/setting disagreement). Returns (satisfied, lack_probe)."""
    if probe_reading is not None and probe_reading.get('reader_missing'):
        return False, False
    if probe_reading is not None and probe_reading.get('setting') == 'not_applicable':
        return False, True
    if probe_state == 'holds':
        return True, False
    if probe_reading is not None and probe_reading.get('setting_on') is not None:
        want_on = (desired == 'on')
        ui_on = probe_reading.get('checked')
        if ui_on is not None and ui_on != probe_reading['setting_on']:
            return False, False
        return (probe_reading['setting_on'] == want_on), False
    return False, False


def _is_settings_home(rows):
    """True when rows show Settings homepage markers (search bar or homepage container),
    so foreign-screen recovery will not press back out of the Settings app."""
    for r in rows or ():
        txt = _norm(r.get('text'))
        rid = (r.get('rid') or '').lower()
        if ('settings_homepage_container' in txt or 'search_action_bar' in txt
                or 'settings_homepage_container' in rid or 'search_action_bar' in rid
                or _row_label(r) == 'search settings'):
            return True
    return False


def decide(goal, candidates, rows, forest, probe, app=None, obs_id=None, allow_back_promote=True):
    """One controller decision for one observed screen.
    goal: raw goal string. candidates: live-shaped list (kind, ref/id), same kinds as
    awbridge CandidateBuilder ('node', 'scroll', 'back', 'home', 'open_app', 'finish').
    rows: screen rows for classification. probe: see the contract above. app: foreground
    package when known; outside the Settings app the controller is inert (recorded), which
    also means the finish gate does not apply there. obs_id: observation identity the probe
    must be associated with.
    -> record dict; 'overrides' maps candidate index -> NEG. Never raises on bad input:
    unparseable goals, missing tables and ambiguous screens leave the controller abstaining
    (steering-wise) with the reason recorded; completion stays gated."""
    if app and 'settings' not in (app or '').lower():
        return dict(status='inactive', reason='outside settings app (%s)' % app, overrides={})
    seq = st.parse_goal_sequence(goal)
    if seq['status'] == 'non_toggle':
        return dict(status='inactive', reason='non_toggle goal', overrides={})
    if seq['status'] != 'ok':
        # the guard already blocks every state-changing row for unsupported goals (fail-closed);
        # the controller adds nothing rather than owning the same decision twice
        return dict(status='inactive', reason='unsupported goal owned by guard: %s' % seq.get('reason'),
                    overrides={})
    subgoals = seq['subgoals']
    has_non_toggle = bool(seq.get('has_non_toggle'))
    is_composite = len(subgoals) > 1 or has_non_toggle
    if not is_composite:
        target, desired = subgoals[0]['target'], subgoals[0]['desired']
        if target not in LANDMARKS:
            return dict(status='inactive', reason='no landmark table for target %s' % target,
                        target=target, desired=desired, overrides={})
        probe_state, probe_note, probe_reading = _probe_state(probe, target, desired, obs_id)
        active_idx = 0
    else:
        probed = []
        active_idx = None
        for idx, sub in enumerate(subgoals):
            t, d = sub['target'], sub['desired']
            if t not in LANDMARKS:
                return dict(status='inactive', reason='no landmark table for target %s' % t,
                            target=t, desired=d, subgoals=subgoals, active_subgoal_index=idx,
                            fallback_to_non_toggle=True, overrides={})
            ps, pn, pr = _probe_state(probe, t, d, obs_id)
            satisfied, lack_probe = _subgoal_satisfied(ps, pr, d)
            if lack_probe:
                return dict(status='inactive', reason='subgoal %s lacks independent probe' % t,
                            target=t, desired=d, subgoals=subgoals, active_subgoal_index=idx,
                            fallback_to_non_toggle=True, overrides={})
            probed.append((ps, pn, pr, satisfied))
            if not satisfied and active_idx is None:
                active_idx = idx
                break
        if active_idx is None:
            if has_non_toggle:
                return dict(status='inactive',
                            reason='all toggle subgoals hold; non_toggle remainder',
                            subgoals=subgoals, fallback_to_non_toggle=True, overrides={})
            # All toggle subgoals hold: prefer one already proven on-screen via composed probe.
            composed_hits = [i for i, (ps, _, pr, _) in enumerate(probed)
                             if ps == 'holds' and _is_composed_probe(pr)]
            if composed_hits:
                active_idx = composed_hits[-1]
            else:
                on_screen = [i for i, (ps, _, _, _) in enumerate(probed) if ps == 'holds']
                active_idx = on_screen[-1] if on_screen else len(subgoals) - 1
        target, desired = subgoals[active_idx]['target'], subgoals[active_idx]['desired']
        probe_state, probe_note, probe_reading = probed[active_idx][:3]
    # The completion gate runs on every active screen, including empty or unclassified
    # ones: an episode never completes on an unproven state.
    overrides, reasons = {}, {}
    for k, c in enumerate(candidates):
        if c['kind'] == 'finish' and probe_state != 'holds':
            overrides[k] = NEG
            reasons[k] = 'completion veto: probe %s (finish allowed only on a fresh holding probe)' % probe_state
    if not rows:
        # empty observation (e.g. transient empty tree): no steering, so p3's own
        # empty-tree relaunch tier stays reachable, but the completion gate above
        # still applies (an empty tree cannot prove the goal)
        rec = dict(status='active', target=target, desired=desired, screen='empty',
                   steering='abstain:no_rows', probe=probe_state, probe_note=probe_note,
                   overrides=overrides, reasons=reasons)
        if is_composite:
            rec.update(subgoals=subgoals, active_subgoal_index=active_idx)
        return rec
    screen, evidence = classify_screen(target, rows, forest)

    def veto_all_but(keep_ref, why):
        for k, c in enumerate(candidates):
            if c['kind'] == 'node':
                if keep_ref is not None and c.get('ref') == keep_ref:
                    continue
                overrides[k] = NEG
                reasons[k] = why
            elif c['kind'] == 'scroll':
                overrides[k] = NEG
                reasons[k] = why
            # 'back', 'home' and 'open_app' stay checkpoint-ranked system actions: vetoing
            # open_app would break p3's step-0 launch and empty-tree relaunch tiers, and on a
            # foreign screen the recorded scores rank back clearly above both (positive
            # selection, evidenced in the binary test). 'finish' is handled by the completion
            # rule above.

    def binds_uniquely(ref):
        # a keep is applied only when exactly one node candidate carries the row's live ref;
        # otherwise steering abstains so a wrong control can never be kept by coincidence
        return ref is not None and sum(1 for c in candidates
                                       if c['kind'] == 'node' and c.get('ref') == ref) == 1

    keep_ref = None
    steering = 'none'
    if screen == 'foreign':
        if any(c['kind'] in ('back', 'home', 'open_app') for c in candidates):
            veto_all_but(None, 'foreign screen for goal (%s, %s): node rows and scrolls vetoed; '
                               'back/home/open_app remain checkpoint-ranked' % (target, desired))
            steering = 'recover:system_actions'
        else:
            steering = 'abstain:foreign_no_recovery'
    elif screen == 'goal_panel':
        if binds_uniquely(evidence.get('row_ref')):
            keep_ref = evidence['row_ref']
            veto_all_but(keep_ref, 'goal panel: every node row except the on-target control vetoed')
            steering = 'target_control:%s' % keep_ref
        else:
            steering = 'abstain:target_control_ref_not_unique'
    elif screen != 'ambiguous':
        label = dict(LANDMARKS[target]['path'])[screen]
        hits = [r.get('ref') for r in rows if _row_label(r) == label]
        if len(hits) == 1 and binds_uniquely(hits[0]):
            keep_ref = hits[0]
            veto_all_but(keep_ref, 'landmark screen: every node row except the next-landmark row vetoed')
            steering = 'next_landmark:%s' % keep_ref
        else:
            steering = 'abstain:landmark_row_not_unique(%d)' % len(hits)
    else:
        steering = 'abstain:ambiguous'

    if screen == 'goal_panel' and probe_state == 'holds' and keep_ref is not None:
        # the desired state already holds: the on-target control is vetoed too, so a low
        # finish score can never make the ranker toggle the state back off
        for k, c in enumerate(candidates):
            if c['kind'] == 'node' and c.get('ref') == keep_ref:
                overrides[k] = NEG
                reasons[k] = 'desired state already holds: on-target control vetoed so it cannot be toggled back'
    if screen == 'goal_panel' and keep_ref is not None and probe_reading is not None \
            and probe_reading.get('control_veto') and probe_state != 'holds':
        # fail-closed control veto: the probe is wired to independent evidence it cannot
        # get or reconcile (disagreement, unreadable or missing setting read), so tapping
        # the on-target switch could change a state we cannot prove. The toggle is vetoed
        # alongside finish; back/home/open_app stay checkpoint-ranked (non-mutating).
        for k, c in enumerate(candidates):
            if c['kind'] == 'node' and c.get('ref') == keep_ref:
                overrides[k] = NEG
                reasons[k] = 'probe fail-closed (%s): on-target state-changing control vetoed; navigation unaffected' \
                    % (probe_reading.get('note') or probe_state)
    # Finish promotion (clean finish): when the composed probe PROVES the goal holds on
    # the current observation, finish is promoted above non-mutating navigation so the
    # episode can end cleanly instead of oscillating into the Kotlin stagnation stop (the
    # observed 29 Nov P5 trial ending). Scope: this finish-priority change plus its
    # offline tests. A verifying live run is a separate step. Promotion
    # fires only when ALL of these hold, and is otherwise absent (fail-closed):
    #   - the probe state is holds (a fresh reading naming the current observation, per
    #     _probe_state; stale, unidentified or foreign-forest readings are unknown);
    #   - the reading is the composed one (method ui_switch_state+<key>_setting), so the
    #     on-screen switch AND the independent system setting agree;
    #   - it is not the legacy UI-only interim probe (no automatic UI-only finish);
    #   - the finish candidate exists and is not itself vetoed.
    # Disagreement, an unreadable or missing reader, and any non-holds state never promote.
    promote = None
    fin_idx = next((k for k, c in enumerate(candidates) if c['kind'] == 'finish'), None)
    if probe_state == 'holds' and fin_idx is not None and fin_idx not in overrides \
            and _is_composed_probe(probe_reading):
        promote = dict(index=fin_idx, score=FINISH_PROMOTE_SCORE,
                       basis='composed probe holds on the current observation (ui switch and '
                             'independent setting agree): finish promoted so the completed goal '
                             'ends as finish-Say instead of a stagnation stop')
    if promote is None and screen == 'foreign' and allow_back_promote and not _is_settings_home(rows):
        back_idx = next((k for k, c in enumerate(candidates) if c['kind'] == 'back'), None)
        if back_idx is not None and back_idx not in overrides:
            promote = dict(index=back_idx, score=BACK_PROMOTE_SCORE,
                           basis='foreign Settings sub-screen for (%s, %s): back promoted to return '
                                 'toward Settings home without low-confidence VLM thrashing'
                                 % (target, desired))
    rec = dict(status='active', target=target, desired=desired, screen=screen,
               screen_evidence=evidence, steering=steering, probe=probe_state, probe_note=probe_note,
               overrides=overrides, reasons=reasons, promote=promote)
    if is_composite:
        rec.update(subgoals=subgoals, active_subgoal_index=active_idx)
    return rec


def apply_decision(scores, dec, promote=True):
    """Apply a decide() record to a score vector: every override drops to NEG, then the
    recorded finish promotion (when present and not itself vetoed) raises finish to at
    least FINISH_PROMOTE_SCORE without ever lowering a higher p3 rule tier (max, not set).
    promote=False reproduces the pre-approval behavior (vetoes only) for prior-vs-new
    comparisons through the same code path. The live agent hook and the offline tests call
    this one helper, so what is tested is what runs."""
    for k in dec['overrides']:
        scores[k] = NEG
    p = dec.get('promote')
    if promote and p and p['index'] not in dec['overrides']:
        scores[p['index']] = max(scores[p['index']], p['score'])
    return scores
