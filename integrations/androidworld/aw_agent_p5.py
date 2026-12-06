"""[P5: wifi skill-v0 wiring on top of the P4 guard agent. NEW FILE; originals unchanged.
Same scorer, trained prefixes, ranker semantics and guard as aw_agent_p4; the only addition:
after rank_scores_p4 returns (p3 tiers + checkpoint + guard applied), the skill_v0
controller's vetoes are applied to the same score list and the decision is recorded under
st.coverage[-1]['skill_v0'].
Guard priority: skill vetoes only ever SET NEG on top of the guard's output; they never
restore a score the guard blocked.
State probe: composed of two evidences. UI evidence: the switch checked state read from the
CURRENT observation's forest (ForestCtx.checked_state on the on-target row). Independent
evidence: the system setting read through `settings get global wifi_on` (wired in live
operation via make_setting_transport; the run script sets agent.setting_reader). The
combined reading holds/not_holds only when BOTH evidences agree; disagreement, an
unreadable setting, or unusable UI evidence on a wired probe all count as unknown AND veto
the on-target state-changing control alongside finish (fail-closed; the SIM DB-column-vs-UI
mismatch is the precedent for requiring both). Production default requires the reader: with
no reader wired and no explicit legacy opt-in (allow_ui_only_probe), every reading fails
closed (no finish, no toggle). The legacy UI-only probe is INTERIM: screen state is not
proven system state. Setting values follow the AndroidWorld task checker's semantics
('1'/'2' = on, '0' = off, anything else unknown), not a claim that wifi_on holds only 0/1. The UI probe rejects screens with zero or
more-than-one on-target rows (an ambiguous sibling is not ignored), requires a strict
boolean checked value, and reports the fingerprint of the forest it actually read; the hook
rejects readings from any forest other than the current observation's.
Scope: wifi wiring + offline integration checks only. No live run, no new targets, no
fallback, no model changes.]
"""
import hashlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aw_agent_p4 as p4
import p4_set_toggle as st
import skill_v0
from p4_context import ForestCtx


def rows_from_nodes(nodes):
    """Controller rows from the live candidate elements: one row per text-bearing node
    candidate, carrying the candidate's own ref (the row-ref contract: the controller
    re-checks that each kept ref binds exactly one candidate)."""
    return [dict(text=n.get('node_text'), cls=n.get('cls'), bounds=n.get('bounds'),
                 uid=n.get('uid'), ref=ref)
            for ref, n in nodes.items() if n.get('node_text')]


def forest_fp(forest_ctx):
    """Fingerprint of the forest a reading came from, computed independently of any obs label
    the caller hands around. Used to bind a probe reading to the current observation."""
    h = hashlib.sha1()
    for w in forest_ctx.windows:
        h.update(w.SerializeToString())
    return h.hexdigest()[:12]


def make_wifi_ui_probe(forest_ctx, rows):
    """v0 wifi state probe, UI-derived from the current observation's forest. Always echoes
    the obs_id it was handed; the controller enforces the association (a probe that names
    another observation, or none, counts as unknown)."""
    fp = forest_fp(forest_ctx)

    def probe(target, desired, obs_id):
        base = dict(obs_id=obs_id, method='ui_switch_state', forest_fp=fp)
        if target != 'wifi':
            return dict(state='unknown', note='no probe wired for target %s' % target, **base)
        tr = skill_v0._target_rows(target, rows, forest_ctx)
        # reject zero AND more-than-one on-target rows, whatever their checkable counts:
        # an ambiguous sibling row must not be silently ignored
        if len(tr) != 1 or tr[0][2] != 1:
            return dict(state='unknown', note='on-target rows: %d (need exactly one with one checkable)' % len(tr), **base)
        ref, row, _ = tr[0]
        cs = forest_ctx.checked_state(label=st.first_seg(row.get('text')),
                                      bounds=row.get('bounds'), uid=row.get('uid'))
        if cs.get('status') != 'ok':
            return dict(state='unknown', note='checked_state %s: %s' % (cs.get('status'), cs.get('reason')), **base)
        on = cs.get('checked')
        if type(on) is not bool:
            return dict(state='unknown', note='checked value not a strict boolean: %r' % (on,), **base)
        return dict(state='holds' if on == (desired == 'on') else 'not_holds', checked=on, **base)
    return probe


WIFI_SETTING_KEY = 'wifi_on'  # Settings.Global.WIFI_ON; same settings-get channel as
                              # adb_utils.check_airplane_mode's airplane_mode_on


def parse_wifi_setting(raw):
    """Parse of `settings get global wifi_on` output, matching the AndroidWorld task
    checker's own semantics (task_evals/single/system.py _SystemWifiToggle.is_successful):
    on = '1' or '2' ('2' is wifi on while airplane mode is on), off = '0'. Anything else
    ('null' for an unset key, '', garbage) -> None (unknown): this claims only the values
    the AW checker documents, not that wifi_on can hold no other states. Never raises."""
    if isinstance(raw, bytes):
        try:
            raw = raw.decode()
        except Exception:
            return None
    if not isinstance(raw, str):
        return None
    s = raw.replace('\r', '').strip()
    if s in ('1', '2'):
        return True
    if s == '0':
        return False
    return None


def make_setting_transport(env):
    """LIVE-only adapter: read a global setting through the environment's adb channel,
    mirroring adb_utils.check_airplane_mode. Returns the decoded raw output, or None on any
    failure (the checker fails closed on None). Exercised offline only against a stub env;
    a real env is used only in a live run."""
    from android_env.proto import adb_pb2
    from android_world.env import adb_utils

    def read(key):
        try:
            resp = adb_utils.issue_generic_request(['shell', 'settings', 'get', 'global', key], env)
            if resp.status != adb_pb2.AdbResponse.Status.OK:
                return None
            return resp.generic.output.decode()
        except Exception:
            return None
    return read


def make_wifi_probe(forest_ctx, rows, read_setting=None, require_setting=False):
    """Composed wifi state probe: UI evidence (the switch checked state in the current
    observation's forest) plus, when read_setting is wired, an independent system-setting
    read (`settings get global wifi_on`). The combined state is holds/not_holds only when
    both evidences agree. Fail-closed in wired mode: disagreement, an unreadable setting or
    unusable UI evidence all count as unknown AND carry control_veto=True, so the
    controller vetoes the on-target state-changing control alongside finish (tapping the
    switch could change a state we cannot prove; non-mutating navigation stays free).
    require_setting=True with no reader wired is the production default: every reading is
    unknown with reader_missing=True and control_veto=True, so no finish and no toggle can
    pass without the independent reader. require_setting=False with no reader is the legacy
    UI-only probe (INTERIM: screen state is not proven system state), kept as an explicit
    opt-in for the older offline checks, never the production default. Both evidences are
    recorded on the reading so the decision log always distinguishes them."""
    ui = make_wifi_ui_probe(forest_ctx, rows)

    def probe(target, desired, obs_id):
        r = ui(target, desired, obs_id)
        if read_setting is None:
            if require_setting:
                return dict(state='unknown', obs_id=obs_id, forest_fp=r.get('forest_fp'),
                            method='setting_reader_missing', setting='missing',
                            reader_missing=True, control_veto=True,
                            note='independent setting reader required but not wired: '
                                 'finish and the on-target control are both vetoed')
            r['setting'] = 'not_wired'
            r['ui_only_interim'] = True
            return r
        if target != 'wifi':
            r['setting'] = 'not_applicable'
            return r
        r['method'] = 'ui_switch_state+wifi_on_setting'
        try:
            on = parse_wifi_setting(read_setting(WIFI_SETTING_KEY))
        except Exception as ex:
            on = None
            r['setting_error'] = type(ex).__name__
        r['setting_on'] = on
        r['setting'] = {True: 'on', False: 'off'}.get(on, 'unknown')
        if r['state'] == 'unknown':
            r['control_veto'] = True  # wired probe, unusable UI evidence: toggle not provable
            return r  # the setting is still recorded above
        if on is None:
            return dict(r, state='unknown', control_veto=True,
                        note='independent wifi setting read unavailable (fail-closed)')
        ui_on = r.get('checked')
        if ui_on == on:
            r['note'] = 'ui switch and system setting agree'
            return r
        return dict(r, state='unknown', control_veto=True,
                    note='UI switch (%s) and system setting (%s) disagree: fail-closed' % (ui_on, on))
    return probe


def skill_hook(goal, req, scores, nodes, forest_ctx, obs_id, app=None, probe_factory=None):
    """The exact hook HopaAWAgentP5._rank invokes after rank_scores_p4 (guard already
    applied). Module-level so the offline binary integration test exercises the same code
    path the live agent runs. Applies the controller's vetoes on top of the guard's scores
    (never unblocks) and returns (scores, decision record).
    Probe binding: the probe's reading is accepted only when the forest fingerprint it
    reports matches the current observation's forest; a reading from any other forest (or
    one reporting no fingerprint) counts as unknown, even if it echoes the right obs_id."""
    rows = rows_from_nodes(nodes)
    factory = probe_factory or make_wifi_probe  # UI-only when no setting reader is wired
    probe = factory(forest_ctx, rows)
    fp = forest_fp(forest_ctx)

    last_reading = {}

    def bound_probe(target, desired, oid):
        r = probe(target, desired, oid)
        if isinstance(r, dict):
            last_reading.clear()
            last_reading.update(r)
        if not isinstance(r, dict):
            return r  # the controller's own contract check rejects non-dict returns as unknown
        if r.get('forest_fp') != fp:
            return dict(state='unknown', obs_id=oid, method=r.get('method') or 'unknown',
                        note='probe read a different forest than the current observation (bound-forest mismatch)')
        return r

    dec = skill_v0.decide(goal, req['candidates'], rows, forest_ctx, bound_probe,
                          app=app, obs_id=obs_id)
    if last_reading:
        # the controller discards the reading's extra fields; keep them so the decision
        # record always distinguishes UI evidence from the independent setting read
        dec['probe_reading'] = dict(last_reading)
    skill_v0.apply_decision(scores, dec)
    return scores, dec


class HopaAWAgentP5(p4.HopaAWAgentP4):
    """P4 agent + skill_v0 wiring. Everything else (device, caps, capture) unchanged."""

    def _rank(self, req):
        scores = super()._rank(req)  # p3 tiers + checkpoint + guard, unchanged
        forest = getattr(self.dev, 'last_forest', None)
        if forest is None:
            raise RuntimeError('skill forest unavailable at step %s: aborting (fail-closed)' % req.get('step'))
        forest_ctx = ForestCtx(forest)
        obs_id = 'step%s:%s' % (req.get('step'), forest_fp(forest_ctx))
        nodes = self._nodes(req)
        for c in req['candidates']:
            if c['kind'] != 'node':
                continue
            e = self.dev.els[int(c['ref'][1:])]
            b = e.bbox_pixels
            rec = (e.metadata or {}).get('rec') or []
            nodes[c['ref']].update(bounds=[b.x_min, b.y_min, b.x_max, b.y_max] if b else None,
                                   cls=(e.class_name or '').split('.')[-1],
                                   uid=rec[6] if len(rec) > 6 else None)
        try:
            app_now = self.dev.foreground()
        except Exception:
            app_now = None
        # Independent setting checker: the live run script wires agent.setting_reader =
        # make_setting_transport(env). Production default requires it: without a reader
        # every probe reading fails closed (no finish, no toggle). allow_ui_only_probe is
        # the explicit legacy opt-in used by the older offline checks only.
        reader = getattr(self, 'setting_reader', None)
        legacy = getattr(self, 'allow_ui_only_probe', False)
        factory = lambda fc, rows: make_wifi_probe(fc, rows, read_setting=reader,
                                                   require_setting=not legacy)
        scores, dec = skill_hook(req['goal'], req, scores, nodes, forest_ctx, obs_id, app=app_now,
                                 probe_factory=factory)
        if self.state.coverage:
            self.state.coverage[-1]['skill_v0'] = dec
        if self.rank_log:
            self.rank_log[-1]['skill_v0'] = dec
        return scores
