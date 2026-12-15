#!/usr/bin/env python3
"""No Android/ADB, model load, network, writes or dependencies in this replay."""
import json
from pathlib import Path
import sys
from contact_shadow import make_shadow, parse_rows
from verify_skills import Evidence, goal_skill, verified

HARNESS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HARNESS))
from aw_policy_p3 import PolicyState, rank_scores

C = 'Create a new contact for Dana Example. Their number is +12025550134.'
W = 'Turn wifi off.'
GOOD = 'Dana Example', '+1 (202) 555-0134'
BAD = 'Dana', '+1 (202) 555-0134'
OTHER = 'Dana Example', '+1 (202) 555-0123'

def snapshot(*rows, ids=None):
    return {'contacts': list(dict.fromkeys(row[0] for row in rows)) if ids is None else list(ids), 'rows': list(rows)}


def evidence(value, *, t=22, ep='replay'):
    return Evidence(t, ep, value)


def check(text, before, after, expected, *, now=23):
    result = verified(goal_skill(text), episode='replay', begin=0, stop=20, now=now, before=before, after=after)
    assert result.status == expected, (text, result, expected)
    return result.reason


def old_commit(kind):
    cands = [{'kind': 'node', 'ref': 'i0'}, {'kind': 'finish'}]
    nodes = {'i0': {'node_text': 'Contacts', 'tap_ok': True}}
    st = PolicyState()
    st.typed_any = True
    st.last_tap_label = 'Save' if kind == 'commit' else ''
    st.last_action_kind = 'tap'
    st.sigs = [3, 3, 3] if kind == 'no_change' else []
    picked = rank_scores({'candidates': cands, 'step': 11 if kind == 'cap' else 3}, st, nodes,
                         lambda _: (_ for _ in ()).throw(AssertionError('unexpected rerank')),
                         max_steps=12, app_goal='contacts')
    assert picked[1] > picked[0] and st.coverage[-1]['stop'] == kind
    return picked


def main():
    empty = evidence(snapshot(), t=1)
    ok = evidence(snapshot(('41', *GOOD)))
    bad = evidence(snapshot(('41', *BAD)))
    wrong = evidence(snapshot(('41', *OTHER)))
    cases = [
        ('correct formatted number', 'commit', empty, ok, 'verified'),
        ('missing surname persisted', 'commit', empty, bad, 'not_met'),
        ('wrong phone persisted', 'commit', empty, wrong, 'not_met'),
        ('matching pieces on different records', 'commit', empty, evidence(snapshot(('41', *BAD), ('42', *OTHER))), 'not_met'),
        ('save button tapped but provider empty', 'commit', empty, evidence(snapshot()), 'not_met'),
        ('missing provider evidence', 'commit', empty, None, 'unverified'),
        ('prior observation masquerading as final', 'commit', empty, evidence(ok.value, t=18), 'unverified'),
        ('another episode', 'commit', empty, evidence(ok.value, ep='old'), 'unverified'),
        ('read permission denied', 'commit', empty, evidence(None), 'unverified'),
        ('pre-existing exact match', 'commit', evidence(ok.value, t=1), ok, 'unverified'),
        ('new phone row on existing contact', 'commit', evidence(snapshot(ids=['41']), t=1), ok, 'unverified'),
        ('duplicate exact matches after Save', 'commit', empty, evidence(snapshot(('41', *GOOD), ('42', *GOOD))), 'unverified'),
        ('step cap with no saved record', 'cap', empty, evidence(snapshot()), 'not_met'),
        ('repeat stop with no saved record', 'no_change', empty, evidence(snapshot()), 'not_met'),
    ]
    counts = {}
    for label, stop, before, after, status in cases:
        orig = old_commit(stop)
        reason = check(C, before, after, status)
        assert old_commit(stop) == orig
        counts[status] = counts.get(status, 0) + 1
        print(f'PASS contacts fixture: {label}: {stop} -> {status} ({reason})')
    assert check(C, empty, ok, 'unverified', now=28) == 'missing_or_stale_post_read'
    assert goal_skill('Create a draft contact for Dana Example. Their number is +12025550134.') is None
    assert goal_skill('Turn wifi off and turn bluetooth on.') is None
    for text, value, status in [(W, {'wifi_on':'0', 'switch':False}, 'verified'),
                                (W, {'wifi_on':'1', 'switch':True}, 'not_met'),
                                (W, {'wifi_on':'1', 'switch':False}, 'unverified'),
                                (W, {'wifi_on':'0', 'switch':None}, 'unverified'),
                                ('Turn Wi-Fi on.', {'wifi_on':'2', 'switch':True}, 'verified')]:
        print('PASS wifi fixture:', check(text, None, evidence(value), status))

    # Real recorded HOPA ranking; no terminal read is present and we do not synthesize one.
    rec = json.loads((HARNESS / 'rank_step_obs02.jsonl').read_text().splitlines()[0])['rank']
    scores = tuple(rec['scores']); picked = max(range(len(scores)), key=scores.__getitem__)
    assert rec['refs'][picked] == 'i4' and rec['skill_v0']['probe_reading']['state'] == 'unknown'
    assert check(rec['inputs']['goal'].removeprefix('task: ').strip(), None, None, 'unverified') == 'missing_or_stale_post_read'
    assert tuple(rec['scores']) == scores
    print('PASS recorded HOPA Wi-Fi decision (nonterminal): fixed rank i4, no success claimed')

    # Same shadow wrapper that would be used on the AVD, exercised without a device.
    assert parse_rows('No result found.', phones=False) == []
    assert parse_rows('SecurityException: denied', phones=True) is None
    assert parse_rows('Row: 0 _id=41\nRow: 1 _id=42\n', phones=False) == ['41', '42']
    assert parse_rows('Row: 0 contact_id=41, display_name=Dana Example, number=+12025550134', phones=True) == [('41','Dana Example','+12025550134')]
    source = iter([snapshot(), ok.value]); events = []; emitted = object(); actions = []
    def original(text):
        actions.append(text)
        return emitted
    wrapped = make_shadow(original, lambda: next(source), events.append)
    assert wrapped(C) is emitted and wrapped(W) is emitted
    assert actions == [C, W] and len(events) == 1 and events[0]['status'] == 'verified'
    assert set(events[0]) == {'skill', 'status', 'reason', 'before_ms', 'after_ms'}
    print('PASS shadow wrapper and provider parser (stub only; verdict is separate from original result)')
    print('SUMMARY',json.dumps({'contacts_modeled_stops':len(cases),'contacts_statuses':counts,
                               'wifi_modeled_cases':5,'hopa_recorded_nonterminal_steps':1,
                               'real_contacts_episodes':0,'emulator_launches':0,'gpu_launches':0},sort_keys=True))

if __name__ == '__main__':
    main()
