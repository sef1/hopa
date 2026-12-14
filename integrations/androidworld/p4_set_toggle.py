#!/usr/bin/env python3
"""set_toggle(target, desired) parser + target/direction guard. Pure logic, no I/O, no android imports.

This is a TARGET+DIRECTION GUARD, not a set_toggle procedure: it makes off-target or
direction-wrong state-changing rows ineligible and stops there.

Parse statuses (explicit, never conflated):
  non_toggle  : no toggle verb+direction intent -> guard inert.
  ok          : exactly one target alias bound to the verb + a direction.
  unsupported : toggle intent present but not safely executable:
                negative_phrasing | multiple_targets | no_known_target.
                The wrapper blocks ALL state-changing rows for unsupported goals (fail-closed,
                recorded), instead of silently bypassing them.

Aliases resolve on token/phrase boundaries (never raw substring): 'sim' does not match
'simple'; 'wi-fi'/'Wi\u2011Fi' (non-breaking hyphen) match wifi; multiword aliases match as
token sequences. Row target binding is scoped to the row's semantic role: the row's primary
label must EQUAL an alias phrase (optionally prefixed by 'use'), so 'Wi-Fi calling' is not
the wifi target.

Direction: an on-target switch row is eligible only when a checked state was associated
(elsewhere, from the accessibility forest) and tapping it moves toward the goal's desired
state; unknown checked state => blocked (fail-closed, no broad behavioral guarantee).
Confirm controls are judged by parsed dialog intent (verb direction + target from the
dialog's own window texts): unknown target/intent and conflicts are distinct block reasons.
SIM is a plain alias; binding a carrier name (T-Mobile) to a SIM row is NOT implemented:
the row/dialog text must carry the target itself."""
import re

_HYPHENS = ['‒', '‑', '‐', '‑', '‐']
def _tokens(s):
    s = (s or '').lower()
    for h in _HYPHENS: s = s.replace(h, '-')
    return [t for t in re.split(r'[^a-z0-9]+', s) if t]

ALIASES = {
 'wifi': [['wifi'], ['wi', 'fi']],
 'bluetooth': [['bluetooth']],
 'airplane': [['airplane'], ['aeroplane'], ['airplane', 'mode'], ['aeroplane', 'mode'], ['flight', 'mode']],
 'dnd': [['dnd'], ['do', 'not', 'disturb']],
 'darkmode': [['dark', 'mode'], ['dark', 'theme'], ['darkmode'], ['darktheme']],
 'location': [['location'], ['gps']],
 'nfc': [['nfc']],
 'hotspot': [['hotspot'], ['tethering']],
 'mobiledata': [['mobile', 'data'], ['cellular'], ['mobiledata'], ['cellular', 'data']],
 'sim': [['sim'], ['sims']],
}
def find_aliases(tokens):
    """Non-overlapping alias spans, longest match first. -> [(canonical, start, end)]"""
    spans = []; i = 0
    while i < len(tokens):
        best = None
        for canon, seqs in ALIASES.items():
            for sq in seqs:
                if tokens[i:i + len(sq)] == sq and (best is None or len(sq) > best[2] - best[1]):
                    best = (canon, i, i + len(sq))
        if best: spans.append(best); i = best[2]
        else: i += 1
    return spans

PREP = {'for', 'via', 'using', 'with', 'of', 'to', 'at', 'from', 'in', 'through', 'per'}
VERB_DIR = {'enable': 'on', 'activate': 'on', 'disable': 'off', 'deactivate': 'off'}
NEG_TOK = {'not', 'never', 'dont', 'doesnt'}
COND_TOK = {'if', 'unless', 'whenever', 'otherwise'}
NEG_LEFT = ('don', 'does', 'didn', 'won', 'isn', 'aren')
def _negated(toks, masked):
    # Conservative: any negation outside alias phrases, before OR after the verb.
    if any(t in NEG_TOK for i, t in enumerate(toks) if i not in masked): return True
    return any(toks[i] in NEG_LEFT and toks[i + 1] == 't' and i not in masked for i in range(len(toks) - 1))
CONFIRM = re.compile(r'^(yes|ok|delete|remove|turn off|disable|erase|sign out|log out|uninstall|confirm|allow|continue|proceed|got it)$', re.I)

def first_seg(t):
    t = (t or '')
    if t.startswith('candidate: '): t = t[len('candidate: '):]
    return t.split(' | ')[0].strip()

def _intent(toks, vi):
    """-> (desired, window_tokens) or None when the verb carries no direction."""
    v = toks[vi]
    if v in ('turn', 'switch'):
        oi = next((j for j in range(vi + 1, min(vi + 5, len(toks))) if toks[j] in ('on', 'off')), None)
        if oi is None: return None
        return toks[oi], toks[vi + 1:oi] + toks[oi + 1:oi + 4]
    return VERB_DIR[v], toks[vi + 1:vi + 5]

def parse_goal(goal):
    # Bounded grammar: exactly one toggle verb, one direction word, one target alias, no
    # negation (anywhere, alias phrases masked), no conditionals, no second intent, no second
    # direction. Anything outside that grammar is an explicit unsupported status; the parser
    # never implies coverage it does not have.
    toks = _tokens(goal)
    verbs = [i for i, t in enumerate(toks) if t in ('turn', 'switch', 'enable', 'disable', 'activate', 'deactivate')]
    if not verbs: return dict(status='non_toggle')
    spans = find_aliases(toks)
    masked = {i for _, a, b in spans for i in range(a, b)}
    if any(t in COND_TOK for i, t in enumerate(toks) if i not in masked):
        return dict(status='unsupported', reason='conditional')
    if len(verbs) > 1: return dict(status='unsupported', reason='multiple_intents')
    if _negated(toks, masked): return dict(status='unsupported', reason='negative_phrasing')
    vi = verbs[0]
    got = _intent(toks, vi)
    if got is None: return dict(status='non_toggle')   # 'turn brightness to max': verb, no direction
    desired, win = got
    if len({t for i, t in enumerate(toks) if i not in masked and t in ('on', 'off')}) > 1:
        return dict(status='unsupported', reason='conflicting_directions')
    kept = []
    for w in win:
        if w in PREP: break
        kept.append(w)
    hits = {c for c, _, _ in find_aliases(kept)}
    allhits = {c for c, _, _ in spans}
    if len(allhits) > 1: return dict(status='unsupported', reason='multiple_targets', targets=sorted(allhits))
    if not hits: return dict(status='unsupported', reason='no_known_target', window=kept)
    if len(hits) > 1: return dict(status='unsupported', reason='ambiguous_target', targets=sorted(hits))
    return dict(status='ok', target=hits.pop(), desired=desired)


_CLAUSE_SPLIT_RE = re.compile(r'\s*(?:[,;.]|\band\s+then\b|\bthen\b|\band\b)\s*', re.I)
_CLAUSE_FILLER = {'also', 'please', 'too', 'the', 'a', 'an', 'now', 'next', 'after', 'that', 'first', 'second'}


def _parse_inherited_clause(clause, last_desired):
    """Parse a follow-up clause without a toggle verb, e.g. 'bluetooth' or 'bluetooth on'
    following 'Turn off WiFi, then ...'. Returns a parse dict or None if non-toggle."""
    toks = _tokens(clause)
    if not toks:
        return dict(status='non_toggle')
    spans = find_aliases(toks)
    if not spans:
        return dict(status='non_toggle')
    masked = {i for _, a, b in spans for i in range(a, b)}
    if any(t in COND_TOK for i, t in enumerate(toks) if i not in masked):
        return dict(status='unsupported', reason='conditional')
    if _negated(toks, masked):
        return dict(status='unsupported', reason='negative_phrasing')
    dirs = [t for i, t in enumerate(toks) if i not in masked and t in ('on', 'off')]
    if len(set(dirs)) > 1:
        return dict(status='unsupported', reason='conflicting_directions')
    other = [t for i, t in enumerate(toks) if i not in masked and t not in ('on', 'off') and t not in _CLAUSE_FILLER]
    if other:
        # Contains unrecognized words (e.g. a non-toggle action like 'open' or 'check')
        return dict(status='non_toggle')
    targets = {c for c, _, _ in spans}
    if len(targets) > 1:
        return dict(status='unsupported', reason='multiple_targets', targets=sorted(targets))
    desired = dirs[0] if dirs else last_desired
    if desired is None:
        return dict(status='non_toggle')
    return dict(status='ok', target=targets.pop(), desired=desired)


def parse_goal_sequence(goal):
    """Parse single or composite toggle goals into ordered subgoals.

    Keeps parse_goal(goal) unchanged for single-intent callers while supporting
    composite intents like 'Turn off WiFi, then enable bluetooth' or 'Turn off X, then Y'.
    Returns dict(status='ok'|'non_toggle'|'unsupported', subgoals=[...], has_non_toggle=bool, ...).
    """
    toks = _tokens(goal)
    if not toks:
        return dict(status='non_toggle', subgoals=[], has_non_toggle=False)
    spans = find_aliases(toks)
    masked = {i for _, a, b in spans for i in range(a, b)}
    if any(t in COND_TOK for i, t in enumerate(toks) if i not in masked):
        return dict(status='unsupported', reason='conditional', subgoals=[], has_non_toggle=False)
    if _negated(toks, masked):
        return dict(status='unsupported', reason='negative_phrasing', subgoals=[], has_non_toggle=False)

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(goal or '') if c and c.strip()]
    if len(clauses) <= 1:
        single = parse_goal(goal)
        if single['status'] == 'ok':
            return dict(status='ok', subgoals=[dict(target=single['target'], desired=single['desired'])],
                        has_non_toggle=False)
        if single['status'] == 'non_toggle':
            return dict(status='non_toggle', subgoals=[], has_non_toggle=False)
        return dict(single, subgoals=[], has_non_toggle=False)

    subgoals = []
    last_desired = None
    has_non_toggle = False
    for clause in clauses:
        res = parse_goal(clause)
        if res['status'] == 'non_toggle':
            inh = _parse_inherited_clause(clause, last_desired)
            if inh['status'] == 'ok':
                subgoals.append(dict(target=inh['target'], desired=inh['desired']))
                last_desired = inh['desired']
            elif inh['status'] == 'unsupported':
                return dict(inh, subgoals=[], has_non_toggle=has_non_toggle)
            else:
                ctoks = _tokens(clause)
                if any(t not in _CLAUSE_FILLER for t in ctoks):
                    has_non_toggle = True
        elif res['status'] == 'ok':
            subgoals.append(dict(target=res['target'], desired=res['desired']))
            last_desired = res['desired']
        else:
            return dict(res, subgoals=[], has_non_toggle=has_non_toggle)

    if not subgoals:
        return dict(status='non_toggle', subgoals=[], has_non_toggle=False)
    return dict(status='ok', subgoals=subgoals, has_non_toggle=has_non_toggle)


parse_subgoals = parse_goal_sequence

def row_binding(text):
    """The row's target iff its primary label IS an alias phrase (semantic-role scope)."""
    toks = _tokens(first_seg(text))
    if toks[:1] == ['use']: toks = toks[1:]
    spans = find_aliases(toks)
    if len(spans) == 1 and spans[0][1] == 0 and spans[0][2] == len(toks): return spans[0][0]
    return None

def is_confirm(text): return bool(CONFIRM.match(first_seg(text)))
def is_state_changing(text):
    low = (text or '').lower()
    return ('switch' in low) or ('toggle' in low) or is_confirm(text)

def parse_dialog_intent(texts):
    """Toggle intent of a dialog from its own window's texts. Distinct statuses:
    no_intent | unknown_target (verb+direction but unbound target, e.g. a carrier name) |
    conflict (directions or targets disagree) | ok (target, desired, source)."""
    intents = []; bad = []
    for t in texts:
        toks = _tokens(t)
        vi = next((i for i, x in enumerate(toks) if x in ('turn', 'switch', 'enable', 'disable', 'activate', 'deactivate')), None)
        if vi is None: continue
        spans = find_aliases(toks)
        masked = {i for _, a, b in spans for i in range(a, b)}
        if _negated(toks, masked) or any(x in COND_TOK for i, x in enumerate(toks) if i not in masked):
            bad.append(t); continue
        got = _intent(toks, vi)
        if got is None: continue
        desired, _ = got
        intents.append((desired, {c for c, _, _ in spans}, t))
    if bad: return dict(status='conflict', reason='dialog phrasing unsupported (negation/conditional)', source=bad[0])
    if not intents: return dict(status='no_intent')
    if len({d for d, _, _ in intents}) > 1: return dict(status='conflict', reason='dialog directions disagree')
    targets = set().union(*[a for _, a, _ in intents])
    d0 = intents[0][0]
    if not targets: return dict(status='unknown_target', direction=d0, source=intents[0][2])
    if len(targets) > 1: return dict(status='conflict', reason='dialog targets disagree', targets=sorted(targets))
    return dict(status='ok', target=targets.pop(), desired=d0, source=intents[0][2])

def gate_row(parse, text, checked=None, dialog=None):
    """-> (eligible, reason). checked: dict from a checked-state association (status ok/unknown/conflict)
    or None when no association ran. dialog: parse_dialog_intent result or None when no context."""
    target, desired = parse['target'], parse['desired']
    if is_confirm(text):
        if dialog is None: return False, 'confirm: no dialog context (fail-closed)'
        ds = dialog.get('status')
        if ds == 'ok':
            if dialog['target'] != target: return False, 'confirm: dialog target %s conflicts with goal target %s' % (dialog['target'], target)
            if dialog['desired'] != desired: return False, 'confirm: dialog turns %s, goal wants %s (conflict)' % (dialog['desired'], desired)
            return True, 'confirm: dialog intent matches goal (%s, %s)' % (target, desired)
        if ds == 'no_intent': return False, 'confirm: dialog intent unknown (fail-closed)'
        if ds == 'unknown_target': return False, 'confirm: dialog target unknown (%s)' % (dialog.get('source') or '')[:40]
        return False, 'confirm: conflicting dialog evidence (fail-closed)'
    b = row_binding(text)
    if b != target:
        return False, ('off-target state-changing row (binds %s)' % b) if b else 'off-target state-changing row (no target binding)'
    if checked is None or checked.get('status') != 'ok':
        why = 'on-target but direction unknown: no checked state'
        if checked is not None and checked.get('status') == 'conflict': why = 'on-target but checked state conflicting'
        return False, why
    cur = 'on' if checked['checked'] else 'off'
    if cur != desired:
        return True, 'on-target, currently %s, tap turns it %s: direction consistent' % (cur, desired)
    return False, 'direction mismatch: target already %s; tap would turn it %s' % (desired, 'off' if desired == 'on' else 'on')
