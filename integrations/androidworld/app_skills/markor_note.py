"""Markor create-note skill. Uses only explicit intent and visible app evidence."""
import re
from dataclasses import dataclass

from aw_policy_p3 import NEG
from app_verification.verify_skills import Evidence, Verdict

PKG = 'net.gsantner.markor'
EDITOR = PKG + ':id/document__fragment__edit__highlighting_editor'
SAVE = PKG + ':id/action_save'
PROMOTE = 5e7

# The colon introduces literal body text. The quoted form also supports a short
# natural request. Reject paths: the skill only handles a single named note.
_CREATE = re.compile(
    r'(?:please )?(?:create|write|make) (?:a )?(?:new )?note in markor '
    r'(?:named|called|titled) (?P<name>[^\r\n]+?) '
    r'(?:with (?:the following text|body|text):[ \t]?)(?P<body>[\s\S]+)', re.I,
)
_NAME = re.compile(r'[\w][\w .-]{0,119}', re.UNICODE)


@dataclass(frozen=True)
class Goal:
    name: str
    body: str


def parse_create_goal(text):
    m = _CREATE.fullmatch((text or '').lstrip())
    if not m:
        return None
    name, body = m['name'].strip(), m['body']
    if len(name) >= 2 and (name[0], name[-1]) in [("'", "'"), ('"', '"'), ('“', '”')]:
        name = name[1:-1]
    if not _NAME.fullmatch(name) or name.endswith(('.', ' ')) or not body.strip():
        return None
    return Goal(name, body)


def normalize_line_endings(text):
    return text.replace('\r\n', '\n')


def bound_editor(goal, rows, foreground):
    if not goal or foreground != PKG:
        return None
    if not any(r['pkg'] == PKG and r['visible'] and not r['editable']
               and r['cls'].endswith('TextView') and r['text'] == goal.name for r in rows):
        return None
    editors = [r for r in rows if r['pkg'] == PKG and r['rid'] == EDITOR and
               r['editable'] and r['visible'] and r['enabled']]
    return editors[0] if len(editors) == 1 and isinstance(editors[0]['text'], str) else None


def creation_ok_is_not_save(goal, rows, foreground, last_tap, prior):
    # The baseline commit rule treats OK after typing as a terminal action.
    # Only relax that heuristic on the next settled screen after an OK click,
    # with the specific requested blank editor now visible.
    e = bound_editor(goal, rows, foreground)
    return bool(e and not e['text'] and (last_tap or '').split(' | ', 1)[0].strip().casefold() == 'ok'
                and prior and prior[-1].get('action_type') == 'click')


def decide(goal, candidates, rows, scores, *, foreground):
    """Return adjusted scores, targeted text offers, and a privacy-safe status.

    Only a blank, precisely bound editor with a viable rank slot can get a
    text offer. Nonempty text is never blindly overwritten.
    """
    original = list(scores)
    if not goal or foreground != PKG or len(scores) != len(candidates) or not scores or max(scores) >= 1e8:
        return original, {}, 'inactive'
    editor = bound_editor(goal, rows, foreground)
    if editor is None:
        return original, {}, 'document_or_editor_not_bound'
    if normalize_line_endings(editor['text']) == normalize_line_endings(goal.body):
        return original, {}, 'body_complete'
    by_ref = {r['ref']: r for r in rows}
    new, offer = list(scores), {}
    for i, c in enumerate(candidates):
        ref = c.get('ref')
        r = by_ref.get(ref)
        if r and r['pkg'] == PKG and r['rid'] == SAVE and c['kind'] == 'node':
            new[i] = NEG
        elif (c['kind'] == 'node' and ref == editor['ref'] and c.get('editable') is True
              and editor['text'] == '' and editor['has_bounds'] and scores[i] > NEG / 2):
            new[i] = max(scores[i], PROMOTE)
            offer[ref] = goal.body
    # A nonempty wrong body cannot safely be fixed by typing at the editor's
    # center. Withhold generic text proposals for this editor too.
    if not offer:
        for i, c in enumerate(candidates):
            if c['kind'] == 'node' and c.get('ref') == editor['ref']:
                new[i] = NEG
    return new, offer, 'fill_blank_editor' if offer else 'incomplete_body_no_safe_replacement'


def verified(goal, *, episode, begin, stop, now, before=None, after=None):
    """Fresh named-note snapshots: {filename: content}. Never calls the grader."""
    if not goal:
        return Verdict('not_applicable', 'unsupported_goal')
    if not (isinstance(before, Evidence) and isinstance(after, Evidence) and
            before.episode == after.episode == episode and
            begin <= before.started < stop <= after.started <= now and now - after.started <= 5):
        return Verdict('unverified', 'missing_or_stale_evidence')
    if any(not isinstance(e.value, dict) or not all(isinstance(k, str) and isinstance(v, str)
               for k, v in e.value.items()) for e in (before, after)):
        return Verdict('unverified', 'malformed_evidence')
    if goal.name in before.value:
        return Verdict('unverified', 'preexisting_note')
    if goal.name not in after.value:
        return Verdict('not_met', 'requested_file_absent')
    if normalize_line_endings(after.value[goal.name]) != normalize_line_endings(goal.body):
        return Verdict('not_met', 'persisted_body_mismatch')
    return Verdict('verified', 'new_file_and_body_match')
