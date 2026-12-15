"""Markor create-note skill. Uses only explicit intent and visible app evidence."""
import re
from dataclasses import dataclass

from aw_policy_p3 import NEG
from app_verification.verify_skills import Evidence, Verdict

PKG = 'net.gsantner.markor'
EDITOR = PKG + ':id/document__fragment__edit__highlighting_editor'
SAVE = PKG + ':id/action_save'
DIALOG_NAME = PKG + ':id/new_file_dialog__name'
DIALOG_EXT = PKG + ':id/new_file_dialog__ext'
POSITIVE_BUTTON = 'android:id/button1'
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


def _unique(rows, rid, *, editable):
    hits = [r for r in rows if r['pkg'] == PKG and r['rid'] == rid and
            r['visible'] and r['enabled'] and r['editable'] == editable]
    return hits[0] if len(hits) == 1 and isinstance(hits[0]['text'], str) else None


def bound_editor(goal, rows, foreground, *, creation_bound=False):
    if not goal or foreground != PKG:
        return None
    # Do not rebind while the creation dialog (or another overlay exposing its fields) is still present.
    if creation_bound and any(r['pkg'] == PKG and r['visible'] and r['rid'] in (DIALOG_NAME, DIALOG_EXT) for r in rows):
        return None
    if not creation_bound and not any(r['pkg'] == PKG and r['visible'] and not r['editable']
               and r['cls'].endswith('TextView') and r['text'] == goal.name for r in rows):
        return None
    return _unique(rows, EDITOR, editable=True)


def _ok_label(text):
    return (text or '').split(' | ', 1)[0].strip().casefold() == 'ok'


def _hit(action, bounds):
    if not bounds or action.get('action_type') != 'click':
        return False
    x, y = action.get('x'), action.get('y')
    x0, y0, x1, y1 = bounds
    return type(x) in (int, float) and type(y) in (int, float) and x0 <= x < x1 and y0 <= y < y1


@dataclass(frozen=True)
class _CreationFrame:
    step: int
    prior_len: int
    goal: Goal
    dialog_name: str | None
    confirm: tuple | None
    opened: bool


class CreationTrack:
    """Bind a titleless editor only via an adjacent, observed create-file transaction."""
    def __init__(self):
        self.last = None
        self.bound = False
        self.just_opened = False

    def observe(self, goal, rows, foreground, prior, *, fresh, step):
        old = self.last
        valid = fresh and goal is not None and foreground == PKG
        if valid and old is not None and (step, len(prior), goal) == (old.step, old.prior_len, old.goal):
            return  # the pre-rank commit check and score pass use the same observation
        self.bound = self.just_opened = False
        self.last = None
        if not valid:
            return
        adjacent = old is not None and step == old.step + 1 and len(prior) == old.prior_len + 1 and goal == old.goal
        act = prior[-1] if adjacent else {}
        name = _unique(rows, DIALOG_NAME, editable=True)
        ext = _unique(rows, DIALOG_EXT, editable=True)
        ok = _unique(rows, POSITIVE_BUTTON, editable=False)
        confirm = None
        in_creation_dialog = name is not None and ext is not None and ok is not None and _ok_label(ok['text'] or ok['desc'])
        if in_creation_dialog:
            name_text, ext_text = name['text'], ext['text']
            # Markor 146 builds the filename from the visible name + extension controls.
            # Reject unknown formats, mismatches, or an unchanged prefilled name.
            exact = bool(name_text and name_text + ext_text == goal.name)
            typed_name = exact and adjacent and old.dialog_name is not None and old.dialog_name != name_text and (
                act.get('action_type') == 'input_text' and act.get('text') == name_text)
            if typed_name:
                confirm = ok['bounds']
        editor = bound_editor(goal, rows, foreground, creation_bound=True)
        if adjacent and editor is not None:
            self.just_opened = editor['text'] == '' and _hit(act, old.confirm)
            # Only carry this titleless binding over the intended immediate body entry.
            self.bound = self.just_opened or (old.opened and act.get('action_type') == 'input_text'
                                           and act.get('text') == goal.body)
        self.last = _CreationFrame(step, len(prior), goal, name['text'] if in_creation_dialog else None,
                                   confirm, self.just_opened)


def creation_ok_is_not_save(goal, rows, foreground, last_tap, prior, *, creation_bound=False):
    # The baseline commit rule treats OK after typing as a terminal action.
    # Only relax that heuristic on the next settled screen after an OK click,
    # with the specific requested blank editor now visible.
    e = bound_editor(goal, rows, foreground, creation_bound=creation_bound)
    return bool(e and not e['text'] and _ok_label(last_tap)
                and prior and prior[-1].get('action_type') == 'click')


def decide(goal, candidates, rows, scores, *, foreground, creation_bound=False):
    """Return adjusted scores, targeted text offers, and a privacy-safe status.

    Only a blank, precisely bound editor with a viable rank slot can get a
    text offer. Nonempty text is never blindly overwritten.
    """
    original = list(scores)
    if not goal or foreground != PKG or len(scores) != len(candidates) or not scores or max(scores) >= 1e8:
        return original, {}, 'inactive'
    editor = bound_editor(goal, rows, foreground, creation_bound=creation_bound)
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
