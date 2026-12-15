"""Goal-scoped, read-only postconditions for HOPA. No action or score API."""
from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Goal:
    skill: str
    name: str = ''
    phone: str = ''
    desired: bool = False


@dataclass(frozen=True)
class Evidence:
    # live caller takes this monotonic timestamp BEFORE beginning the read.
    started: float
    episode: str
    value: object


@dataclass(frozen=True)
class Verdict:
    status: str
    reason: str


def _name(s):
    return ' '.join(unicodedata.normalize('NFC', s).casefold().split()) if isinstance(s, str) else ''


def _phone(s):
    if not isinstance(s, str) or not re.fullmatch(r'\+?[0-9().\- ]+', s):
        return ''
    return ''.join(c for c in s if c in '0123456789')


def goal_skill(text):
    # Narrow grammar by design. Drafts, compound goals and ambiguous requests do not dispatch.
    m = re.fullmatch(r'Create a new contact for ([^.!?\r\n]+)\. Their number is (\+?[0-9().\- ]+)\.', text.strip(), re.I)
    if m and len(_phone(m[2])) >= 7 and _name(m[1]):
        return Goal('contacts.save', _name(m[1]), _phone(m[2]))
    m = re.fullmatch(r'turn\s+(?:(on|off)\s+wi[\-\u2011 ]?fi|wi[\-\u2011 ]?fi\s+(on|off))[.!]?', text.strip(), re.I)
    if m:
        return Goal('settings.wifi', desired=(m[1] or m[2]).lower() == 'on')
    return None


def _snapshot(read, episode, low, high):
    return isinstance(read, Evidence) and read.episode == episode and low <= read.started <= high


def _contact_rows(value):
    if not isinstance(value, dict) or not isinstance(value.get('rows'), (list, tuple)):
        return None
    ids = value.get('contacts')
    if not isinstance(ids, (list, tuple)) or not all(_id(rid) for rid in ids) or len(set(ids)) != len(ids):
        return None
    rows = []
    for row in value['rows']:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return None
        rid, name, number = row
        if rid not in ids or not isinstance(name, str) or not isinstance(number, str):
            return None
        rows.append((rid, (_name(name), _phone(number))))
    return set(ids), rows


def _id(s):
    return isinstance(s, str) and s.isascii() and s.isdecimal()


def verified(goal, *, episode, begin, stop, now, after=None, before=None, max_read_age=5):
    """Turn loop termination into a separate verdict. Never override HOPA's stop or an external grader."""
    if goal is None:
        return Verdict('not_applicable', 'unsupported_goal')
    if not begin <= stop <= now or not _snapshot(after, episode, stop, now) or now - after.started > max_read_age:
        return Verdict('unverified', 'missing_or_stale_post_read')
    if goal.skill == 'contacts.save':
        if not _snapshot(before, episode, begin, stop):
            return Verdict('unverified', 'missing_pre_read')
        pre, post = _contact_rows(before.value), _contact_rows(after.value)
        if pre is None or post is None:
            return Verdict('unverified', 'contacts_read_unavailable_or_malformed')
        pre_ids, pre_rows = pre
        _, post_rows = post
        required = (goal.name, goal.phone)
        exact_post = [rid for rid, info in post_rows if info == required]
        # One row carrying both values is not enough if it was already present, or if
        # repeated Save created duplicates. This is a CREATE assertion, not an EXISTS test.
        if not exact_post:
            return Verdict('not_met', 'no_exact_persisted_contact')
        if len(exact_post) != 1 or any(info == required for _, info in pre_rows):
            return Verdict('unverified', 'duplicate_or_preexisting_match')
        if exact_post[0] in pre_ids:
            return Verdict('unverified', 'existing_contact_changed')
        return Verdict('verified', 'new_persisted_contact_matches')
    if goal.skill == 'settings.wifi':
        if not isinstance(after.value, dict):
            return Verdict('unverified', 'wifi_read_unavailable')
        raw, ui = after.value.get('wifi_on'), after.value.get('switch')
        system = {'0': False, '1': True, '2': True}.get(raw.strip()) if isinstance(raw, str) else None
        if system is None or type(ui) is not bool:
            return Verdict('unverified', 'wifi_read_unavailable')
        if system != ui:
            return Verdict('unverified', 'wifi_ui_system_disagree')
        if system != goal.desired:
            return Verdict('not_met', 'wifi_in_opposite_state')
        return Verdict('verified', 'wifi_ui_and_system_agree')
    return Verdict('not_applicable', 'unsupported_skill')
