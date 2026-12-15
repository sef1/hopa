"""Opt-in emulator-only Contacts sidecar. No fallback, rank, grader, or actions.

Call make_shadow around the existing agent's bound step method *after* task setup.
Only use it in the authorized disposable AndroidWorld AVD, never a personal device.
"""
from dataclasses import asdict
import re
import time
from uuid import uuid4
from verify_skills import Evidence, goal_skill, verified


# Two reads: IDs include contacts without a phone, then phone rows map to a contact ID.
_IDS_QUERY = ['shell', 'content', 'query', '--uri', 'content://com.android.contacts/contacts',
              '--projection', '_id']
_PHONES_QUERY = ['shell', 'content', 'query', '--uri', 'content://com.android.contacts/data/phones',
                 '--projection', 'contact_id:display_name:number']
_ID_LINE = re.compile(r'Row: [0-9]+ _id=([0-9]+)')
_PHONE_LINE = re.compile(r'Row: [0-9]+ contact_id=([0-9]+), display_name=(.*), number=(.*)')


def parse_rows(text, *, phones):
    """Unknown shell results are not empty providers; require every row to parse."""
    if not isinstance(text, str):
        return None
    if text.strip() == 'No result found.':
        return []
    rows = []
    for line in text.strip().splitlines():
        m = (_PHONE_LINE if phones else _ID_LINE).fullmatch(line.strip())
        if not m:
            return None
        rows.append(m.groups() if phones else m[1])
    return rows or None


def make_aw_contacts_reader(controller):
    from android_env.proto import adb_pb2
    from android_world.env import adb_utils

    def query(args, *, phones):
        response = adb_utils.issue_generic_request(list(args), controller, timeout_sec=2.0)
        if response.status != adb_pb2.AdbResponse.Status.OK:
            return None
        return parse_rows(response.generic.output.decode('utf-8', errors='strict'), phones=phones)

    def read():
        ids = query(_IDS_QUERY, phones=False)
        rows = query(_PHONES_QUERY, phones=True)
        if ids is None or rows is None:
            return None
        return {'contacts': ids, 'rows': rows}
    return read


def make_shadow(step, read_contacts, emit, *, clock=time.monotonic):
    """Emit only status/reason/time; preserve exact step result and action behavior."""
    def wrapped(text):
        goal = goal_skill(text)
        if goal is None or goal.skill != 'contacts.save':
            return step(text)
        episode = uuid4().hex
        begin = clock()

        def evidence():
            stamp = clock()
            try:
                value = read_contacts()
            except Exception:
                value = None
            return Evidence(stamp, episode, value)

        before = evidence()
        pre_ms = (clock() - before.started) * 1000
        result = step(text)
        stop = clock()
        after = evidence()
        now = clock()
        verdict = verified(goal, episode=episode, begin=begin, stop=stop, now=now, before=before, after=after)
        emit({'skill': goal.skill, **asdict(verdict), 'before_ms': round(pre_ms, 3),
              'after_ms': round((now - after.started) * 1000, 3)})
        return result
    return wrapped
