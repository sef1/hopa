"""Shared controller adapter. The option is off unless explicitly enabled."""
import os
import time

from app_verification.verify_skills import Evidence

from . import markor_note, scroll_recovery


def enabled():
    return (os.environ.get('HOPA_APP_SKILLS') == '1' and
            os.environ.get('HOPA_SKILLS_ALL_OFF') != '1')


def rows_from_elements(elements):
    out = []
    for i, e in enumerate(elements):
        b = e.bbox_pixels
        out.append(dict(ref=f'i{i}', pkg=e.package_name, rid=e.resource_id,
                        cls=e.class_name or '', text=e.text if e.text is not None else '',
                        desc=e.content_description, editable=bool(e.is_editable),
                        scrollable=bool(e.is_scrollable), visible=bool(e.is_visible),
                        enabled=bool(e.is_enabled), has_bounds=bool(b and b.x_max > b.x_min and b.y_max > b.y_min),
                        bounds=(b.x_min,b.y_min,b.x_max,b.y_max) if b else None))
    return out


class AppSkills:
    """One instance per controller episode. Never sends commands to the device."""
    def __init__(self):
        self.signature = None
        self.prior_len = None
        self.step = None
        self.offer = {}
        self.markor_creation = markor_note.CreationTrack()

    def suppress_commit(self, goal, rows, foreground, last_tap, prior, *, fresh, step=None):
        parsed = markor_note.parse_create_goal(goal)
        if step is not None:
            self.markor_creation.observe(parsed, rows, foreground, prior, fresh=fresh, step=step)
        return fresh and markor_note.creation_ok_is_not_save(
            parsed, rows, foreground, last_tap, prior, creation_bound=step is not None and self.markor_creation.just_opened)

    def rank(self, *, goal, step, candidates, scores, rows, foreground, prior, fresh, settled_no_effect):
        self.offer = {}
        parsed = markor_note.parse_create_goal(goal)
        self.markor_creation.observe(parsed, rows, foreground, prior, fresh=fresh, step=step)
        current = scroll_recovery.signature(rows, foreground) if fresh else None
        previous = self.signature
        have_action = self.prior_len is not None and len(prior) == self.prior_len + 1
        consecutive = self.step is not None and step == self.step + 1
        self.prior_len, self.signature, self.step = len(prior), current, step
        if not fresh:
            return list(scores), {'status': 'invalid_observation'}
        out, self.offer, status = markor_note.decide(parsed, candidates, rows, scores, foreground=foreground,
                                                     creation_bound=self.markor_creation.bound)
        out, blocked = scroll_recovery.decide(candidates, out, previous, current,
                                             prior[-1] if have_action and consecutive else None,
                                             settled_no_effect=settled_no_effect)
        return out, {'markor': status, 'scroll_veto': blocked}

    def text(self, ref):
        return self.offer.pop(ref, None)


class MarkorProof:
    """Optional per-episode shadow check. Reader receives only the safe basename.

    The disposable emulator adapter must distinguish missing ({}) from failure
    (None), return {name: UTF-8 text} on existence and enforce its own timeout.
    Do not pass a reader for a real phone. Only status/reason reach the caller.
    """
    def __init__(self, goal, reader=None, clock=time.monotonic):
        self.goal = markor_note.parse_create_goal(goal)
        self.reader = reader
        self.clock = clock
        self.begin = clock()
        self.episode = object()
        self.before = self._read()

    def _read(self):
        if self.goal is None or self.reader is None:
            return None
        started = self.clock()
        try:
            value = self.reader(self.goal.name)
            if isinstance(value, dict):
                value = dict(value)
        except Exception:
            value = None
        return Evidence(started, self.episode, value)

    def finish(self):
        if self.goal is None:
            return None
        if self.reader is None:
            return {'status': 'unverified', 'reason': 'emulator_note_reader_not_configured'}
        stop = self.clock()
        after = self._read()
        v = markor_note.verified(self.goal, episode=self.episode, begin=self.begin,
                                 before=self.before, stop=stop, after=after, now=self.clock())
        return {'status': v.status, 'reason': v.reason}
