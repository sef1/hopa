"""Bounded same-direction retry veto for Files and SMS. No actions invented."""
from aw_policy_p3 import NEG

PACKAGES = frozenset({'com.google.android.documentsui', 'com.android.documentsui',
                      'com.google.android.apps.messaging', 'com.simplemobiletools.smsmessenger'})


def signature(rows, foreground):
    if foreground not in PACKAGES:
        return None
    app = [r for r in rows if r['visible'] and r['pkg'] == foreground]
    if not any(r['scrollable'] for r in app) or not any(r['text'] for r in app):
        return None
    return foreground, tuple((r['rid'], r['cls'], r['text'], r['desc'], r['bounds']) for r in app)


def decide(candidates, scores, previous, current, action, *, settled_no_effect):
    """Veto one direction on the next decision only; keep fallbacks and stops."""
    out = list(scores)
    if not settled_no_effect or current is None or previous != current or not scores or max(scores) >= 1e8:
        return out, None
    if not action or action.get('action_type') != 'swipe':
        return out, None
    coords = [action.get(k) for k in ('x1', 'y1', 'x2', 'y2')]
    if not all(type(x) in (int, float) for x in coords):
        return out, None
    x1, y1, x2, y2 = coords
    # Horizontal gestures and unknown/diagonal motions are deliberately out of scope.
    if abs(y2-y1) < 2 * max(1, abs(x2-x1)):
        return out, None
    direction = 'scroll:down' if y2 < y1 else 'scroll:up'
    indices = [i for i, c in enumerate(candidates) if c.get('kind') == 'scroll' and c.get('id') == direction]
    if not indices or not any(s > NEG / 2 for i, s in enumerate(scores) if i not in indices):
        return out, None
    for i in indices:
        out[i] = NEG
    return out, direction
