#!/usr/bin/env python3
"""Full-forest context for the controller, bound by node identity, not geometry over packages.

Node identity: forest nodes are keyed (window_id, unique_id); child_ids give ancestry inside
a window. label_for_id: this node LABELS that node (AccessibilityNodeInfo.getLabelFor).
labeled_by_id: this node IS LABELLED BY that node (getLabeledBy). Verified against the
recorded obs04 forest (row uid 7 -> children 16 'Use SIM' switch_text, 17 switch_widget).

confirm_context: the dialog text for a confirm control comes ONLY from the window containing
that control's own node. Preferred identity is the candidate's forest uid (from the recorded
rec chain); text+class+bounds are consistency checks. Supplied bounds that match nothing are
stale evidence: status not_found, never a silent text-only fallback. Multiple identical
controls (same or different windows) are 'ambiguous', never collapsed.

checked_state: associates exactly one checkable node (is_checkable required; class name alone
carries no state semantics) with the candidate ROW node: checkable descendants of the row
inside the row's own window, else label linkage (correct direction) inside the same window.
Zero associations: unknown. More than one: ambiguous (never consensus). Background/overlay
windows are never consulted: everything is scoped to the row's window."""
TEXT_F = ('text', 'content_description', 'hint_text', 'tooltip_text')

def load_forest(path):
    from android_env.proto.a11y import android_accessibility_forest_pb2 as fp
    f = fp.AndroidAccessibilityForest(); f.ParseFromString(open(path, 'rb').read()); return f

def _tok(s):
    import re
    s = (s or '').lower().replace('‑', '-')
    return ' '.join(t for t in re.split(r'[^a-z0-9]+', s) if t)

def _own_text(n):
    return ' | '.join(str(getattr(n, f)) for f in TEXT_F if getattr(n, f, ''))

class ForestCtx:
    def __init__(self, forest):
        self.windows = list(forest.windows)
        self.by_win = {w.id: w for w in self.windows}
        self.nodes = [(w, n) for w in self.windows for n in w.tree.nodes]
        self._kids = {(w.id, n.unique_id): list(n.child_ids) for w in self.windows for n in w.tree.nodes}
        self._by_key = {(w.id, n.unique_id): n for w in self.windows for n in w.tree.nodes}

    @staticmethod
    def _rect(r): return (r.left, r.top, r.right, r.bottom)

    def _node_by_uid(self, uid, window_id=None):
        hits = [n for (w, n) in self.nodes if n.unique_id == uid and (window_id is None or w.id == window_id)]
        return hits

    def _descendants(self, node):
        out, stack = [], list(self._kids.get((node.window_id, node.unique_id), []))
        while stack:
            u = stack.pop()
            ch = self._by_key.get((node.window_id, u))
            if ch is None: continue
            out.append(ch)
            stack.extend(self._kids.get((node.window_id, u), []))
        return out

    def _window_texts(self, w):
        texts = []
        for n in w.tree.nodes:
            if not n.is_visible_to_user: continue
            if n.is_clickable or n.is_long_clickable or n.is_editable or n.is_scrollable: continue
            own = _own_text(n)
            if not own: continue
            texts.append(dict(text=own[:200], source='own_noninteractive', cls=(n.class_name or '').split('.')[-1],
                              rid=(n.view_id_resource_name or '').split('/')[-1], window_id=w.id, uid=n.unique_id))
        return texts

    def confirm_context(self, text, cls=None, bounds=None, uid=None, window_id=None):
        want = _tok(text)
        if uid is not None:
            hits = self._node_by_uid(uid, window_id)
            if not hits: return dict(status='not_found', reason='no forest node with the candidate uid %s' % uid)
            n = hits[0]
            if not n.is_visible_to_user or not n.is_clickable:
                return dict(status='conflict', reason='bound node uid %s is not a visible clickable control' % uid)
            if _tok(n.text) != want:
                return dict(status='conflict', reason='bound node uid %s text %r != candidate %r (stale identity)' % (uid, (n.text or '')[:30], (text or '')[:30]))
            w = self.by_win.get(n.window_id)
            return dict(status='ok', window_id=w.id, window_type=int(w.window_type), pkg=n.package_name,
                        control_uid=n.unique_id, identity='uid', texts=self._window_texts(w))
        matches = [n for (w, n) in self.nodes
                   if n.is_visible_to_user and n.is_clickable and _tok(n.text) == want
                   and (not cls or (n.class_name or '').split('.')[-1].lower() == cls.lower())]
        if bounds is not None:
            matches = [n for n in matches if self._rect(n.bounds_in_screen) == tuple(bounds)]
            if not matches: return dict(status='not_found', reason='no node matches the supplied bounds (stale identity evidence)')
        if not matches: return dict(status='not_found', reason='confirm control not in forest')
        wids = {n.window_id for n in matches}
        if len(wids) > 1: return dict(status='ambiguous', reason='confirm control in %d windows' % len(wids), windows=sorted(wids))
        if len(matches) > 1: return dict(status='ambiguous', reason='%d identical confirm controls in window %s' % (len(matches), matches[0].window_id))
        n = matches[0]; w = self.by_win.get(n.window_id)
        return dict(status='ok', window_id=w.id, window_type=int(w.window_type), pkg=n.package_name,
                    control_uid=n.unique_id, identity='text+bounds' if bounds is not None else 'text', texts=self._window_texts(w))

    def _row_node(self, uid, bounds, window_id=None):
        if uid is not None:
            hits = self._node_by_uid(uid, window_id)
            return (hits[0], None) if hits else (None, 'no forest node with the row uid %s' % uid)
        if bounds is not None:
            hits = [n for (w, n) in self.nodes if n.is_visible_to_user and self._rect(n.bounds_in_screen) == tuple(bounds)
                    and (window_id is None or n.window_id == window_id)]
            if not hits: return None, 'no forest node with the row bounds (stale identity evidence)'
            if len(hits) > 1: return None, '%d forest nodes share the row bounds' % len(hits)
            return hits[0], None
        return None, 'no row identity supplied'

    def _assoc_checkables(self, row, label=None):
        """Checkable nodes (is_checkable required) associated with the row, inside the row's window only."""
        win_nodes = [n for (w, n) in self.nodes if w.id == row.window_id and n.is_visible_to_user and n.is_checkable]
        assoc = [n for n in self._descendants(row) if n.is_visible_to_user and n.is_checkable]
        method = 'ancestry' if assoc else None
        if not assoc and label:
            want = _tok(label)
            # the label node may be a sibling of the row, not a descendant: search the row's window
            for (w, ln) in self.nodes:
                if w.id != row.window_id or not ln.is_visible_to_user or _tok(ln.text) != want: continue
                assoc.extend(n for n in win_nodes if n.labeled_by_id == ln.unique_id or ln.label_for_id == n.unique_id)
            if assoc: method = 'label_link'
        return assoc, method

    def row_checkables(self, uid=None, bounds=None, label=None, window_id=None):
        """State-changing detection support: (status, assoc, method, row)."""
        row, err = self._row_node(uid, bounds, window_id)
        if row is None: return dict(status='unknown', reason=err, count=0)
        assoc, method = self._assoc_checkables(row, label)
        return dict(status='ok', count=len(assoc), method=method, row_uid=row.unique_id, window_id=row.window_id,
                    assoc_uids=[n.unique_id for n in assoc])

    def checked_state(self, label=None, bounds=None, uid=None, window_id=None):
        row, err = self._row_node(uid, bounds, window_id)
        if row is None: return dict(status='unknown', reason=err)
        assoc, method = self._assoc_checkables(row, label)
        if not assoc: return dict(status='unknown', reason='no associated checkable node in the row window')
        if len(assoc) > 1:
            return dict(status='ambiguous', reason='%d associated checkable nodes' % len(assoc),
                        uids=[n.unique_id for n in assoc])
        n = assoc[0]
        return dict(status='ok', checked=bool(n.is_checked), method=method, window_id=n.window_id,
                    rid=(n.view_id_resource_name or '').split('/')[-1], uid=n.unique_id)
