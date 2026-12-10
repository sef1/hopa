"""Offline candidate builder from the RAW accessibility forest (not AW's leaf-flattened list).
Rule (target independent; no label, goal or evaluator input):
  C1 candidate = visible node, non-empty clipped bbox, any of clickable/long-clickable/editable/scrollable.
  C2 text = training string (own text|content_description|hint|tooltip|rid-last-segment), identical to
     hopa_exp1/01_prep.py node_text, when non-empty.   [text_source=own]
  C3 if the node has no own VISIBLE text (it may still have a resource id): visible descendant text (tree order,
     not crossing into other interactable subtrees), joined ' | ', placed where own text goes, then the rid.
                                                         [text_source=desc]  <- DEPARTURE from training
  C4 still empty: excluded and LISTED in 'excluded' (textless_icon), never silently dropped.
Tap point = center of the clipped bbox of the candidate itself."""
SW, SH = 1080, 2400
TEXT_F = ('text', 'content_description', 'hint_text', 'tooltip_text')
def _own(n):
    p = [str(getattr(n, f)) for f in TEXT_F if getattr(n, f, '')]
    return ' | '.join(p)
def _train_text(n):
    t = _own(n); r = getattr(n, 'view_id_resource_name', '')
    return ' | '.join([x for x in (t, r.split('/')[-1] if r else '') if x])
def _inter(n): return n.is_clickable or n.is_long_clickable or n.is_editable or n.is_scrollable
def _is_seekbar(n): return 'seekbar' in (getattr(n, 'class_name', '') or '').lower()
def _clip(n, sw=None, sh=None):
    sw = sw or SW; sh = sh or SH
    r = n.bounds_in_screen; return (max(r.left, 0), max(r.top, 0), min(r.right, sw), min(r.bottom, sh))
ANOM = {}
def build(forest, size=None):
    ANOM.clear(); ANOM.update(cycle_nodes=0, revisit=0, multi_parent=0, max_depth=0)
    sw, sh = size or (SW, SH)
    cands, excluded = [], []
    for wi, w in enumerate(forest.windows):
        nodes = list(w.tree.nodes); byid = {n.unique_id: n for n in nodes}
        parent = {}
        for n_ in nodes:
            for c_ in n_.child_ids:
                if c_ in parent and parent[c_] != n_.unique_id: ANOM['multi_parent'] += 1
                parent.setdefault(c_, n_.unique_id)
        def depth_of(u):
            d_ = 0; seen_ = set()
            while u in parent and u not in seen_: seen_.add(u); u = parent[u]; d_ += 1
            if u in parent and u in seen_: ANOM['cycle_nodes'] += 1
            ANOM['max_depth'] = max(ANOM['max_depth'], d_)
            return d_
        def desc(n):
            # iterative pre-order walk (same order as the earlier recursive version); a visited set guards against cycles
            out = []; stack = [iter(n.child_ids)]; seen = {n.unique_id}
            while stack:
                c = next(stack[-1], None)
                if c is None: stack.pop(); continue
                ch = byid.get(c)
                if c in seen: ANOM['revisit'] += 1; continue
                if ch is None or not ch.is_visible_to_user: continue
                if _inter(ch): continue
                seen.add(c); t = _own(ch)
                if t: out.append(t)
                stack.append(iter(ch.child_ids))
            return out
        for n in nodes:
            if not n.is_visible_to_user or (not _inter(n) and not _is_seekbar(n)): continue
            b = _clip(n, sw, sh)
            if b[2] <= b[0] or b[3] <= b[1]: continue
            vis = _own(n); rid = (n.view_id_resource_name or '').split('/')[-1]; src = 'own'
            if not vis:
                d = desc(n)
                if d: vis = ' | '.join(d); src = 'desc'
            t = ' | '.join([x for x in (vis, rid) if x])
            if not t:
                if _is_seekbar(n):
                    # Retain a SeekBar even when textless/non-interactable: the slider rule
                    # identifies it by class_name, not text, so it must reach self.dev.els.
                    t = 'seekbar'
                else:
                    excluded.append(dict(reason='textless_icon', uid=f'{wi}:{n.unique_id}', cls=n.class_name.split('.')[-1], bbox=b)); continue
            cands.append(dict(nid=int(n.unique_id), pid=int(parent.get(n.unique_id, -1)), dp=depth_of(n.unique_id), wt=int(w.window_type), uid=f'{wi}:{n.unique_id}', text=t[:200], vis=vis, own={f: (getattr(n, f, '') or None) for f in TEXT_F}, rid_full=n.view_id_resource_name or '', pkg=n.package_name, full_cls=n.class_name,
                              long_clickable=bool(n.is_long_clickable), enabled=bool(n.is_enabled), checked=bool(n.is_checked), focused=bool(n.is_focused),
                              text_source=src, cls=n.class_name.split('.')[-1], bbox=b,
                              tap=((b[0]+b[2])//2, (b[1]+b[3])//2), clickable=bool(n.is_clickable),
                              editable=bool(n.is_editable), scrollable=bool(n.is_scrollable)))
    return cands, excluded
def hit(cands, x, y):
    c = [(i, (b[2]-b[0])*(b[3]-b[1])) for i, k in enumerate(cands) for b in [k['bbox']] if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
    return min(c, key=lambda p: p[1])[0] if c else -1
