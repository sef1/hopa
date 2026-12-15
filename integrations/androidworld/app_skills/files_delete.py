"""Opt-in Files single-file deletion, scoped to a verified disposable emulator.

No benchmark state, grader, filesystem actions, or fuzzy filename matching.
A read-only adapter can return whether the exact regular file is present.
"""
from dataclasses import dataclass
import re

from aw_policy_p3 import NEG

PACKAGES = frozenset({'com.google.android.documentsui', 'com.android.documentsui'})
_FILE = r"[\w][\w ().-]{0,119}"
_SEG = r"[\w][\w -]{0,79}"
_PATTERNS = (
    re.compile(r'Delete the file (?P<name>.+?) from the Android filesystem located in the '
               r'(?P<folder>.+?) folder within the (?P<root>.+?) storage area\.', re.I),
    re.compile(r'Delete (?:the )?file "(?P<name>[^"]+)" from "(?P<folder>[^"]+)" '
               r'in Files on "(?P<root>[^"]+)"\.?', re.I),
)


@dataclass(frozen=True)
class Target:
    name: str
    folder: str
    root: str
    benchmark_layout: bool = False


@dataclass(frozen=True)
class PrimaryStorageBinding:
    """The configured benchmark root mapped by the emulator's read-only provider."""
    requested_root: str
    ui_title: str
    root_id: str
    document_id: str

    def matches(self, requested_root):
        return (requested_root == self.requested_root and self.root_id == 'primary'
                and self.document_id == 'primary:' and bool(re.fullmatch(_SEG, self.ui_title))
                and self.ui_title == self.ui_title.strip())


def parse(goal):
    for index, pattern in enumerate(_PATTERNS):
        m = pattern.fullmatch(goal or '')
        if m:
            name, folder, root = m.group('name', 'folder', 'root')
            if (re.fullmatch(_FILE, name) and '.' in name and not name.endswith(('.', ' '))
                    and re.fullmatch(_SEG, folder) and re.fullmatch(_SEG, root)
                    and not folder.endswith(' ') and not root.endswith(' ')):
                return Target(name, folder, root, benchmark_layout=index == 0)
    return None


def _tail(n):
    return (n.view_id_resource_name or '').split('/')[-1]


def _rect(n):
    r = n.bounds_in_screen
    return r.left, r.top, r.right, r.bottom


def _one(values):
    return values[0] if len(values) == 1 else None


def _centered(action, bounds, kind):
    if not bounds or action.get('action_type') != kind:
        return False
    x, y = action.get('x'), action.get('y')
    x0, y0, x1, y1 = bounds
    return type(x) in (int, float) and type(y) in (int, float) and x0 <= x < x1 and y0 <= y < y1


def _vertical_in_list(action, bounds):
    if action.get('action_type') != 'swipe':
        return False
    x1,y1,x2,y2 = (action.get(k) for k in ('x1','y1','x2','y2'))
    if not all(type(v) in (int,float) for v in (x1,y1,x2,y2)):
        return False
    l,t,r,b = bounds
    return (l <= x1 < r and l <= x2 < r and t <= y1 < b and t <= y2 < b
            and abs(y2-y1) >= 2*max(1,abs(x2-x1)))


class Window:
    """Visible nodes only, with structural ancestry in a single app window."""
    def __init__(self, win, pkg):
        self.id = getattr(win, 'id', None)
        self.nodes = [n for n in win.tree.nodes if n.package_name == pkg and n.is_visible_to_user]
        self.by_id = {n.unique_id: n for n in self.nodes}

    def beneath(self, node):
        stack, seen, out = list(node.child_ids), {node.unique_id}, []
        while stack:
            uid = stack.pop()
            if uid in seen:
                continue
            seen.add(uid)
            child = self.by_id.get(uid)
            if child is not None:
                out.append(child)
                stack.extend(child.child_ids)
        return out

    def ids(self, rid):
        return [n for n in self.nodes if _tail(n) == rid]

    def labeled_items(self, list_node, name):
        if list_node is None:
            return []
        return [row for row in self.beneath(list_node) if _tail(row) == 'item_root'
                and any(n.view_id_resource_name == 'android:id/title' and n.text == name
                        for n in self.beneath(row))]

    def labeled_roots(self, name):
        roots = _one(self.ids('roots_list'))
        if roots is None:
            return []
        out = []
        for item in self.beneath(roots):
            if item.is_clickable and item.is_enabled:
                titles = [n for n in self.beneath(item) if n.view_id_resource_name == 'android:id/title']
                if len(titles) == 1 and titles[0].text == name:
                    out.append(item)
        return out


class FilesDelete:
    def __init__(self, target, reader):
        self.target, self.reader = target, reader
        binding = getattr(reader, 'primary_binding', None)
        self.root_title = (binding.ui_title if isinstance(binding, PrimaryStorageBinding)
                           and binding.matches(target.root)
                           and (target.benchmark_layout or binding.ui_title == target.root) else None)
        self.present_at_start = self.read() is True
        self.last = None
        self.confirmed = False
        self.scrolls = 0
        self.used_navigation = set()
        self.long_press_ref = None
        self.last_direction = None
        self.search_anchor = None
        self.scope_source = None

    def read(self):
        try:
            value = self.reader(self.target.root, self.target.folder, self.target.name) if self.reader else None
            return value if type(value) is bool else None
        except Exception:
            return None

    def proof(self, prior=None):
        if (prior and self.last and self.last[2] == 'confirm' and len(prior) == self.last[1] + 1
                and _centered(prior[-1], self.last[3], 'click')):
            self.confirmed = True
        if self.root_title is None:
            return {'status':'unverified', 'reason':'primary_storage_binding_unverified'}
        if not self.present_at_start:
            return {'status':'unverified', 'reason':'target_not_proven_present_at_start'}
        if not self.confirmed:
            return {'status':'unverified', 'reason':'no_exact_target_confirmation_observed'}
        p = self.read()
        if p is False:
            return {'status':'verified', 'reason':'exact_target_present_then_absent'}
        if p is True:
            return {'status':'not_met', 'reason':'exact_target_still_present'}
        return {'status':'unverified', 'reason':'exact_target_post_read_unavailable'}

    def rank(self, *, candidates, scores, rows, forest, foreground, fresh, prior, step,
             settled_no_effect, hard_stop):
        self.long_press_ref = None
        old, self.last = self.last, None
        anchor, self.search_anchor = self.search_anchor, None
        self.scope_source = None
        adjacent = old is not None and step == old[0] + 1 and len(prior) == old[1] + 1
        a = prior[-1] if adjacent else {}
        if adjacent and old[2] == 'confirm' and _centered(a, old[3], 'click'):
            self.confirmed = True
        if a.get('action_type') == 'swipe':
            self.scrolls += 1

        def choose(kind, idx=None, node=None):
            if idx is None:
                idx = next((i for i, c in enumerate(candidates) if c['kind']=='finish'), None)
            out = [NEG] * len(scores)
            if idx is not None:
                out[idx] = 5e7 if kind not in ('abstain', 'complete') else 1e9
            self.last = (step, len(prior), kind, _rect(node) if node is not None else None)
            return out, kind

        def candidate(node, *, drawer=False, primary_row=False):
            if node is None or not node.is_enabled or node.is_editable:
                return None
            raw_id = node.view_id_resource_name
            matches = [r['ref'] for r in rows if r['pkg'] == foreground
                       and ((node.is_clickable and node.content_description == 'Show roots'
                             and r.get('desc') == 'Show roots' and (r['rid'] or '') == (raw_id or '')) if drawer else
                            (r['cls'] == node.class_name and (r['rid'] or '') == (raw_id or '')) if primary_row else
                            r['rid'] == raw_id)
                       and r['visible'] and r['enabled'] and r['bounds'] == _rect(node)]
            if len(matches) != 1:
                return None
            return _one([i for i,c in enumerate(candidates) if c['kind']=='node' and not c.get('editable')
                         and c.get('ref') == matches[0] and scores[i] > NEG / 2])

        if hard_stop:
            return scores, 'policy_stop'
        if self.confirmed:
            proof = self.proof()
            return choose('complete' if proof['status']=='verified' else 'abstain')
        if not self.present_at_start:
            return choose('abstain')
        if not fresh or foreground not in PACKAGES or forest is None:
            if step == 0 and fresh and foreground not in PACKAGES:
                launch = _one([i for i,c in enumerate(candidates) if c['kind']=='open_app' and scores[i] >= 1e8])
                if launch is not None:
                    return choose('open_files', launch)
            return choose('abstain')
        ws = [Window(w, foreground) for w in forest.windows]
        positive_ids = {'android:id/button1', foreground + ':id/button1'}
        negative_ids = {'android:id/button2', foreground + ':id/button2'}
        dialogs = [(w, n) for w in ws for n in w.nodes if n.view_id_resource_name in positive_ids]
        if dialogs:
            if self.root_title is None or len(dialogs) != 1 or not adjacent or old[2] != 'delete_menu' or not _centered(a, old[3], 'click'):
                return choose('abstain')
            win, button = dialogs[0]
            exact_prompt = f'Delete "{self.target.name}"?'
            # Android 13 DocumentsUI uses an ID-less TextView in a Material dialog.
            # Match the complete single-file question in the button's own window.
            messages = [n for n in win.nodes if n.class_name.endswith('TextView') and not n.is_clickable
                        and (n.text or '').startswith('Delete ')]
            # The Material button's accessibility text can expose all-caps styling.
            cancels = [n for n in win.nodes if n.view_id_resource_name in negative_ids
                       and n.is_clickable and n.is_enabled and n.text in ('Cancel','CANCEL')]
            i = candidate(button)
            if (len(messages) != 1 or messages[0].text != exact_prompt or len(cancels) != 1
                    or not button.is_clickable or button.text not in ('OK','Delete') or i is None or self.read() is not True):
                return choose('abstain')
            return choose('confirm', i, button)
        if adjacent and old[2] in ('confirm','delete_menu'):
            return choose('abstain')  # never repeat an unconfirmed destructive request
        active = [(w, _one(w.ids('dir_list'))) for w in ws if w.ids('dir_list')]
        drawers = [w for w in ws if w.ids('roots_list')]
        if drawers:
            if self.root_title is None:
                return choose('abstain')
            node = _one(drawers[0].labeled_roots(self.root_title)) if len(drawers)==1 else None
            key = 'root'
        elif len(active)==1 and active[0][1] is not None:
            w, listing = active[0]
            crumbs = [n.text for n in w.ids('breadcrumb_text')]
            menus = w.ids('action_menu_delete')
            if menus or (adjacent and old[2]=='select'):
                if self.root_title is None:
                    return choose('abstain')
                target_rows = w.labeled_items(listing, self.target.name)
                single = [n for n in w.nodes if n.text == '1 selected']
                other_counts = [n for n in w.nodes if re.fullmatch(r'[0-9]+ selected', n.text or '') and n.text != '1 selected']
                node = _one(menus)
                i = candidate(node)
                if (not adjacent or old[2]!='select' or not _centered(a, old[3], 'long_press')
                        or len(target_rows)!=1 or len(single)!=1 or other_counts or i is None
                        or (crumbs and crumbs != [self.root_title, self.target.folder])):
                    return choose('abstain')
                return choose('delete_menu', i, node)
            scope = None
            if crumbs == [self.root_title, self.target.folder]:
                scope = 'folder'
            elif crumbs == [self.root_title]:
                scope = 'root'
            if scope is not None:
                self.scope_source = 'breadcrumb'
            elif (not crumbs and adjacent and old[2].startswith('search_') and anchor is not None
                  and w.id is not None and (w.id, foreground, listing.class_name) == anchor[:3]
                  and _rect(listing)[::2] == anchor[3][::2]
                  and _vertical_in_list(a, anchor[3])):
                # Android 13 collapses the breadcrumb on an in-list swipe. Carry only
                # our previously proven location, and only across the exact bounded swipe.
                scope, self.scope_source = anchor[4], 'tracked_scroll'
            if scope == 'folder':
                matches = w.labeled_items(listing, self.target.name)
                if matches:
                    node = _one(matches)
                    i = candidate(node)
                    # DocumentsUI installs selection on the directory RecyclerView;
                    # grid/list rows can be clickable without publishing a long-click flag.
                    # This is only a selection gesture on the exact structurally bound row.
                    if i is None or not (node.is_clickable or node.is_long_clickable):
                        return choose('abstain')
                    self.long_press_ref = candidates[i]['ref']
                    return choose('select', i, node)
                return self._search(choose, candidates, scores, listing, a, settled_no_effect,
                                    window_id=w.id, foreground=foreground, scope=scope)
            if scope == 'root':
                folders = w.labeled_items(listing, self.target.folder)
                if not folders:
                    return self._search(choose, candidates, scores, listing, a, settled_no_effect,
                                    window_id=w.id, foreground=foreground, scope=scope)
                node, key = _one(folders), 'folder'
            else:
                node, key = _one([n for n in w.nodes if n.is_clickable and n.content_description == 'Show roots']), 'drawer'
        else:
            return choose('abstain')
        i = candidate(node, drawer=key == 'drawer', primary_row=key == 'root')
        if i is None or key in self.used_navigation:
            return choose('abstain')
        self.used_navigation.add(key)
        return choose('navigate_'+key, i, node)

    def _search(self, choose, candidates, scores, listing, last_action, no_effect, *, window_id, foreground, scope):
        # At most three verified-list swipes; reverse once from a settled edge.
        if not listing.is_scrollable or self.scrolls >= 3:
            return choose('abstain')
        d = self.last_direction or 'down'
        if last_action.get('action_type') == 'swipe' and no_effect:
            if d == 'up':
                return choose('abstain')
            d = 'up'
        i = _one([k for k,c in enumerate(candidates) if c['kind']=='scroll' and c.get('id')=='scroll:'+d
                  and scores[k] > NEG / 2])
        if i is None:
            return choose('abstain')
        self.last_direction = d
        self.search_anchor = (window_id, foreground, listing.class_name, _rect(listing), scope)
        return choose('search_'+d, i)
