#!/usr/bin/env python3
"""skill v1 (offline-tested): generic, target-free controller skills. NEW FILE; skill_v0 / p3 / p4 untouched.

Pure logic, no I/O, no android imports. Applied AFTER ranker + p3 tiers + p4 guard (+ skill_v0 on Settings toggle
goals). Skills only SET NEG (veto) or RAISE a score (promote, max()). They never restore a score a lower layer blocked
(apply_v1 refuses to promote anything already <= NEG/2), never read AndroidWorld's task checker, never type text.

Shapes (verified from aw_policy_p3 / skill_v0 / the recorded rank_step line):
  candidate: dict(kind, ref) for nodes ('i4'); dict(kind, id) for fixed rows: scroll ids 'scroll:up|down|left|right',
             kinds back, home, open_app, finish. finish is rule-only in p3: it is positive ONLY at forced tiers
             (cap, no-change, commit, empty tree) with score >= 1e9. So v1 never vetoes finish (that would break the cap).
  row:       dict(text=node_text, ref, cls, bounds, uid); node_text is 'label | description' (first_seg = label).
p3 tiers: finish 1e9/1e10 > open_app 1e8 > checkpoint scores (about -20..0). v1 promotions sit between.

Skills:
  dialog_policy    confirm vs cancel by goal polarity, plus an unrelated-destructive-dialog confirm veto
  scroll_to_find   promote 'scroll:down' when no visible row shares a goal token (bounded count)
  delete_verify    named target absent from a fresh non-empty tree, no dialog, list screen => holds => finish promoted
  loop breaker     veto a node label already tapped twice on the same screen signature
Not claimed: any of this works on a real app. Not built: delete goals that name no item (newest / all / duplicates).
"""
import re

import app_skills

NEG = -1e30
SCROLL_PROMOTE = 5e7     # above checkpoint scores, below open_app 1e8 and all p3 finish tiers
FINISH_PROMOTE = 5e8     # same as skill_v0.FINISH_PROMOTE_SCORE; below p3 forced finish 1e9
MAX_SCROLLS = 10
REPEAT_WINDOW = 5
REPEAT_TAPS = 2          # a third tap of the same label on the same screen is vetoed

STOP = set("the a an to of in on at and or for from with my this that it is are be me please app new all any "
           "then also into out up down by as your our named called titled".split())
DELETE_VERBS = ("delete", "remove", "erase", "clear")
CREATE_VERBS = ("create", "add", "save", "new", "record", "make")
CONFIRM_LABELS = ("delete", "remove", "ok", "yes", "confirm", "continue", "clear", "erase", "allow")
CANCEL_LABELS = ("cancel", "no", "discard", "dismiss", "not now", "don't allow", "deny")

_DND_PHRASE_RE = re.compile(r"\bdo\s+not\s+disturb\b", re.I)
_NEG_CLAUSE_RE = re.compile(r"\b(?:do\s+not|don['’]t|never)\b([^.?!;\n]*)", re.I)
_COMMIT_ACTION_VERBS = ("save", "submit", "start", "send", "confirm")
_NEG_VERB_RE = re.compile(r"\b(" + "|".join(_COMMIT_ACTION_VERBS) + r")\b", re.I)
_NEG_LABEL_PREFIX_RE = re.compile(r"^(?:do\s+not|don['’]t|never|cancel|discard)\b", re.I)


def prohibited_commit_verbs(goal):
    """Return lowercase commit/action verbs prohibited by a negative clause in `goal`."""
    cleaned = _DND_PHRASE_RE.sub(" ", goal or "")
    verbs = set()
    for m in _NEG_CLAUSE_RE.finditer(cleaned):
        for vm in _NEG_VERB_RE.finditer(m.group(1)):
            verbs.add(vm.group(1).lower())
    return verbs


def matches_prohibited_commit(text, verbs):
    """True if a control's label matches one of `verbs` and is not itself a negative/cancel label."""
    if not verbs:
        return False
    lab = _norm(first_seg(text))
    if not lab or _NEG_LABEL_PREFIX_RE.search(lab):
        return False
    return any(re.search(rf"\b{re.escape(v)}\b", lab) for v in verbs)


def _norm(s):
    return " ".join((s or "").lower().replace("\u2011", "-").split())


def first_seg(t):
    return (t or "").split(" | ")[0].strip()


def goal_tokens(goal):
    ws = re.findall(r"[a-z0-9']+", _norm(goal))
    return [w for w in ws if w not in STOP and len(w) > 1]


def goal_verb(goal):
    g = _norm(goal)
    for v in DELETE_VERBS:
        if re.search(r"\b%s\b" % v, g):
            return "delete"
    for v in CREATE_VERBS:
        if re.search(r"\b%s\b" % v, g):
            return "create"
    return "other"


def named_target(goal):
    """Item named in the goal: text after 'named|called|titled', 'delete/remove/erase the file <name>',
    'delete/remove/erase the following ...: <target>', or in quotes. None when the goal names no item."""
    g = goal or ""
    patterns = (
        r"""(?:named|called|titled)\s+["']([^"']+)["']""",
        r"""(?:named|called|titled)\s+(?!(?:in|from|on|at|located)\b)(.+?)(?=\s+(?:in|from|on|at|located)\b|\.(?:\s|$)|[,;!?]|$)""",
        r"""\b(?:delete|remove|erase)\s+(?:the\s+)?file\s+["']([^"']+)["']""",
        r"""\b(?:delete|remove|erase)\s+(?:the\s+)?file\s+(?!(?:named|called|titled|in|from|on|at|located)\b)(.+?)(?=\s+(?:in|from|on|at|located)\b|\.(?:\s|$)|[,;!?]|$)""",
        r"""\b(?:delete|remove|erase)\s+the\s+following\b[^:]*:\s*["']?(.+?)["']?(?=\.(?:\s|$)|[;!?]|$)""",
        r"""["']([^"']+)["']""",
    )
    for pat in patterns:
        m = re.search(pat, g, re.I)
        if m:
            val = m.group(1).strip()
            if val:
                return val
    return None


_KB_DEL_TOKENS = (
    "key_pos_del", "key_del", "keyboard_del", "keyboard_delete",
    "softkey_del", "ime_del", "backspace", "delete_key", "del_key",
)
_KB_PKG_TOKENS = ("inputmethod", "gboard", "latinime", "swiftkey", "fleksy", "keyboard")
_KB_EXACT_DEL_TAILS = frozenset({"del", "delete", "key_del", "key_pos_del", "backspace", "delete_key", "del_key"})


def _has_edittext_or_keyboard(rows):
    for r in rows or ():
        cls = (r.get("cls") or "").lower()
        pkg = (r.get("pkg") or r.get("package_name") or "").lower()
        rid = (r.get("rid") or r.get("resource_id") or "").lower()
        uid = str(r.get("uid") or "").lower()
        txt = (r.get("text") or "").lower()
        if ("edittext" in cls or "softkey" in cls or "keyboard" in cls
                or any(k in pkg for k in _KB_PKG_TOKENS)
                or "key_pos_" in rid or "key_pos_" in uid or "key_pos_" in txt):
            return True
    return False


def is_keyboard_delete_key(row, rows=None, dialog_texts=None):
    """True when `row` is a soft-keyboard backspace/delete key (e.g. Gboard's key_pos_del)
    rather than an app toolbar or confirmation dialog Delete button."""
    if not row:
        return False
    rid = str(row.get("rid") or row.get("resource_id") or "").strip().lower()
    uid = str(row.get("uid") or "").strip().lower()
    pkg = str(row.get("pkg") or row.get("package_name") or "").strip().lower()
    cls = str(row.get("cls") or "").strip().lower()
    txt = str(row.get("text") or "").strip()
    segs = [s.strip().lower() for s in txt.split(" | ") if s.strip()]
    label = _norm(first_seg(txt))
    rid_tail = rid.split("/")[-1] if rid else ""
    uid_tail = uid.split("/")[-1] if uid else ""
    id_blob = " ".join((rid, uid, " ".join(segs)))
    if any(tok in id_blob for tok in _KB_DEL_TOKENS):
        return True
    if any(k in pkg for k in _KB_PKG_TOKENS) or "softkey" in cls or "keyboard" in cls:
        if label in ("delete", "backspace", "del") or any(s in ("delete", "backspace", "del") for s in segs):
            return True
        if "del" in rid_tail or "del" in uid_tail:
            return True
    if not dialog_texts and _has_edittext_or_keyboard(rows):
        tail_candidates = {x for x in (rid_tail, uid_tail) if x} | set(segs[1:])
        if tail_candidates & _KB_EXACT_DEL_TAILS:
            return True
    return False


def _label_is(text, labels):
    t = _norm(first_seg(text))
    return any(t == l for l in labels)


def dialog_policy(goal, dialog_texts, rows, candidates):
    ov, why = {}, {}
    if not dialog_texts:
        return ov, why, dict(status="no_dialog")
    verb = goal_verb(goal)
    neg_verbs = prohibited_commit_verbs(goal)
    if verb == "other" and not neg_verbs:
        return ov, why, dict(status="abstain:goal_verb_other")
    dtext = _norm(" ".join(dialog_texts))
    gtok = set(goal_tokens(goal))
    by_ref = {r.get("ref"): r for r in rows}
    wrong_target = False
    if verb == "delete":
        dwords = set(goal_tokens(dtext)) - set(DELETE_VERBS)
        wrong_target = (not (dwords & gtok)) and any(w in dtext.split() for w in ("everything", "factory", "reset", "account")) \
            or ("all data" in dtext and "all" not in _norm(goal).split())
    for k, c in enumerate(candidates):
        if c["kind"] != "node":
            continue
        r = by_ref.get(c.get("ref"))
        if not r:
            continue
        t = r.get("text")
        if neg_verbs and "edittext" not in (r.get("cls") or "").lower() and matches_prohibited_commit(t, neg_verbs):
            ov[k] = NEG; why[k] = "negative-commit guard: prohibited control vetoed in dialog"
            continue
        if verb == "delete":
            if wrong_target and _label_is(t, CONFIRM_LABELS):
                ov[k] = NEG; why[k] = "dialog about an unrelated destructive target: confirm vetoed"
            elif not wrong_target and _label_is(t, CANCEL_LABELS):
                ov[k] = NEG; why[k] = "delete goal: cancel vetoed in the confirm dialog"
        elif verb == "create" and not neg_verbs and _label_is(t, CANCEL_LABELS):
            ov[k] = NEG; why[k] = "create goal: cancel/discard vetoed in dialog"
    return ov, why, dict(status="active", verb=verb, wrong_target=wrong_target)


def scroll_to_find(goal, rows, candidates, scrolls_used, foreground=None, sig_scrolled=False):
    if foreground and 'launcher' in str(foreground).lower():
        return {}, None, dict(status='inactive:launcher_foreground')   # run-2 finding: scrolling the home screen does nothing for a goal
    if sig_scrolled:
        return {}, None, dict(status='inactive:already_scrolled_this_screen')
    gtok = set(goal_tokens(goal))
    visible = set()
    for r in rows:
        visible |= set(goal_tokens(r.get("text") or ""))
    scrolls = [k for k, c in enumerate(candidates) if c["kind"] == "scroll"]
    down = [k for k in scrolls if candidates[k].get("id") == "scroll:down"]
    if not scrolls or not gtok:
        return {}, None, dict(status="inactive:no_scroll_or_tokens")
    if scrolls_used >= MAX_SCROLLS:
        return {k: NEG for k in scrolls}, None, dict(status="cap_reached", scrolls_used=scrolls_used)
    if gtok & visible:
        return {}, None, dict(status="match_visible", matched=sorted(gtok & visible)[:5])
    if not down:
        return {}, None, dict(status="no_scroll_down_candidate")
    return {}, dict(index=down[0], score=SCROLL_PROMOTE), dict(status="promote_scroll_down", scrolls_used=scrolls_used)


def _target_in_text(target, text):
    """Exact filename/token-boundary match so prefix variants like `edited_<target>` never match.

    The token-boundary (distractor) guard is an app-specific optimization; when the
    non-generic flag is OFF it is skipped and a plain substring match is used.
    """
    tt = _norm(target)
    nt = _norm(text)
    if not tt or not nt:
        return False
    if not app_skills.is_enabled():
        return tt in nt
    return bool(re.search(rf"(?<![a-z0-9_.\-]){re.escape(tt)}(?![a-z0-9_.\-])", nt))


def delete_verify(target_text, rows, dialog_texts, list_screen_ok=True, target_seen=True, delete_triggered=False):
    if not target_text:
        return dict(state="unknown", note="no target text")
    if not target_seen:
        return dict(state="unknown", note="target never seen on screen (not yet navigated to it)")
    if dialog_texts:
        return dict(state="unknown", note="dialog open")
    if not rows:
        return dict(state="unknown", note="empty tree")
    if any(_target_in_text(target_text, r.get("text")) for r in rows):
        return dict(state="not_holds", note="target still visible")
    if not list_screen_ok:
        return dict(state="unknown", note="not on the list screen")
    if not delete_triggered:
        return dict(state="unknown", note="no delete/confirm tap observed (deletion not triggered)")
    return dict(state="holds", note="target absent from fresh tree")


class Tracker:
    """Per-episode memory of (screen signature, action kind, tapped label) plus the
    set of texts seen so far, so delete_verify can require the target to have appeared
    before it claims "holds"."""
    def __init__(self):
        self.hist = []
        self.seen = set()   # normalized full node texts that have appeared on screen

    def note(self, sig, action_kind, label=None):
        self.hist.append((sig, action_kind, _norm(label)))

    def mark_seen(self, texts):
        for t in texts:
            self.seen.add(_norm(t))

    def target_seen(self, target_text):
        return bool(_norm(target_text)) and any(_target_in_text(target_text, t) for t in self.seen)

    def scrolled_on(self, sig):
        """True if a scroll action already ran on this exact screen signature (i.e. the
        scroll did not change the screen). Used to progress-gate scroll_to_find.
        Scrolls are recorded as "swipe" since 25f91b6e; accept both so the gate
        fires again when a scroll genuinely changes the screen."""
        return any(s == sig and kind in ("scroll", "swipe") for s, kind, _ in self.hist[-REPEAT_WINDOW:])

    def delete_triggered(self, sig):
        """True when the MOST RECENT tap was a delete/confirm control and the screen
        changed since (we left the confirmation/delete view for the list). Prevents
        delete_verify from declaring "holds" just because navigating into a detail screen
        changed the tree while the last action was not an actual delete/confirm."""
        for s, kind, lab in reversed(self.hist[-REPEAT_WINDOW:]):
            if kind != "tap":
                continue
            if not lab:
                return False
            if any(re.search(rf"\b{re.escape(w)}\b", lab) for w in CONFIRM_LABELS):
                return s != sig
            # A later non-confirm tap intervened (e.g. tapping into a detail screen),
            # so the delete was not the last action -> not triggered.
            return False
        return False

    def repeated_labels(self, sig):
        counts = {}
        for s, kind, lab in self.hist[-REPEAT_WINDOW:]:
            if s == sig and kind == "tap" and lab:
                counts[lab] = counts.get(lab, 0) + 1
        return {l for l, n in counts.items() if n >= REPEAT_TAPS}


def loop_breaker(tracker, sig, rows, candidates):
    bad = tracker.repeated_labels(sig)
    by_ref = {r.get("ref"): r for r in rows}
    ov, why = {}, {}
    for k, c in enumerate(candidates):
        if c["kind"] == "node":
            r = by_ref.get(c.get("ref"))
            if r and _norm(first_seg(r.get("text"))) in bad:
                ov[k] = NEG; why[k] = "same control tapped twice on this screen already: vetoed (loop breaker)"
    return ov, why


def decide_v1(goal, candidates, rows, dialog_texts, tracker, sig, scrolls_used=0, target_text=None, list_screen_ok=True, foreground=None):
    # Record the visible texts so delete_verify can require the target to have been
    # seen before it claims the deletion "holds".
    tracker.mark_seen([r.get("text") for r in rows])
    ov, why = {}, {}
    d_ov, d_why, d_info = dialog_policy(goal, dialog_texts, rows, candidates)
    ov.update(d_ov); why.update(d_why)
    neg_verbs = prohibited_commit_verbs(goal)
    if neg_verbs:
        by_ref = {r.get("ref"): r for r in rows}
        for k, c in enumerate(candidates):
            if c["kind"] != "node":
                continue
            r = by_ref.get(c.get("ref"))
            if r and "edittext" not in (r.get("cls") or "").lower() and matches_prohibited_commit(r.get("text"), neg_verbs):
                ov[k] = NEG
                why.setdefault(k, "negative-commit guard: prohibited %s control vetoed" % "/".join(sorted(neg_verbs)))
    b_ov, b_why = loop_breaker(tracker, sig, rows, candidates)
    for k, v in b_ov.items():
        ov[k] = v; why.setdefault(k, b_why[k])
    if goal_verb(goal) == "delete":
        by_ref = {r.get("ref"): r for r in rows}
        for k, c in enumerate(candidates):
            if c["kind"] != "node":
                continue
            r = by_ref.get(c.get("ref"))
            if r and is_keyboard_delete_key(r, rows=rows, dialog_texts=dialog_texts):
                ov[k] = NEG
                why.setdefault(k, "delete goal: soft-keyboard backspace/delete key vetoed")
    s_ov, promote, s_info = scroll_to_find(goal, rows, candidates, scrolls_used, foreground, sig_scrolled=tracker.scrolled_on(sig))
    for k, v in s_ov.items():
        ov[k] = v; why.setdefault(k, "scroll cap reached")
    probe = None
    fin = next((k for k, c in enumerate(candidates) if c["kind"] == "finish"), None)
    if goal_verb(goal) == "delete" and fin is not None:
        tt = target_text if target_text is not None else named_target(goal)
        probe = delete_verify(tt, rows, dialog_texts, list_screen_ok,
                              target_seen=tracker.target_seen(tt),
                              delete_triggered=tracker.delete_triggered(sig))
        if probe["state"] == "holds":
            promote = dict(index=fin, score=FINISH_PROMOTE)
    if promote and promote["index"] in ov:
        promote = None
    return dict(overrides=ov, reasons=why, promote=promote, delete_probe=probe, dialog=d_info, scroll=s_info)


def apply_v1(scores, dec):
    for k in dec["overrides"]:
        scores[k] = NEG
    p = dec.get("promote")
    if p and p["index"] not in dec["overrides"] and scores[p["index"]] > NEG / 2:
        scores[p["index"]] = max(scores[p["index"]], p["score"])
    return scores


# ---- app_hint: fallback goal -> app name when goal_rules.app_for_goal finds nothing (it needs an app name or a settings keyword).
# Controller column only. Generic keywords and common system apps only. Goals that match no keyword get no hint, so the
# controller does not special-case apps it was not designed around.
# Returned names are AndroidWorld open_app vocabulary names (lowercase).
APP_HINTS = (
    (("stopwatch", "timer", "alarm"), "clock"),
    (("calendar", "appointment", "agenda"), "simple calendar pro"),
    (("filesystem", "download folder", "downloads folder"), "files"),
    (("dial ", "phone call", "call log"), "dialer"),
)
FILE_WORD = re.compile(r"\bdelete the file\b|\bthe file\b")


def app_hint(goal):
    g = " " + _norm(goal) + " "
    for kws, app in APP_HINTS:
        if any(k in g for k in kws):
            return app
    if FILE_WORD.search(g):
        return "files"
    return None


def with_hint(orig_fn, vocab_fn=None):
    """Wrap goal_rules.app_for_goal: the original result wins; the hint only fills None. A hint outside the live open_app vocabulary is dropped."""
    def f(goal):
        r = orig_fn(goal)
        if r:
            return r
        h = app_hint(goal)
        if h and vocab_fn is not None:
            v = {x.lower() for x in vocab_fn()}
            if h not in v:
                return None
        return h
    return f
