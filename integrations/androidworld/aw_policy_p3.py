"""Pure rule layer around the node ranker (no android_world import; unit-testable).

Tiers, highest first, evaluated per step on the screen the loop sees (goal text and screen only):
  1. finish        : step cap reached | last 3 screen signatures identical (2 actions with no effect)
                     | commit rule (a text was typed and the last tap hit a Save/Done/OK/Add/Create/Confirm/Submit control)
  2. open_app      : step 0 and the goal names an app (goal_rules.app_for_goal)
  3. node ranker   : checkpoint scores over nodes whose node_text is non-empty (the trained representation)
  4. scroll:down   : no rankable node and a scrollable node exists and no scroll was tried on this screen signature
  5. back          : otherwise
Fixed actions otherwise score -1e30 (never chosen by the checkpoint).
"""
import os
import re
NEG = -1e30
SCORES_FIXED_ROWS = True
FIXED_IDS = [("scroll", "scroll:up"), ("scroll", "scroll:down"), ("scroll", "scroll:left"), ("scroll", "scroll:right"), ("back", None), ("home", None), ("open_app", None)]
COMMIT = re.compile(r"^(save|done|ok|confirm|submit)\b|^(add|create)$", re.I)  # p2: narrower labels
_PICKER_RID_RE = re.compile(
    r"(?:date_?picker|time_?picker|numberpicker|material_timepicker|material_calendar|mtrl_(?:picker|calendar)|day_picker|radial_picker)",
    re.I,
)
_SAVE_OR_FORM_COMMIT_RE = re.compile(r"^(save|submit|create|done)\b", re.I)
_SUBDIALOG_EDITOR_RE = re.compile(
    r"(?:content_editor|note_editor|highlighting_editor|document__fragment__edit)",
    re.I,
)
# commit=1e9 is suppressed when the tap that triggered it was an out-of-distribution
# mmbert pick (top raw node logit below this floor). Env-tunable.
_OOD_COMMIT_FLOOR = float(os.environ.get("HOPA_MAI_UI_OOD_COMMIT_FLOOR", "-15.0"))


def _commit_tap_ood(st):
    """True when the previous rank step's top node logit was OOD (below the floor)."""
    v = getattr(st, "last_max_node_score", None)
    return v is not None and float(v) < _OOD_COMMIT_FLOOR


def _commit_tap_had_no_effect(st):
    """True when the commit tap left the screen signature unchanged."""
    sigs = getattr(st, "sigs", None) or ()
    return len(sigs) >= 2 and sigs[-1] == sigs[-2]


def _is_picker_or_subdialog_ok(st, nodes):
    if getattr(st, "last_tap_is_picker", False):
        return True
    rid = getattr(st, "last_tap_rid", "") or ""
    if rid and _PICKER_RID_RE.search(rid):
        return True
    label = (getattr(st, "last_tap_label", "") or "").strip().lower()
    if label == "ok":
        for info in (nodes or {}).values():
            full_nt = info.get("node_text") or ""
            nt = full_nt.split(" | ")[0].strip()
            if nt and _SAVE_OR_FORM_COMMIT_RE.match(nt):
                return True
            if full_nt and _SUBDIALOG_EDITOR_RE.search(full_nt):
                return True
    return False


class PolicyState:
    def __init__(self):
        self.sigs, self.scrolled_on, self.typed_any, self.last_tap_label, self.coverage = [], set(), False, "", []
        self.relaunched_empty = False; self.last_action_kind = ""  # p2: kind of the last executed action (policy-visible)
        self.allow_stuck_finish = True
        self.last_tap_rid = ""
        self.last_tap_is_picker = False
        self.last_max_node_score = None  # max raw node logit from the previous rank step (for the commit OOD guard)

def rank_scores(req, st, nodes, ranker, max_steps, app_goal, n_elements=None, obs_invalid=False, allow_commit=True, allow_stuck_finish=None):
    """nodes: {ref: dict(text,node_text,scrollable,interactable)}; ranker(texts)->scores; returns scores list."""
    cands = req["candidates"]; kinds = [c["kind"] for c in cands]; step = req["step"]
    scores = [NEG] * len(cands)
    ok = lambda c: nodes[c["ref"]].get("tap_ok", True)   # scroll-only containers are not tap targets (they stay available for the scroll fallback)
    ranked = [k for k, c in enumerate(cands) if c["kind"] == "node" and nodes[c["ref"]]["node_text"] and ok(c)]
    excluded = [k for k, c in enumerate(cands) if c["kind"] == "node" and not nodes[c["ref"]]["node_text"]]
    scroll_only = [k for k, c in enumerate(cands) if c["kind"] == "node" and nodes[c["ref"]]["node_text"] and not ok(c)]
    st.coverage.append(dict(step=step, interactable=len(ranked) + len(excluded) + len(scroll_only), ranked=len(ranked), excluded_textless=len(excluded), excluded_scroll_container=len(scroll_only)))
    def setk(kind, ref=None, val=1.0):
        for k, c in enumerate(cands):
            if c["kind"] == kind and (ref is None or c.get("id") == ref): scores[k] = val
    if allow_stuck_finish is None:
        allow_stuck_finish = getattr(st, "allow_stuck_finish", True)
    sig = st.sigs[-1] if st.sigs else None
    stuck = len(st.sigs) >= 3 and len(set(st.sigs[-3:])) == 1
    commit = (
        allow_commit
        and st.typed_any
        and st.last_action_kind == "tap"
        and bool(COMMIT.match(st.last_tap_label or ""))
        and not _is_picker_or_subdialog_ok(st, nodes)
        and not _commit_tap_ood(st)
        and not _commit_tap_had_no_effect(st)
    )  # p2: the LAST action must be the commit tap (never a picker/sub-dialog OK),
       # must not be an OOD mmbert pick, and must have changed the screen signature
    if obs_invalid:  # observation not consistent with the foreground after the wait cap: never let the scorer act on it
        st.coverage[-1]["stop"] = "observation_invalid"; st.coverage[-1]["infra_failure"] = True
        st.last_max_node_score = None
        setk("finish", val=1e10); return scores
    if step >= max_steps - 1 or commit:
        st.coverage[-1]["stop"] = "cap" if step >= max_steps - 1 else "commit"
        st.last_max_node_score = None
        setk("finish", val=1e9); return scores
    if stuck:
        st.coverage[-1]["stuck"] = True
        if allow_stuck_finish:
            st.coverage[-1]["stop"] = "no_change"
            st.last_max_node_score = None
            setk("finish", val=1e9); return scores
    if step == 0 and app_goal:
        st.last_max_node_score = None
        setk("open_app", val=1e8); return scores
    if n_elements == 0:  # empty accessibility tree after the observe retries: never press back (it leaves the app)
        st.coverage[-1]["empty_tree"] = True
        st.last_max_node_score = None
        if app_goal and not st.relaunched_empty:
            st.relaunched_empty = True; setk("open_app", val=1e8); return scores
        st.coverage[-1]["stop"] = "empty_tree"
        setk("finish", val=1e9); return scores
    # p3: global ranking over the P1 scored rows: tappable node rows + the 7 trained fixed rows, scored together by the checkpoint.
    # finish is not a trained row: it stays rule-only (cap, stuck, commit, empty tree). No scroll/back fallback tiers: the checkpoint ranks them.
    res = ranker([cands[k] for k in ranked])
    assert len(res["node"]) == len(ranked) and len(res["fixed"]) == 7
    for k, sc_ in zip(ranked, res["node"]): scores[k] = sc_
    for (kind, ident), sc_ in zip(FIXED_IDS, res["fixed"]): setk(kind, ref=ident, val=sc_)
    # Remember the top raw node logit so the NEXT step's commit rule can reject an
    # out-of-distribution tap (a shift-invariant softmax would mask it).
    st.last_max_node_score = max(res["node"]) if res["node"] else None
    return scores
