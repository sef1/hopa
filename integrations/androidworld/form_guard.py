"""Form-fill guard: veto commit controls and promote unfilled editable fields.

Pure rule layer (no android_world import), mirrors skill_v0. It vetoes a premature
Save/Done/Submit/finish while the goal still supplies an unused value for a visible
editable field, and promotes the first such field above the commit control so the
ranker types the value directly. It never un-vetoes: it skips fields an earlier
guard (p4 / skill_v0 / skill_v1) already vetoed to NEG, and it leaves a rule stop
(cap/stuck/commit) already decided by aw_policy_p3 in place.

Example: on the Contacts form the goal "Hugo Pereira / +13920741751" still resolves
"Pereira" for the "Last name" field, so Save and finish are vetoed until that field is
filled. This is the guard that fixes the mmbert-ranks-Phone-over-Last-name failure.
"""
import re

from aw_policy_p3 import COMMIT, NEG
import goal_rules
import skill_v1

# aw_policy_p3 rule stops: cap/stuck/commit -> 1e9, obs_invalid -> 1e10. The form
# guard must not override a stop the policy already decided (it would suppress the
# stuck/cap early exit and keep looping until maxSteps).
STOP_SCORE = 1e9

_SEARCH_FIELD_TOKENS = frozenset(("search", "find", "filter", "query", "lookup"))
_SEARCH_GOAL_RE = re.compile(r"\b(?:search|find|filter|look\s+up)\b", re.I)
_QUOTED_SPAN_RE = re.compile(r"""["“'‘][^"”’\n]{1,200}?["”’'](?![a-z])""")
_PICKER_EXACT_TOKENS = frozenset(("numberpicker", "timepicker", "datepicker"))
_PICKER_QUALIFIERS = frozenset(("date", "time", "number", "hour", "minute", "day", "month", "year"))
_MATERIAL_PICKER_TOKENS = frozenset(("hour", "minute", "timepicker", "datepicker"))
_DROPDOWN_OPTION_TEXTS = frozenset(("mobile", "home", "work", "other", "custom", "food", "personal"))
_FREE_TEXT_LABEL_TOKENS = frozenset((
    "first", "last", "middle", "given", "family", "title", "note", "body", "email", "address",
))
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def _field_label(e):
    """Label for an editable field, from its text/description/hint/resource id."""
    return " ".join(x for x in (e.text, e.content_description, e.hint_text, e.resource_id) if x)


def _label_tokens(label):
    parts = []
    for raw in (label or "").split():
        if ":id/" in raw:
            raw = raw.split(":id/", 1)[1]
        raw = _CAMEL_RE.sub(r"\1 \2", raw)
        parts.extend(t for t in re.split(r"[^a-z0-9]+", raw.lower()) if t)
    return set(parts)


def is_unrelated_search_field(goal, element):
    """True when `element` is a search/filter input and `goal` does not ask to search."""
    if element is None or not getattr(element, "is_editable", False):
        return False
    goal_unquoted = _QUOTED_SPAN_RE.sub(" ", goal or "")
    if _SEARCH_GOAL_RE.search(goal_unquoted):
        return False
    return bool(_label_tokens(_field_label(element)) & _SEARCH_FIELD_TOKENS)


def is_picker_input(element):
    """True when `element` is an internal Android date/time/number picker input."""
    if element is None:
        return False
    toks = _label_tokens(_field_label(element))
    if toks & _PICKER_EXACT_TOKENS:
        return True
    if "picker" in toks and bool(toks & _PICKER_QUALIFIERS):
        return True
    if "material" in toks and bool(toks & _MATERIAL_PICKER_TOKENS):
        return True
    return False


def is_dropdown_field(element):
    """True when `element` is an editable dropdown/spinner selector (never `ui.type` into it)."""
    if element is None or not getattr(element, "is_editable", False):
        return False
    cls_low = (getattr(element, "class_name", None) or "").lower()
    rid_low = (getattr(element, "resource_id", None) or "").lower()
    if "spinner" in cls_low or "dropdown" in rid_low:
        return True
    toks = _label_tokens(_field_label(element))
    is_selector_label = ("label" in toks) or ("category" in toks) or ("phone_type" in rid_low)
    if not is_selector_label:
        return False
    if toks & _FREE_TEXT_LABEL_TOKENS:
        return False
    text_low = (getattr(element, "text", None) or "").strip().lower()
    return text_low in _DROPDOWN_OPTION_TEXTS


def _is_active_editable(goal, element):
    return (
        element is not None
        and bool(getattr(element, "is_editable", False))
        and bool(getattr(element, "is_visible", True))
        and bool(getattr(element, "is_enabled", True))
        and not is_unrelated_search_field(goal, element)
        and not is_picker_input(element)
        and not is_dropdown_field(element)
    )


def _value_for_editable(goal, e, used, extra_slots=None, n_editable=None):
    label = _field_label(e)
    if not label or not _is_active_editable(goal, e):
        return None
    return goal_rules.value_for_field(
        goal, label, used, extra_slots=extra_slots, n_editable=n_editable
    )


def pending_fields(goal, editable_elements, used, extra_slots=None):
    """True if any editable field still resolves a non-None unused value from the goal."""
    if skill_v1.goal_verb(goal) == "delete":
        return False
    editables = [e for e in editable_elements if _is_active_editable(goal, e)]
    for e in editables:
        if _value_for_editable(goal, e, used, extra_slots=extra_slots, n_editable=len(editables)) is not None:
            return True
    return False


def decide(goal, candidates, node_elements, editable_elements, used, scores=None, extra_slots=None):
    """Veto `finish`/commit controls and promote unfilled editable fields while the goal
    still supplies an unused value for them.

    candidates: req['candidates'] (kind/ref/id). node_elements: {ref: UIElement}.
    editable_elements: list of UIElement. used: set of already-typed values.
    scores: optional pre-guard score list, so vetoed_commit is set only when the
    commit control was mmbert's actual top pick (not merely present on screen).
    -> dict(status, overrides={candidate_index: NEG}, reasons={}, vetoed_commit=bool,
            promote={candidate_index: value}).
    promote maps a visible editable field that still resolves an unused goal value
    to its candidate index. The caller promotes those scores above the commit
    control so the ranker types the value DIRECTLY (with a coordinate) instead of
    handing off to the VLM's un-targeted `type` (which types into whatever field
    is currently focused and corrupts the form). Never raises.
    """
    neg_verbs = skill_v1.prohibited_commit_verbs(goal)
    pending = pending_fields(goal, editable_elements, used, extra_slots=extra_slots)
    if not pending and not neg_verbs:
        return dict(
            status="inactive",
            overrides={},
            reasons={},
            vetoed_commit=False,
            promote={},
            prohibited_commit=[],
            prohibited_vetoed=False,
        )
    editables = [e for e in editable_elements if _is_active_editable(goal, e)]
    overrides, reasons, promote = {}, {}, {}
    if pending:
        # Promote ONLY the first pending editable field (in candidate order). Promoting
        # several at once would tie their scores, which ScorerConfidence.assess reads as
        # a low-margin / low-confidence distribution and falls back to the VLM.
        for k, c in enumerate(candidates):
            if c["kind"] != "node":
                continue
            # Never promote a candidate an earlier guard (p4 / skill_v0 / skill_v1)
            # already vetoed to NEG; promotion must not un-veto.
            if scores is not None and len(scores) == len(candidates) and scores[k] <= NEG:
                continue
            e = node_elements.get(c.get("ref"))
            if not _is_active_editable(goal, e):
                continue
            val = _value_for_editable(
                goal, e, used, extra_slots=extra_slots, n_editable=len(editables)
            )
            if val is not None:
                promote[k] = val
                break
    vetoed_commit = False
    prohibited_vetoed = False
    top_idx = None
    if scores is not None and len(scores) == len(candidates):
        top_idx = max(range(len(scores)), key=lambda i: scores[i])
    for k, c in enumerate(candidates):
        if pending and c["kind"] == "finish":
            # Preserve a rule stop already decided by aw_policy_p3 (cap/stuck/commit
            # at 1e9, obs_invalid at 1e10): the form guard only vetoes a finish that
            # the policy has not already turned into a stop.
            if scores is not None and len(scores) == len(candidates) and scores[k] >= STOP_SCORE:
                continue
            overrides[k] = NEG
            reasons[k] = "form guard: finish vetoed while editable fields still need typed values"
        elif c["kind"] == "node":
            e = node_elements.get(c.get("ref"))
            if e is None:
                continue
            label = " ".join(x for x in (e.text, e.content_description) if x)
            if not label:
                continue
            if neg_verbs and not getattr(e, "is_editable", False) and skill_v1.matches_prohibited_commit(label, neg_verbs):
                overrides[k] = NEG
                reasons[k] = "negative-commit guard: prohibited %s control vetoed" % "/".join(sorted(neg_verbs))
                prohibited_vetoed = True
                if pending and k == top_idx and not promote:
                    vetoed_commit = True
            elif pending and COMMIT.match(label):
                overrides[k] = NEG
                reasons[k] = "form guard: commit control vetoed while editable fields unfilled"
                # Only fall back to the VLM when we could NOT promote a field to fill.
                if k == top_idx and not promote:
                    vetoed_commit = True
    return dict(
        status="active" if (pending or overrides) else "inactive",
        overrides=overrides,
        reasons=reasons,
        vetoed_commit=vetoed_commit,
        promote=promote,
        prohibited_commit=sorted(neg_verbs),
        prohibited_vetoed=prohibited_vetoed,
    )
