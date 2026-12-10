"""Form-fill guard: veto commit controls while editable fields still need typed values.

Pure rule layer (no android_world import), mirrors skill_v0: it only sets NEG on top
of the ranker's scores, never un-vetoes. It prevents a premature Save/Done/Submit when
the goal still supplies an unused value for a visible editable field.

Example: on the Contacts form the goal "Hugo Pereira / +13920741751" still resolves
"Pereira" for the "Last name" field, so Save and finish are vetoed until that field is
filled. This is the guard that fixes the mmbert-ranks-Phone-over-Last-name failure.
"""
from aw_policy_p3 import COMMIT, NEG
import goal_rules


def _field_label(e):
    """Label for an editable field, from its text/description/hint/resource id."""
    return " ".join(x for x in (e.text, e.content_description, e.hint_text, e.resource_id) if x)


def pending_fields(goal, editable_elements, used):
    """True if any editable field still resolves a non-None unused value from the goal."""
    for e in editable_elements:
        if not getattr(e, "is_editable", False):
            continue
        label = _field_label(e)
        if label and goal_rules.value_for_field(goal, label, used) is not None:
            return True
    return False


def decide(goal, candidates, node_elements, editable_elements, used, scores=None):
    """Veto `finish` and commit controls while editable fields still need typed values.

    candidates: req['candidates'] (kind/ref/id). node_elements: {ref: UIElement}.
    editable_elements: list of UIElement. used: set of already-typed values.
    scores: optional pre-guard score list, so vetoed_commit is set only when the
    commit control was mmbert's actual top pick (not merely present on screen).
    -> dict(status, overrides={candidate_index: NEG}, reasons={}, vetoed_commit=bool).
    Never raises.
    """
    if not pending_fields(goal, editable_elements, used):
        return dict(status="inactive", overrides={}, reasons={}, vetoed_commit=False)
    overrides, reasons = {}, {}
    vetoed_commit = False
    top_idx = None
    if scores is not None and len(scores) == len(candidates):
        top_idx = max(range(len(scores)), key=lambda i: scores[i])
    for k, c in enumerate(candidates):
        if c["kind"] == "finish":
            overrides[k] = NEG
            reasons[k] = "form guard: finish vetoed while editable fields still need typed values"
        elif c["kind"] == "node":
            e = node_elements.get(c.get("ref"))
            if e is None:
                continue
            label = " ".join(x for x in (e.text, e.content_description) if x)
            if label and COMMIT.match(label):
                overrides[k] = NEG
                reasons[k] = "form guard: commit control vetoed while editable fields unfilled"
                if k == top_idx:
                    vetoed_commit = True
    return dict(status="active", overrides=overrides, reasons=reasons, vetoed_commit=vetoed_commit)
