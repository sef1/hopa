"""Answer forwarding for AndroidWorld information-retrieval / QA tasks.

AndroidWorld grades those tasks strictly from ``env.interaction_cache``, which is only
set when ``env.execute_action(JSONAction(action_type="answer", text=...))`` runs. The
HOPA agent's ``done.body.answer`` is otherwise returned in the result data only, so every
answer task would score 0.0 without this forwarding step.

This module is pure (no android_world import) so it stays host-testable.
"""


# Status/error prose the agent emits instead of a real answer (from ScorerPolicy.kt /
# MaiUiActionAdapter.kt / MaiUiDecisionPolicy.kt). These must never be forwarded to the
# grader, which otherwise treats "MAI-UI-2B repeated..." as a wrong answer.
_STATUS_EXACT = {"done", "done.", "task completed", "task completed.", "step limit"}
_STATUS_PREFIXES = ("MAI-UI-2B", "Stopped")


def answer_to_forward(done):
    """Return the answer text that should be forwarded to interaction_cache, or None.

    Only a real answer is forwarded:
      * an empty answer (UI-action tasks end with ``answer == ''`` and ``error is None``)
        -> None;
      * status/error prose (``"I kept repeating the same step..."`` carries a non-None
        ``error``; ``"MAI-UI-2B repeated the same action..."``, ``"Stopped: ..."``, etc.
        carry ``error is None``) -> None.
    """
    done = done or {}
    if done.get("error") is not None:
        return None
    ans = (done.get("answer") or "").strip()
    if not ans:
        return None
    if ans.lower() in _STATUS_EXACT or ans.startswith(_STATUS_PREFIXES):
        return None
    return ans
