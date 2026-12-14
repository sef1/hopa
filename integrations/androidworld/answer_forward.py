"""Answer forwarding for AndroidWorld information-retrieval / QA tasks.

AndroidWorld grades those tasks strictly from ``env.interaction_cache``, which is only
set when ``env.execute_action(JSONAction(action_type="answer", text=...))`` runs. The
HOPA agent's ``done.body.answer`` is otherwise returned in the result data only, so every
answer task would score 0.0 without this forwarding step.

This module is pure (no android_world import) so it stays host-testable.
"""


def answer_to_forward(done):
    """Return the answer text that should be forwarded to interaction_cache, or None.

    Only a real answer is forwarded:
      * an empty answer (UI-action tasks end with ``answer == ''`` and ``error is None``)
        -> None;
      * status/error prose the awbridge emits on a failed UI-action task (``"I kept
        repeating the same step..."``) -> those carry a non-None ``error`` -> None.
    """
    done = done or {}
    if done.get("error") is not None:
        return None
    ans = (done.get("answer") or "").strip()
    return ans or None
