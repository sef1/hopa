"""Classify AndroidWorld goals as read-only query (answer) tasks vs UI-action tasks.

Query goals (the ~25 information_retrieval tasks: Notes*, SimpleCalendar* queries,
Tasks*, SportsTracker*) are graded from ``env.interaction_cache`` and need the agent to
emit an answer, not perform a UI mutation. mmbert has no "answer" candidate, so these
goals must be routed to MAI-UI-2B (which has an "answer" action).
"""
import re

_QUERY_LEAD = re.compile(
    r"^(what|when|where|who|how many|how much|which|is there|are there|why)\b", re.I
)
_ANSWER_PHRASE = re.compile(
    r"(answer with|express your answer|format your answer|answer as|answer the question)", re.I
)

# Appended to a query goal when handing it to MAI-UI-2B, so the model emits the
# "answer" action (which maps to Decision.Say -> done.answer) instead of "terminate"
# (whose text is the thinking prose, not a clean answer).
QUERY_ANSWER_HINT = (
    'Answer the question using the "answer" action with the exact, concise answer '
    "(no extra prose)."
)


def is_query_goal(goal):
    """True when the goal is a read-only information-retrieval question."""
    g = (goal or "").strip()
    return bool(_ANSWER_PHRASE.search(g)) or bool(_QUERY_LEAD.match(g))
