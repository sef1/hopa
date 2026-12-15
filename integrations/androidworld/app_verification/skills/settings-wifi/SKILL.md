# Settings: verify the Wi-Fi state

Use for an explicit single Wi-Fi on/off request. Report success only when a fresh Settings switch reading and the independent system setting agree and match the request. An absent switch, old observation, ambiguous status, or conflicting reads do not prove success. Reuse the existing HOPA v0 evidence path rather than tapping the switch again to check it.

`verify_skills.py` implements the postcondition for replay. This is a control based on HOPA's existing Wi-Fi verification, not a new navigation skill. The replay has no live Wi-Fi adapter.
