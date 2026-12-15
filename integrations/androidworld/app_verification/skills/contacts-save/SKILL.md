# Contacts: verify a saved contact

Use for the supported explicit create-contact request with a full name and phone number, never for drafts. Before HOPA starts, read the contact IDs and phone rows. When HOPA stops, read them again. Report success only if one new contact has both the requested name and the full phone number on the same persisted row. Ignore formatting, not digits. Save, a toast, a different screen, or a matching name without the right number is not proof. Stale evidence, duplicate matches, or a match that existed before the run cannot prove a new contact was created.

`verify_skills.py` implements the rule. `contact_shadow.py` is its optional read-only AndroidWorld adapter for a disposable emulator. Neither selects actions or edits the scorer. Native-phone Contacts permission and the live adapter are unverified.
