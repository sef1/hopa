---
name: contacts
platform: android
packages:
  - com.google.android.contacts
app_names:
  - contacts
keywords:
  - contact
  - phone label
vlm_first: false
multi_item: false
suppress_early_commit: false
---

## Card
Tap `+` -> fill First name, Last name, Phone; tap Phone Label dropdown (`Mobile`/`Home`/`Work`) if requested. If goal says do not save or draft, ensure all fields and label are entered and stop WITHOUT tapping Save.

## Pitfalls
- Non-default phone labels (`Home`, `Work`, `Other`) must be selected from the Phone Label dropdown before completing or drafting.
- For draft/negative-commit goals, verify fields + label are populated and terminate without saving.
