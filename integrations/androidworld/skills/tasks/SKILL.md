---
name: tasks
platform: android
packages:
  - org.tasks
app_names:
  - tasks
keywords:
  - high-priority
  - task list
vlm_first: false
multi_item: false
suppress_early_commit: false
---

## Card
High-priority tasks show a red checkbox/marker (or open `Sort` -> `By priority` -> press Back to dismiss the Sort sheet before reading task titles; never answer with a menu option like `"By priority"`).

## Pitfalls
- Leaving the `Sort` bottom sheet open obscures the underlying task titles and causes QA hallucinations like `"By priority"`.
