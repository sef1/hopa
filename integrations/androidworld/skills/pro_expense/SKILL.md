---
name: pro_expense
platform: android
packages:
  - com.arduia.expense
app_names:
  - pro expense
  - expense
keywords:
  - expenses
  - pro expense
vlm_first: false
multi_item: true
suppress_early_commit: true
---

## Card
Tap `+` (or `Logs` -> `+`) -> enter Name, Amount, Note -> tap matching Category chip/option (e.g. Health Care, Social, Others) -> `SAVE`. If goal lists multiple expenses, repeat `+` -> fill -> Category -> `SAVE` for EVERY expense before terminating.

## Pitfalls
- Leaving the default Category when the goal specifies Health Care, Social, Others, etc. fails evaluation.
- Never terminate after saving only the first expense when the goal lists multiple expenses.
