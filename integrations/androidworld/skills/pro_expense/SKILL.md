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
vlm_first_intents:
  - from_gallery
  - from_markor
  - add_multiple
multi_item: true
suppress_early_commit: true
---

## Card
Tap `+` (or `Logs` -> `+`) to open the entry form, fill Name, Amount, and Note, pick a Category from the horizontally scrollable chip row (swipe it to reveal more), then `SAVE`. For multiple expenses, repeat `+` -> fill -> Category -> `SAVE` for each.

## Pitfalls
- The Category chip row scrolls horizontally; swipe it to reach more categories before saving.
- Save every requested expense, not just the first one.
