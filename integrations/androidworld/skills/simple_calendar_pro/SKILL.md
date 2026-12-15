---
name: simple_calendar_pro
platform: android
packages:
  - com.simplemobiletools.calendar.pro
app_names:
  - simple calendar pro
  - simple calendar
  - calendar
keywords:
  - calendar event
  - delete event
vlm_first: false
multi_item: false
suppress_early_commit: false
---

## Card
Create: tap `+` FAB -> fill Title & Description -> set Date, BOTH Start time AND End time (`start + duration`) -> tap `✓` Save. Query: read visible or sorted chronological header without opening/saving events. Delete: tap exact event matching title+date/time -> Trash -> `Yes`.

## Pitfalls
- Setting only Start time leaves the default duration wrong; always verify End time equals `start + duration` before tapping `✓`.
- For read/query goals, do not open or modify events when the chronological header/list already answers the question.
