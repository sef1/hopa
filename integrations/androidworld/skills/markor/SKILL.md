---
name: markor
platform: android
packages:
  - net.gsantner.markor
app_names:
  - markor
keywords:
  - markor note
vlm_first: false
multi_item: false
suppress_early_commit: false
---

## Card
Create: `+` FAB -> type full filename in left `Name` box -> `OK` -> type body in editor -> tap Save (`#action_save`, top-right floppy disk icon, NOT Undo/Eye), then Back to list before `terminate`. Header: open note, prepend `<header>\n\n` at top without deleting existing lines, tap Save. Delete: long-press target file -> Trash -> `OK`.

## Pitfalls
- Do not tap `OK` before replacing the default `my_note` placeholder in `Name` with the full target filename (including `.md`/`.txt`).
- When adding a header, preserve all existing body lines instead of overwriting the editor content.
