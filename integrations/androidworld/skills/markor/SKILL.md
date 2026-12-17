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
vlm_first_intents:
  - delete
  - delete_all
  - delete_newest
  - folder
  - header
  - edit
  - move
  - merge
  - transcribe
multi_item: false
suppress_early_commit: false
---

## Card
Create: `+` FAB -> `Name` -> `OK` -> editor -> `Save` (`#action_save`), then Back. Folder: `+` FAB -> `Folder` -> enter name -> `OK`. Delete 1: long-press target -> Trash -> `OK`. Delete ALL: long-press one -> `Select All` (top bar) -> Trash -> `OK`. Delete NEWEST: sort/check timestamps -> long-press newest -> Trash -> `OK`.

## Pitfalls
- Do not tap `OK` before replacing the default `my_note` placeholder in `Name` with the full target filename (including `.md`/`.txt`).
- When adding a header, preserve all existing body lines instead of overwriting the editor content.
