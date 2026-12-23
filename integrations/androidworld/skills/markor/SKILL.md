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
Create a note: tap `+`, enter a name, `OK`, write in the editor, then Save (`#action_save`). Create a folder: `+` -> Folder -> enter a name -> `OK`. Delete: long-press an item (or `Select All` for many), then Trash -> `OK`.

## Pitfalls
- Long-press an item to enable multi-select (`Select All`) before deleting multiple items with Trash.
