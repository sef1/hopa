---
name: files
platform: android
packages:
  - com.google.android.documentsui
app_names:
  - files app
keywords:
  - open files
  - in files
  - delete file
  - move file
  - delete the file
  - move the file
vlm_first: true
multi_item: false
suppress_early_commit: false
---

## Card
Open drawer (`≡`) -> `sdk_gphone_x86_64` -> source folder -> list is alphabetical, scroll down past `edited_*` near `e` to long-press exact target file. Delete: Trash -> `OK`. Move: `⋮` -> `Move to...` -> drawer (`≡`) -> `sdk_gphone_x86_64` -> destination folder -> `MOVE`.

## Pitfalls
- `edited_<name>` is a distinct file from `<name>`; match the exact target filename token before deleting or moving.
