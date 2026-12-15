---
name: files
platform: android
packages:
  - com.google.android.documentsui
app_names:
  - files
keywords:
  - delete file
  - move file
  - delete the file
  - move the file
vlm_first: false
multi_item: false
suppress_early_commit: false
---

## Card
Open drawer (`≡`) -> `sdk_gphone_x86_64` -> target folder -> verify exact filename (do NOT select `edited_*` copies!) -> long-press item -> top-bar Trash -> `OK`.

## Pitfalls
- `edited_<name>` is a distinct file from `<name>`; match the exact target filename token before deleting or moving.
