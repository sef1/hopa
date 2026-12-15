---
name: settings_system
platform: android
packages:
  - com.android.settings
app_names:
  - settings
keywords:
  - brightness
  - clipboard
vlm_first: false
multi_item: false
suppress_early_commit: false
---

## Card
Brightness: use `drag` (not `click`) across the `SeekBar` toward far left (min) or far right (max). Clipboard: if no text is on screen, open Chrome -> tap address/search bar -> `type` exact text -> `long_press` -> `Select all` -> `Copy`.

## Pitfalls
- Clicking a `SeekBar` often fails to hit min/max endpoints reliably; `drag` across the bar to far left or far right.
- For clipboard tasks, use Chrome's omnibox to enter, `Select all`, and `Copy` the exact requested string.
