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
System toggles (Wi-Fi, Bluetooth, etc.) flip on/off with a tap. For sliders (`SeekBar`) such as brightness, `drag` horizontally to the far left (minimum) or far right (maximum) rather than tapping the track.

## Pitfalls
- Tapping a `SeekBar` often misses the min/max endpoints; drag across the bar to the far edge.
