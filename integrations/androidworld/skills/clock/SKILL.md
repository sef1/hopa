---
name: clock
platform: android
packages:
  - com.google.android.deskclock
app_names:
  - clock
keywords:
  - stopwatch
  - timer
  - alarm
vlm_first: true
multi_item: false
suppress_early_commit: false
---

## Card
Stopwatch: open Stopwatch tab; if 'Pause' button is visible, it is ALREADY RUNNING — emit terminate('success') NOW, do NOT tap Pause! Only tap 'Start' if 'Start' is visible. Timer: Timer tab -> type("<digits>") or tap digits in order; clear wrong digits with backspace before starting.

## Pitfalls
- When the Stopwatch center button shows `Pause`, the stopwatch is ALREADY RUNNING — emit `terminate('success')` immediately and do NOT tap `Pause`.
- A paused stopwatch with non-zero elapsed digits still shows `Start`; tap `Start` once so it reads `Pause`.
- Timer keypad entry appends digits right-to-left (`05m 00s` -> `500`); use backspace if digits were mistyped.
