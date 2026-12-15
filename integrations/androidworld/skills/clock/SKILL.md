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
Stopwatch: open Stopwatch tab; if center button says `Start` it is PAUSED even if digits > 00 — tap `Start` so it reads `Pause` before terminating. Timer: Timer tab -> `type("<digits>")` or tap digits in order; clear wrong digits with backspace before starting.

## Pitfalls
- A paused stopwatch with non-zero elapsed digits still shows `Start`; verify the button reads `Pause` if the goal asks for a running stopwatch.
- Timer keypad entry appends digits right-to-left (`05m 00s` -> `500`); use backspace if digits were mistyped.
