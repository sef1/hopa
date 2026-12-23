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
Tabs switch between Alarm, Clock, Timer, and Stopwatch. The Stopwatch center button toggles Start/Pause. Timer: tap digits on the keypad (they append right-to-left); use backspace to clear mistakes.

## Pitfalls
- The Stopwatch center button toggles Start/Pause; a running stopwatch shows `Pause`, a stopped one shows `Start`.
- Timer keypad entry appends digits right-to-left; use backspace to clear mistyped digits.
