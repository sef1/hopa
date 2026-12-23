---
name: audio_recorder
platform: android
packages:
  - com.dimowner.audiorecorder
app_names:
  - audio recorder
keywords:
  - record audio
  - audio recording
vlm_first: false
multi_item: false
suppress_early_commit: false
---

## Card
Grant permission dialogs (`Apply`/`OK`), tap Record, wait/Stop, enter the requested filename if prompted, and tap `Save`.

## Pitfalls
- Dismiss any microphone/storage permission prompt first, and confirm `Save` completes after stopping recording.
