---
name: camera
platform: android
packages:
  - com.android.camera2
app_names:
  - camera
keywords:
  - take one photo
  - take one video
vlm_first: true
multi_item: false
suppress_early_commit: false
---

## Card
Dismiss any one-time prompt -> check bottom mode: switch to `Photo` (for photo) or `Video` (for video) -> tap round shutter once (for video, tap again to stop recording) -> verify bottom-right preview thumbnail updated before `terminate('success')`.

## Pitfalls
- Do not repeatedly tap shutter if a capture already updated the preview thumbnail.
