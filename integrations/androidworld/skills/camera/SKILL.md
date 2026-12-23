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
Dismiss any one-time prompt, choose `Photo` or `Video` mode, tap the round shutter once (for video, tap again to stop), and confirm the bottom-right preview thumbnail updated. The top-left MODE LIST button switches between Camera (Photo) and Video mode; the current mode is not labeled on the viewfinder.

## Pitfalls
- Do not repeatedly tap the shutter if a capture already updated the preview thumbnail.
