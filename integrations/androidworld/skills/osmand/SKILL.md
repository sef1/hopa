---
name: osmand
platform: android
packages:
  - net.osmand
app_names:
  - osmand
  - osmand maps
keywords:
  - osmand
  - location marker
  - save a track with waypoints
  - favorite
vlm_first: true
multi_item: false
suppress_early_commit: false
---

## Card
Search (top-left magnifying glass) -> type place -> tap result. Marker: on bottom place sheet tap `Marker` (flag icon) — never loop `wait`. Favorite: tap `Add`/star -> `Save`. Waypoint track: `≡` -> `Plan a route` -> `Create new route` -> add each waypoint in exact listed order -> `Save` track.

## Pitfalls
- After tapping a search result, expand or scroll the bottom place card if `Marker` or `Add` is not immediately visible; never repeat `wait`.
