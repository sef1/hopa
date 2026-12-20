# HOPA AndroidWorld VLM Benchmark — Final Results (116 use cases × 3 configs)

Date: 2026-12-18 .. 2026-12-20 · Seed: 30 · Mode: vlm-only (no mmbert) ·
NON-GENERIC OFF · HISTORY_IMAGES=1 (fast 1-shot Holo config; adopted after the
chunk-1 rerun: 5/15 fast vs 6/15 slow, within noise) · Chunk-1 C-slow excluded.

## Final pass rates
| Config | Pass | Rate |
|---|---|---|
| C · Holo-3.1-4B Q4_K_M (fast) | 43/116 | 37.1% |
| A · MAI-UI-2B Q8_0 | 35/116 | 30.2% |
| B · MAI-UI-2B Q4_K_M | 21/116 | 18.1% |

## Per-chunk (15 tasks each; chunk 8 = 11)
| Chunk | A/Q8 | B/Q4 | C/Holo |
|---|---|---|---|
| 1 (1-15) | 4 | 1 | 5 |
| 2 (16-30) | 2 | 1 | 6 |
| 3 (31-45) | 7 | 3 | 5 |
| 4 (46-60) | 3 | 3 | 3 |
| 5 (61-75) | 1 | 0 | 3 |
| 6 (76-90) | 7 | 3 | 8 |
| 7 (91-105) | 11 | 9 | 9 |
| 8 (106-116) | 0 | 1 | 4 |

## Decision
Holo-3.1-4B Q4_K_M pairs with mmbert in the hybrid agent: highest accuracy
(37.1% vs 30.2%/18.1%) at ~2x per-call inference cost (~25-35s vs ~12-16s),
acceptable because mmbert carries the in-distribution load.

## Timing (per VLM call)
- A/Q8: prefill ~6.4-9.5s + decode ~5.5-7.3s (~14 tok/s); prompt ~0.8-1.2k tokens
- B/Q4: prefill ~6.1-6.8s + decode ~5-8s (~16-18 tok/s)
- C/Holo: prefill ~11-16s + decode ~12-20s (~10.5 tok/s); prompt ~2.6-3.0k tokens

## Raw artifacts
build/vlm_only_<cfg>_c<chunk><letter>5.results.jsonl (+ .log "=== done: X/5
PASS" summaries, + .telemetry.jsonl) under integrations/androidworld/build/.

## Methodology
- Interleaved A→B→C per 5-task slice, seed 30; wedged/NaN (infra) slices rerun.
- Holo speed fix (task 4.6, commits 5152455f + f0096b0d): replay cap honors
  HOPA_MAI_UI_HISTORY_IMAGES (1-shot) + internal clamp; llama-server without
  --image-min-tokens.
