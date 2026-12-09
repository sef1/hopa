# MAI-UI-2B 4-Bit Multimodal Fallback Setup

This guide explains how to download, configure, build, and tune the 4-bit quantized **MAI-UI-2B** vision-language GUI agent as the fallback to HOPA's `mmbert` / `sef1` primary scorer loop.

---

## 1. Model Artifacts (`Q4_K_M` + `F16`/`Q8_0` `mmproj`)

Download the Apache-2.0 GGUF artifacts from [`mradermacher/MAI-UI-2B-GGUF`](https://huggingface.co/mradermacher/MAI-UI-2B-GGUF):

1. **LLM weights (4-bit quantized):**
   - `MAI-UI-2B.Q4_K_M.gguf` (~1.2–1.5 GB)
2. **Vision projector (`mmproj`):**
   - **Recommended (best accuracy/RAM balance on 8 GB phones):** `MAI-UI-2B.mmproj-Q8_0.gguf`
   - **Alternative (highest precision):** `MAI-UI-2B.mmproj-f16.gguf`
   - **Do NOT use 4-bit quantization (`Q4_*` / `IQ4_*`) for `mmproj`.** Both `MaiUiConfig.validateMmprojPrecision()` (Kotlin) and `validate_mmproj_path()` (Python) reject 4-bit `mmproj` files because 4-bit vision projection degrades `0–999` coordinate grounding.

### Placement on Android

Push both files into app-private storage (auto-discovered by `MaiUiConfigLoader`):

```bash
adb shell mkdir -p /sdcard/Android/data/com.hopa.android/files/mai_ui
adb push MAI-UI-2B.Q4_K_M.gguf /sdcard/Android/data/com.hopa.android/files/mai_ui/
adb push MAI-UI-2B.mmproj-Q8_0.gguf /sdcard/Android/data/com.hopa.android/files/mai_ui/
```

Optionally place a `mai_ui.properties` file in the same directory (or `/data/data/com.hopa.android/files/mai_ui.properties`) to override defaults.

---

## 2. Build Flags & Toolchains

### A. Android Native JNI (`apps/android/engine/llama`)

`apps/android/engine/llama/src/main/cpp/CMakeLists.txt` fetches `ggml-org/llama.cpp` (`v1.0.0`) with `libmtmd` enabled:

> **CI / dependency note:** Verify the resolved `llama.cpp` tag (`git -C <llama.cpp-dir> describe --tags`) stays pinned to `v1.0.0` (or re-verify `mtmd_context_params`, `mtmd_init_from_file`, and `mtmd_helper_bitmap_init_from_buf` signatures if bumping `llama.cpp`).

- `LLAMA_BUILD_MTMD=ON` (forced ON in `CMakeLists.txt`; links `llama` + `mtmd` into `libhopa_llama.so`)
- `HOPA_ENABLE_VULKAN=OFF` (default CPU; pass `-DHOPA_ENABLE_VULKAN=ON` via Gradle `externalNativeBuild.cmake.arguments` when building with Vulkan SDK/NDK support for GPU layer offloading)

```powershell
cd apps/android
.\gradlew.bat :app:assembleDebug "-Phopa.fastDebug=true"
```

### B. Desktop / AndroidWorld `mai_ui_server` + `awbridge`

Build the standalone C++17 `libmtmd` server for desktop/emulator runs:

```bash
cmake -S integrations/androidworld/mai_ui_server -B build/mai_ui_server \
  -DHOPA_ENABLE_VULKAN=OFF
cmake --build build/mai_ui_server --config Release -j
```

Build the pure-JVM `awbridge` runner:

```bash
cd apps/awbridge
gradle :awbridge:installDist
```

#### GPU / Vulkan offload (desktop)

The same `mai_ui_server` binary offloads both the LLM (`n_gpu_layers`) and the vision
tower (`mtmd_context_params.use_gpu`) to Vulkan when built with `HOPA_ENABLE_VULKAN=ON`
and run with `gpu_layers > 0`.

1. Install the Vulkan SDK (Windows via winget; sets `VULKAN_SDK`):

   ```powershell
   winget install KhronosGroup.VulkanSDK --accept-package-agreements --accept-source-agreements
   ```

2. Reconfigure and rebuild with Vulkan:

   ```bash
   cmake -S integrations/androidworld/mai_ui_server -B build/mai_ui_server \
     -DHOPA_ENABLE_VULKAN=ON
   cmake --build build/mai_ui_server --config Release -j
   ```

3. Run with full layer offload (`0` = CPU only, `99` = offload every layer):

   ```powershell
   $env:HOPA_MAI_UI_GPU_LAYERS = "99"
   ```

Measured on an Intel Core Ultra 7 255U (Arc Xe2 iGPU, shared memory): ~2x end-to-end
(prefill 2.1x, decode 3.0x at the 768*32*32 tile budget; the gap widens at smaller tile
budgets). A discrete GPU (CUDA / desktop Vulkan) typically sees 5-15x. A shared-memory
iGPU shares the CPU's memory bus, so it will not match a discrete GPU.

---

## 3. Configuration & Threshold Tuning Knobs

All parameters can be supplied via environment variables (`HOPA_MAI_UI_*`), JVM properties (`-Dhopa.maiui.*`), or `mai_ui.properties`:

| Property (`hopa.maiui.*`) | Env Var (`HOPA_MAI_UI_*`) | Default | Description |
|---|---|---|---|
| `llm_gguf_path` | `HOPA_MAI_UI_LLM_GGUF` | auto-discovered | Path to `MAI-UI-2B.Q4_K_M.gguf` |
| `mmproj_gguf_path` | `HOPA_MAI_UI_MMPROJ_GGUF` | auto-discovered | Path to `F16` or `Q8_0` `mmproj` GGUF |
| `threads` | `HOPA_MAI_UI_THREADS` | `4` (Android: 2–6 cores) | CPU threads for prefill & decode |
| `context_size` | `HOPA_MAI_UI_CTX` | `4096` | KV-cache context tokens |
| `gpu_layers` | `HOPA_MAI_UI_GPU_LAYERS` | `0` | Layers offloaded to Vulkan/GPU |
| `temperature` | `HOPA_MAI_UI_TEMPERATURE` | `0.0` | Greedy decoding by default for deterministic actions |
| `preload` | `HOPA_MAI_UI_PRELOAD` | `false` | Lazy-load on first fallback (`false` avoids OOM alongside `mmbert` on 8 GB devices) |
| `max_history_images` | `HOPA_MAI_UI_HISTORY_IMAGES` | `2` (clamped `1..3`) | Sliding multimodal window size |
| `max_image_pixels` | `HOPA_MAI_UI_MAX_PIXELS` | `786432` (`768*32*32`) | Screenshot tile budget before vision prefill |
| `confidence_threshold` | `HOPA_MAI_UI_CONFIDENCE_THRESHOLD` | `0.30` | Min softmax probability for primary `mmbert` scorer |
| `min_margin` | `HOPA_MAI_UI_MIN_MARGIN` | `0.10` | Min winner-vs-runner-up softmax margin for `mmbert` |
| `max_steps` | `HOPA_MAI_UI_MAX_STEPS` | `15` | Per-turn step cap |
| `redact_logs` | `HOPA_MAI_UI_REDACT_LOGS` | `false` | Redact sensitive tokens/cards/OTPs/typed payloads in JSONL telemetry |

### Fallback Triggers

`ScorerWithVlmFallbackPolicy` (and `ScorerPolicy` in `awbridge`) keeps `mmbert` as the primary path and invokes `MAI-UI-2B` only when:

1. `mmbert` softmax confidence `< confidence_threshold` or margin `< min_margin`.
2. Primary scorer is unavailable or cannot resolve an app/action (`no_matching_app` / `unresolved_action`).
3. Primary app activation fails (`primary_execution_failed`) or multi-step in-app UI navigation exceeds `primaryMaxStepForSingleShot`.

---

## 4. Verification & Dry-Run Tests

```bash
# Pure-JVM unit + integration tests + ktlint
cd apps/awbridge
gradle :contracts:test :runlog:test :agent:test :awbridge:installDist :contracts:ktlintCheck :runlog:ktlintCheck :agent:ktlintCheck

# Python unit tests
cd integrations/androidworld
python -m unittest test_skill_v1 test_mai_ui_fallback
python test_goal_rules.py

# Dry-run end-to-end loop through real awbridge binary
python dry_run_mai_fallback.py --binary ../../apps/awbridge/app/build/install/awbridge/bin/awbridge
```

---

## 5. Sample Unified Runtime Telemetry Output (JSONL)

Every model invocation (`mmbert` primary scorer and `MAI-UI-2B` fallback VLM) logs a uniform JSONL record:

```json
{"timestamp":"2026-12-07T09:00:00Z","request_id":"dry-run-req-1","step_index":0,"model_name":"mmbert-small-ui-scorer","model_role":"primary_scorer","quantization":"fp32","total_runtime_ms":14.82,"image_preprocess_ms":null,"prefill_ms":null,"decode_ms":null,"prompt_tokens":96,"generated_tokens":null,"tokens_per_sec":null,"fallback_triggered":false,"fallback_reason":null,"model_response":"{\"candidate_count\":9,\"top_candidate\":\"node:n1\",\"top_score\":9.0,\"scores\":[9.0,0.0]}"}
{"timestamp":"2026-12-07T09:00:01Z","request_id":"dry-run-req-1","step_index":1,"model_name":"MAI-UI-2B","model_role":"fallback_vlm","quantization":"Q4_K_M","total_runtime_ms":545.1,"image_preprocess_ms":11.4,"prefill_ms":192.4,"decode_ms":340.8,"prompt_tokens":512,"generated_tokens":22,"tokens_per_sec":64.55,"fallback_triggered":true,"fallback_reason":"low_confidence","model_response":"<thinking>Type London into destination field</thinking><tool_call>{\"name\":\"mobile_use\",\"arguments\":{\"action\":\"type\",\"text\":\"London\"}}</tool_call>"}
```
