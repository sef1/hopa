# AndroidWorld Runbook (`mmbert` Primary + `MAI-UI-2B` Fallback)

Instructions for booting the Android 13 (API 33) emulator and running `SystemWifiTurnOff` on Windows with the patched `scorer_server` (`c1_last_f32.gguf`) and Vulkan-accelerated `mai_ui_server` (`MAI-UI-2B.Q8_0.gguf` + `mmproj-Q8_0`, recommended per H5 `Q4_K_M` 0/8 vs `Q8_0` 4/8 benchmark).

---

## Prerequisites

- **AVD:** `AndroidWorldAvd` (`android-33`, Pixel 6) with AndroidWorld apps and accessibility forwarder installed.
- **Android SDK tools:** `adb.exe` (`C:\Android\platform-tools\adb.exe`) and `emulator.exe` (`C:\Android\emulator\emulator.exe`).
- **AndroidWorld checkout & Python 3.12 venv:** `android_world` (`55ddaf5`) at `C:\h00408159\projects\android_world` with `.venv\Scripts\python.exe`.
- **JDK 17** (for `awbridge.bat`).
- **Artifacts in `integrations/androidworld/`:**
  - `scorer_server\build\scorer_server.exe` (built statically with `DROIDFLOW_MMBERT_PACKED`; see `scorer_server/BUILD.md`).
  - `build\models\mmbert\c1_last_f32.gguf` (`577,439,712` bytes, SHA-256 `c87096534709889f4a6a1a1bd206694dbd4160b7e4bffd3a1afd17bcfc53db6d` from `sef1/android-ui-action-scorer-mmbert-small-v2-repaired`).
  - `mai_ui_server\build\mai_ui_server.exe` (Vulkan build with `C:\VulkanSDK\1.4.363.0` when `HOPA_MAI_UI_GPU_LAYERS > 0`).
  - `build\models\mai-ui-2b\MAI-UI-2B.Q8_0.gguf` (recommended per verified H5 `Q4_K_M` 0/8 vs `Q8_0` 4/8 benchmark and the final 115-task vlm-only results — Q8_0 `35/115` 30.4% vs Q4_K_M `21/115` 18.3%, see `BENCHMARK_RESULTS.md`; `MAI-UI-2B.Q4_K_M.gguf` optional for lower memory/higher tok/s) and `MAI-UI-2B.mmproj-Q8_0.gguf`.

> **Note:** Run these commands from a standard Windows PowerShell window (not a proxy-restricted shell without `no_proxy` for `127.0.0.1`, which blocks the emulator's internal loopback gRPC startup).

---

## 1. Download `c1_last_f32.gguf` (One-Time Setup)

If `build\models\mmbert\c1_last_f32.gguf` is not yet present:

```powershell
$mmbertDir = "integrations\androidworld\build\models\mmbert"
New-Item -ItemType Directory -Force -Path $mmbertDir | Out-Null
curl.exe -L --fail -o "$mmbertDir\c1_last_f32.gguf" `
  "https://huggingface.co/sef1/android-ui-action-scorer-mmbert-small-v2-repaired/resolve/main/c1_last_f32.gguf"
(Get-FileHash -Algorithm SHA256 "$mmbertDir\c1_last_f32.gguf").Hash
# Expected: c87096534709889f4a6a1a1bd206694dbd4160b7e4bffd3a1afd17bcfc53db6d
```

---

## 2. Launch the Emulator

Start `AndroidWorldAvd` with `-grpc 8554` from a normal PowerShell window:

```powershell
Start-Process "C:\Android\emulator\emulator.exe" -ArgumentList '-avd','AndroidWorldAvd','-no-snapshot','-grpc','8554'

& "C:\Android\platform-tools\adb.exe" wait-for-device
while (($( & "C:\Android\platform-tools\adb.exe" -s emulator-5554 shell getprop sys.boot_completed 2>$null ) -replace '\s','') -ne '1') {
  Start-Sleep -Seconds 2
}
```

> **Tip:** If a run fails with `Could not get a11y tree` or `emulator-5554 offline`, kill QEMU/emulator and relaunch with the same command — the accessibility forwarder can degrade after long uptime.

---

## 3. Configure PowerShell Environment

```powershell
$REPO = "C:\h00408159\projects\hopa"
$mingw = "C:\Users\h00408159\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
$env:PATH = "$mingw;$env:PATH"          # needed if mai_ui_server.exe links MinGW DLLs dynamically
$env:PYTHONUTF8 = "1"
$env:VULKAN_SDK = "C:\VulkanSDK\1.4.363.0"

# Primary rule layer + MAI-UI-2B fallback configuration
$env:HOPA_SKILLS_V1 = "1"
$env:HOPA_NON_GENERIC = "0"          # non-generic/app-specific optimization flag (default 0 = OFF)
$env:HOPA_APP_SKILLS = "0"           # backward-compatible alias for HOPA_NON_GENERIC (default 0 = OFF)
$env:HOPA_MAI_UI_SERVER = "$REPO\integrations\androidworld\mai_ui_server\build\mai_ui_server.exe"
$env:HOPA_MAI_UI_LLM_GGUF = "$REPO\integrations\androidworld\build\models\mai-ui-2b\MAI-UI-2B.Q8_0.gguf"
$env:HOPA_MAI_UI_MMPROJ_GGUF = "$REPO\integrations\androidworld\build\models\mai-ui-2b\MAI-UI-2B.mmproj-Q8_0.gguf"
$env:HOPA_MAI_UI_QUANTIZATION = "Q8_0"   # inferred automatically from *q8_0*.gguf when unset

# Optional speed / window / telemetry knobs (defaults shown)
$env:HOPA_MAI_UI_GPU_LAYERS = "99"      # 0 = CPU, 99 = full Vulkan offload
$env:HOPA_MAI_UI_CTX = "8192"           # context window tokens (default: 8192)
$env:HOPA_MAI_UI_MAX_TOKENS = "1024"    # max decode tokens per VLM call (default: 1024)
$env:HOPA_MAI_UI_HISTORY_IMAGES = "3"   # 1..3 screenshots in VLM sliding window (default: 3)
$env:HOPA_MAI_UI_MAX_PIXELS = "524288"  # 512*32*32 navigation default (262144 fast, 786432 high-res)
$env:HOPA_MAI_UI_QA_MAX_PIXELS = "786432"  # 768*32*32 QA/OCR default for answer_query
$env:HOPA_MAI_UI_A11Y_IN_VLM = "1"      # 1 = append compact A11y summary to user turn, 0 = pure-vision A/B
$env:HOPA_MAI_UI_STICKY_VLM = "0"       # 0 = trigger-scoped sticky (default), 1 = always sticky, never = off
$env:HOPA_TELEMETRY_LOG = "$REPO\integrations\androidworld\build\telemetry.jsonl"
```

---

## 4. Run `SystemWifiTurnOff`

### A. Full Pipeline (`mmbert` Primary + `MAI-UI-2B` Fallback)

Use `c1_last_f32.gguf` (not `mmbert_history6_f32.gguf`, which uses a different checkpoint/training mix and under-scores `Network & internet` on Settings home):

```powershell
Set-Location "$REPO\integrations\androidworld"
$py = "C:\h00408159\projects\android_world\.venv\Scripts\python.exe"

foreach ($seed in 11, 12) {
  & $py run_task.py `
    --task SystemWifiTurnOff --auto-approve `
    --binary "$REPO\apps\awbridge\app\build\install\awbridge\bin\awbridge.bat" `
    --server "$REPO\integrations\androidworld\scorer_server\build\scorer_server.exe" `
    --gguf "$REPO\integrations\androidworld\build\models\mmbert\c1_last_f32.gguf" `
    --adb "C:\Android\platform-tools\adb.exe" --console-port 5554 `
    --seed $seed --max-steps 15
}
```

### B. VLM-Only Mode (Skip `mmbert` Scorer)

```powershell
Set-Location "$REPO\integrations\androidworld"
$py = "C:\h00408159\projects\android_world\.venv\Scripts\python.exe"

& $py run_task.py `
  --task SystemWifiTurnOff --vlm-only --auto-approve `
  --binary "$REPO\apps\awbridge\app\build\install\awbridge\bin\awbridge.bat" `
  --adb "C:\Android\platform-tools\adb.exe" --console-port 5554 `
  --seed 11 --max-steps 15
```

### Flags Summary
- `--auto-approve`: Required for benchmark tasks where the VLM's `<thinking>` includes commit keywords (`save`, `confirm`, `send`, etc.) so the safety hook does not halt the episode.
- `HOPA_SKILLS_V1=1`: Enables the rule/probe layer (`skill_v1` + `settings get global wifi_on` verification) alongside the `mmbert` ranker.
- Expect `Task Successful ✅; Turn wifi off.` and a `RESULT` summary line (`is_successful: 1.0`).

---

## 5. Holo3.1-4B Fallback Backend (`HOPA_VLM_BACKEND=holo`)

Holo3.1-4B (H Company, Apache-2.0) is an optional tool-calling VLM fallback
backend, switchable with `HOPA_VLM_BACKEND=holo`. It is served by `llama-server`
(OpenAI-compatible `/v1/chat/completions`) using the model's native Jinja
template; the client drives it through OpenAI tool-calling (`tools` +
`tool_choice=required`, where the `answer`/`terminate` tools end the loop).

> **Note:** Launching and running Holo does **not** require `mai_ui_server` — it
> only needs `llama-server` (Section B) and the two model files (Section A).

### A. Model Files + Fetch Script

```
integrations/androidworld/build/models/holo-3.1-4b/Holo-3.1-4B-q4_k_m.gguf   (3.59 GB)
integrations/androidworld/build/models/holo-3.1-4b/Holo-3.1-4B-q8_0.mmproj   (367 MB)
```

Download and size-verify them from the repo root:

```powershell
.\tools\scripts\fetch-holo-3.1-4b-model.ps1            # download + verify sizes
.\tools\scripts\fetch-holo-3.1-4b-model.ps1 -DryRun    # print URLs/paths/sizes only
.\tools\scripts\fetch-holo-3.1-4b-model.ps1 -Force     # re-download existing files
```

### B. Obtaining / Building `llama-server`

The repo vendors llama.cpp v1.0.0 source at
`integrations/androidworld/mai_ui_server/build/_deps/llama-src`, but
`mai_ui_server/CMakeLists.txt` sets `LLAMA_BUILD_SERVER=OFF` (it only builds the
`libmtmd`-based `mai_ui_server`), so `llama-server` is **not** produced by that
CMake. Obtain it one of two ways:

1. Build the `server` target from the vendored source:

```powershell
$llama = "integrations/androidworld/mai_ui_server/build/_deps/llama-src"
cmake -S "$llama" -B "$llama\..\llama-server-build" -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=ON
cmake --build "$llama\..\llama-server-build" --target llama-server --config Release
```

2. Or download the official llama.cpp release build (`llama-server.exe`) from
   https://github.com/ggml-org/llama.cpp/releases.

### C. Launch `llama-server` (OpenAI-Compatible)

```powershell
$llamaServer = "integrations/androidworld/mai_ui_server/build/_deps/llama-server-build/bin/llama-server.exe"
$models = "integrations/androidworld/build/models/holo-3.1-4b"

& $llamaServer `
  --model "$models\Holo-3.1-4B-q4_k_m.gguf" `
  --mmproj "$models\Holo-3.1-4B-q8_0.mmproj" `
  --jinja `
  --ctx-size 8192 `
  --host 127.0.0.1 --port 8080
```

- `--jinja` enables the model's native chat template (required for Holo's
  tool-calling + thinking format).
- `--mmproj` loads the multimodal projector for screenshot input.

### D. Environment

```powershell
$env:HOPA_VLM_BACKEND = "holo"
$env:HOPA_HOLO_OPENAI_URL = "http://127.0.0.1:8080/v1"   # default value; must be set for the holo backend
$env:HOPA_HOLO_MODEL_NAME = "Holo3.1-4B"                 # default when unset
# optional (defaults shown):
$env:HOPA_HOLO_TEMPERATURE = "0.8"
$env:HOPA_HOLO_MAX_TOKENS = "1024"
$env:HOPA_HOLO_CTX = "8192"
$env:HOPA_HOLO_TIMEOUT_S = "600"
$env:HOPA_HOLO_TOP_K = "8"      # a11y top-K compressor for decision prompts; 0 disables (full tree)

# Shared MAI-UI runtime knobs (flow under HOPA_VLM_BACKEND=holo too):
# HOPA_MAI_UI_MAX_PIXELS, HOPA_MAI_UI_QA_MAX_PIXELS, HOPA_MAI_UI_A11Y_IN_VLM,
# HOPA_MAI_UI_REDACT_LOGS, HOPA_MAI_UI_HISTORY_IMAGES (see Section 3).
```

> **Client-enforced conventions:** temperature `0.8` and thinking (enabled via
> `chat_template_kwargs: {"enable_thinking": true}`), the `tools` +
> `tool_choice=required` call shape, and the screenshot history budget are
> enforced by the Holo client (`holo_client.py` / `holo_fallback.py`), not by
> `llama-server` flags. The Holo sliding window keeps at most
> `MAX_SCREENSHOTS = 3` screenshot turns and also honors
> `HOPA_MAI_UI_HISTORY_IMAGES` (`1..3`, default `3`) — the same window-size knob
> the MAI-UI backend uses. Holo emits coordinates in `[0, 1000]`, which the
> client rescales to the MAI-UI `[0, 999]` contract.

> **A11y top-K compressor:** on action turns (non-query), the Holo controller
> ranks the current a11y nodes by decision relevance and keeps only the top
> `HOPA_HOLO_TOP_K` (default `8`, `0` disables → full tree). QA/query turns
> always keep the full tree. Compressed prompts carry the note
> `UI element coordinates are 0-999; emit tool outputs in 0-1000 (auto-rescaled)`.

> **Shared MAI-UI runtime knobs:** the holo branch seeds `self.mai_config` from
> `MaiUiConfig.from_env()` before copying the five Holo fields
> (`model_name`, `quantization`, `temperature`, `max_tokens`, `context_size`)
> via `holo_client.apply_holo_settings`. All other MAI-UI knobs —
> `HOPA_MAI_UI_MAX_PIXELS`, `HOPA_MAI_UI_QA_MAX_PIXELS`,
> `HOPA_MAI_UI_A11Y_IN_VLM`, `HOPA_MAI_UI_REDACT_LOGS`,
> `HOPA_MAI_UI_HISTORY_IMAGES`, `max_steps` — therefore behave the same under
> both `mai_ui` and `holo`. Holo completion text is whitespace-stripped before
> parsing.

Run the pipeline from Section 4 with `HOPA_VLM_BACKEND=holo` set; the
`--vlm-only` path exercises the fallback VLM directly.

See `BENCHMARK_RESULTS.md` for the final 115-task vlm-only results
(Holo-3.1-4B Q4_K_M `41/115` 35.7% · MAI-UI-2B Q8_0 `35/115` 30.4% ·
MAI-UI-2B Q4_K_M `21/115` 18.3%), per-chunk table, per-call timing, and
methodology.

---

## 6. Batch Runner (`launch_batch.py`)

`launch_batch.py` builds the subprocess environment for `run_batch.py` from
launch flags. The non-generic optimization is **OFF by default** — a plain
`--quant` sweep emits `HOPA_APP_SKILLS=0`, `HOPA_NON_GENERIC=0`, and
`HOPA_VLM_BACKEND=mai_ui`.

### Launch flags

| Flag | Env emitted | Default |
| --- | --- | --- |
| `--app-skills` | `HOPA_APP_SKILLS=1`, `HOPA_NON_GENERIC=1` | off (`0`) |
| `--non-generic` | `HOPA_APP_SKILLS=1`, `HOPA_NON_GENERIC=1` | off (`0`) |
| `--vlm-backend {mai_ui,holo}` | `HOPA_VLM_BACKEND=<value>` | `mai_ui` |
| `--holo-openai-url <url>` | `HOPA_HOLO_OPENAI_URL=<url>` (only when `--vlm-backend holo`) | omitted |
| `--holo-top-k <n>` | `HOPA_HOLO_TOP_K=<n>` (only when `--vlm-backend holo`) | omitted (default `8`) |

- `HOPA_NON_GENERIC` is the primary flag and `HOPA_APP_SKILLS` is a
  backward-compatible alias; enabling either turns on the app-specific
  hints/vetos/routing in `aw_agent_mai_fallback.py` (see `app_skills.is_enabled()`).
- Reproducing the **v5 benchmark** behavior (app-specific skill cards enabled)
  requires an explicit `--app-skills` or `--non-generic`; the generic-only
  default matches a fresh `HOPA_NON_GENERIC=0` environment.

```powershell
# generic-only sweep (default)
& $py launch_batch.py --quant Q8_0 --dry-run

# reproduce v5 non-generic behavior
& $py launch_batch.py --quant Q8_0 --non-generic --dry-run

# holo fallback backend
& $py launch_batch.py --quant Q8_0 --vlm-only --vlm-backend holo `
  --holo-openai-url http://127.0.0.1:8080/v1 --dry-run
```
