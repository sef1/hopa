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
  - `build\models\mai-ui-2b\MAI-UI-2B.Q8_0.gguf` (recommended per verified H5 `Q4_K_M` 0/8 vs `Q8_0` 4/8 benchmark; `MAI-UI-2B.Q4_K_M.gguf` optional for lower memory/higher tok/s) and `MAI-UI-2B.mmproj-Q8_0.gguf`.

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
$env:HOPA_MAI_UI_STICKY_VLM = "0"       # 0 = per-step mmbert/VLM arbitration (default), 1 = sticky VLM after fallback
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
