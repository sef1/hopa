"""Detached background launcher for HOPA AndroidWorld run_batch sweeps."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_WORKSPACE_ROOT = os.path.abspath(os.path.join(_REPO_ROOT, ".."))

DEFAULT_PYTHON = os.path.join(_WORKSPACE_ROOT, "android_world", ".venv", "Scripts", "python.exe")
DEFAULT_ADB = r"C:\Android\platform-tools\adb.exe"
DEFAULT_BINARY = os.path.join(
    _REPO_ROOT, "apps", "awbridge", "app", "build", "install", "awbridge", "bin", "awbridge.bat"
)
DEFAULT_SCORER_SERVER = os.path.join(_THIS_DIR, "scorer_server", "build", "scorer_server.exe")
DEFAULT_SCORER_GGUF = os.path.join(_THIS_DIR, "build", "models", "mmbert", "c1_last_f32.gguf")
DEFAULT_MAI_UI_SERVER = os.path.join(_THIS_DIR, "mai_ui_server", "build", "mai_ui_server.exe")
DEFAULT_MMPROJ_GGUF = os.path.join(_THIS_DIR, "build", "models", "mai-ui-2b", "MAI-UI-2B.mmproj-Q8_0.gguf")
DEFAULT_VULKAN_SDK = r"C:\VulkanSDK\1.4.363.0"
DEFAULT_MINGW_BIN = (
    r"C:\Users\h00408159\AppData\Local\Microsoft\WinGet\Packages"
    r"\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
)

QUANT_GGUFS: Dict[str, str] = {
    "Q4_K_M": os.path.join(_THIS_DIR, "build", "models", "mai-ui-2b", "MAI-UI-2B.Q4_K_M.gguf"),
    "Q8_0": os.path.join(_THIS_DIR, "build", "models", "mai-ui-2b", "MAI-UI-2B.Q8_0.gguf"),
}

# Canonical 30-task (seed=30) benchmark suite matching hybrid Q8_0 v2..v5.
DEFAULT_30_TASKS: Tuple[str, ...] = (
    "SystemWifiTurnOff",
    "SystemBluetoothTurnOnVerify",
    "TurnOffWifiAndTurnOnBluetooth",
    "NotesIsTodo",
    "NotesTodoItemCount",
    "SimpleCalendarNextEvent",
    "MarkorCreateNote",
    "MarkorDeleteNote",
    "ExpenseAddSingle",
    "ExpenseDeleteSingle",
    "RecipeAddSingleRecipe",
    "SimpleCalendarAddOneEvent",
    "SimpleSmsReply",
    "ContactsAddContact",
    "ClockStopWatchRunning",
    "SystemBrightnessMinVerify",
    "SystemCopyToClipboard",
    "SimpleCalendarAnyEventsOnDate",
    "TasksHighPriorityTasks",
    "SportsTrackerActivitiesOnDate",
    "MarkorAddNoteHeader",
    "ExpenseAddMultiple",
    "RecipeDeleteSingleRecipe",
    "SimpleCalendarDeleteOneEvent",
    "SimpleSmsSend",
    "ContactsNewContactDraft",
    "ClockTimerEntry",
    "FilesDeleteFile",
    "RetroCreatePlaylist",
    "AudioRecorderRecordAudio",
)


def resolve_quant_gguf(quant: str, override_gguf: Optional[str] = None) -> str:
    """Resolve the MAI-UI-2B GGUF path for Q4_K_M or Q8_0."""
    if override_gguf:
        return os.path.abspath(override_gguf)
    if quant not in QUANT_GGUFS:
        raise ValueError(f"Unsupported quant {quant!r}; expected one of {sorted(QUANT_GGUFS)}")
    return QUANT_GGUFS[quant]


def resolve_tasks(
    *,
    tasks_csv: Optional[str] = None,
    tasks_file: Optional[str] = None,
    slice_spec: Optional[str] = None,
) -> List[str]:
    """Load task names from CLI, file, or DEFAULT_30_TASKS, applying optional START:END slice."""
    if tasks_csv:
        tasks = [t.strip() for t in tasks_csv.split(",") if t.strip()]
    elif tasks_file:
        with open(tasks_file, "r", encoding="utf-8") as fh:
            tasks = [ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")]
    else:
        tasks = list(DEFAULT_30_TASKS)

    if slice_spec:
        parts = slice_spec.split(":", 1)
        if len(parts) != 2:
            raise ValueError(f"Invalid --slice {slice_spec!r}; expected START:END")
        start = int(parts[0]) if parts[0].strip() else None
        end = int(parts[1]) if parts[1].strip() else None
        tasks = tasks[start:end]
    if not tasks:
        raise ValueError("Task list is empty after filtering")
    return tasks


def build_batch_env(
    *,
    quant: str,
    telemetry_path: str,
    base_env: Optional[Dict[str, str]] = None,
    mai_ui_server: str = DEFAULT_MAI_UI_SERVER,
    mai_ui_gguf: Optional[str] = None,
    mmproj_gguf: str = DEFAULT_MMPROJ_GGUF,
    gpu_layers: int = 99,
    ctx: int = 8192,
    max_tokens: int = 1024,
    history_images: int = 1,
    max_pixels: int = 524288,
    qa_max_pixels: int = 786432,
    a11y_in_vlm: bool = True,
    sticky_vlm: str = "0",
    skills_v1: bool = True,
    app_skills: bool = False,
    non_generic: bool = False,
    vlm_backend: str = "mai_ui",
    holo_openai_url: Optional[str] = None,
    holo_top_k: Optional[int] = None,
    mingw_bin: str = DEFAULT_MINGW_BIN,
    vulkan_sdk: str = DEFAULT_VULKAN_SDK,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build subprocess env and explicit override dict for run_batch.py."""
    llm_gguf = resolve_quant_gguf(quant, mai_ui_gguf)
    effective = bool(app_skills or non_generic)
    overrides: Dict[str, str] = {
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
        "PYTHONUTF8": "1",
        "HOPA_SKILLS_V1": "1" if skills_v1 else "0",
        "HOPA_APP_SKILLS": "1" if effective else "0",
        "HOPA_NON_GENERIC": "1" if effective else "0",
        "HOPA_VLM_BACKEND": vlm_backend,
        "HOPA_MAI_UI_STICKY_VLM": str(sticky_vlm),
        "HOPA_MAI_UI_SERVER": mai_ui_server,
        "HOPA_MAI_UI_LLM_GGUF": llm_gguf,
        "HOPA_MAI_UI_MMPROJ_GGUF": mmproj_gguf,
        "HOPA_MAI_UI_QUANTIZATION": quant,
        "HOPA_MAI_UI_GPU_LAYERS": str(int(gpu_layers)),
        "HOPA_MAI_UI_CTX": str(int(ctx)),
        "HOPA_MAI_UI_MAX_TOKENS": str(int(max_tokens)),
        "HOPA_MAI_UI_HISTORY_IMAGES": str(int(history_images)),
        "HOPA_MAI_UI_MAX_PIXELS": str(int(max_pixels)),
        "HOPA_MAI_UI_QA_MAX_PIXELS": str(int(qa_max_pixels)),
        "HOPA_MAI_UI_A11Y_IN_VLM": "1" if a11y_in_vlm else "0",
        "HOPA_TELEMETRY_LOG": telemetry_path,
    }
    if vlm_backend == "holo" and holo_openai_url:
        overrides["HOPA_HOLO_OPENAI_URL"] = holo_openai_url
    if vlm_backend == "holo" and holo_top_k is not None:
        overrides["HOPA_HOLO_TOP_K"] = str(int(holo_top_k))
    if vulkan_sdk and os.path.isdir(vulkan_sdk):
        overrides["VULKAN_SDK"] = vulkan_sdk

    env = dict(os.environ if base_env is None else base_env)
    env.update(overrides)
    if mingw_bin and os.path.isdir(mingw_bin):
        cur_path = env.get("PATH", "")
        if mingw_bin not in cur_path.split(os.pathsep):
            env["PATH"] = mingw_bin + os.pathsep + cur_path if cur_path else mingw_bin
    return env, overrides


def resolve_artifact_paths(quant: str, run_name: Optional[str] = None, out_dir: Optional[str] = None) -> Dict[str, str]:
    """Compute .launch.json, .log, .results.jsonl, and .telemetry.jsonl paths."""
    target_dir = os.path.abspath(out_dir or os.path.join(_THIS_DIR, "build"))
    if not run_name:
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"hybrid_{quant.lower()}_{ts}"
    prefix = os.path.join(target_dir, run_name)
    return {
        "prefix": prefix,
        "launch_json": prefix + ".launch.json",
        "log": prefix + ".log",
        "results_jsonl": prefix + ".results.jsonl",
        "telemetry_jsonl": prefix + ".telemetry.jsonl",
    }


def build_run_batch_cmd(
    *,
    python_exe: str,
    tasks: Sequence[str],
    results_jsonl: str,
    binary: str = DEFAULT_BINARY,
    server: str = DEFAULT_SCORER_SERVER,
    gguf: str = DEFAULT_SCORER_GGUF,
    adb: str = DEFAULT_ADB,
    console_port: int = 5554,
    seed: int = 30,
    max_steps: Optional[int] = None,
    vlm_only: bool = False,
) -> List[str]:
    """Construct the exact command line invoking run_batch.py."""
    cmd = [
        python_exe,
        "-u",
        os.path.join(_THIS_DIR, "run_batch.py"),
        "--tasks",
        ",".join(tasks),
        "--binary",
        binary,
        "--adb",
        adb,
        "--console-port",
        str(int(console_port)),
        "--seed",
        str(int(seed)),
        "--results-out",
        results_jsonl,
    ]
    if vlm_only:
        cmd.append("--vlm-only")
    else:
        if server:
            cmd.extend(["--server", server])
        if gguf:
            cmd.extend(["--gguf", gguf])
    if max_steps is not None:
        cmd.extend(["--max-steps", str(int(max_steps))])
    return cmd


def _creation_flags_for_platform() -> int:
    if os.name != "nt":
        return 0
    return (
        getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )


def launch_batch(args: argparse.Namespace) -> Dict[str, Any]:
    """Prepare artifacts/env and either write dry-run metadata or spawn detached batch."""
    tasks = resolve_tasks(tasks_csv=args.tasks, tasks_file=args.tasks_file, slice_spec=args.slice)
    artifacts = resolve_artifact_paths(args.quant, run_name=args.run_name, out_dir=args.out_dir)
    out_parent = os.path.dirname(artifacts["launch_json"])
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)

    python_exe = args.python or (DEFAULT_PYTHON if os.path.isfile(DEFAULT_PYTHON) else sys.executable)
    # --no-app-skills is a hard disable: it wins over --app-skills. Default stays OFF.
    app_skills = args.app_skills and (not args.no_app_skills)
    env, overrides = build_batch_env(
        quant=args.quant,
        telemetry_path=artifacts["telemetry_jsonl"],
        mai_ui_server=args.mai_ui_server,
        mai_ui_gguf=args.mai_ui_gguf,
        mmproj_gguf=args.mmproj_gguf,
        gpu_layers=args.gpu_layers,
        ctx=args.ctx,
        max_tokens=args.max_tokens,
        history_images=args.history_images,
        max_pixels=args.max_pixels,
        qa_max_pixels=args.qa_max_pixels,
        a11y_in_vlm=not args.no_a11y_in_vlm,
        sticky_vlm=args.sticky_vlm,
        skills_v1=not args.no_skills_v1,
        app_skills=app_skills,
        non_generic=args.non_generic,
        vlm_backend=args.vlm_backend,
        holo_openai_url=args.holo_openai_url,
        holo_top_k=args.holo_top_k,
    )
    cmd = build_run_batch_cmd(
        python_exe=python_exe,
        tasks=tasks,
        results_jsonl=artifacts["results_jsonl"],
        binary=args.binary,
        server=args.server,
        gguf=args.gguf,
        adb=args.adb,
        console_port=args.console_port,
        seed=args.seed,
        max_steps=args.max_steps,
        vlm_only=args.vlm_only,
    )

    meta: Dict[str, Any] = {
        "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "dry_run": bool(args.dry_run),
        "pid": None,
        "returncode": None,
        "quant": args.quant,
        "vlm_only": bool(args.vlm_only),
        "seed": int(args.seed),
        "max_steps": args.max_steps,
        "console_port": int(args.console_port),
        "task_count": len(tasks),
        "tasks": tasks,
        "cmd": cmd,
        "env_overrides": overrides,
        "artifacts": artifacts,
    }

    if not args.dry_run:
        required_paths = [
            python_exe,
            args.binary,
            args.adb,
            overrides["HOPA_MAI_UI_SERVER"],
            overrides["HOPA_MAI_UI_LLM_GGUF"],
            overrides["HOPA_MAI_UI_MMPROJ_GGUF"],
        ]
        if not args.vlm_only:
            required_paths.extend([args.server, args.gguf])
        missing = [p for p in required_paths if p and not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"Missing required binary/model path(s): {missing}")

        log_fh = open(artifacts["log"], "w", encoding="utf-8")
        try:
            popen_kwargs: Dict[str, Any] = {
                "cwd": _THIS_DIR,
                "env": env,
                "stdin": subprocess.DEVNULL,
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = _creation_flags_for_platform()
            else:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kwargs)
            meta["pid"] = proc.pid
            if args.wait:
                meta["returncode"] = proc.wait()
        finally:
            log_fh.close()

    with open(artifacts["launch_json"], "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Detached background launcher for HOPA AndroidWorld batches.")
    ap.add_argument("--quant", required=True, choices=("Q4_K_M", "Q8_0"))
    ap.add_argument("--run-name", default=None, help="artifact basename prefix (without extension)")
    ap.add_argument("--out-dir", default=None, help="output directory (default: integrations/androidworld/build)")
    ap.add_argument("--tasks", default=None, help="comma-separated tasks (default: canonical 30-task suite)")
    ap.add_argument("--tasks-file", default=None, help="newline-separated task file")
    ap.add_argument("--slice", default=None, help="optional START:END slice over task list (e.g. 0:15)")
    ap.add_argument("--dry-run", action="store_true", help="write .launch.json without launching run_batch.py")
    ap.add_argument("--wait", action="store_true", help="wait for batch process to exit instead of returning immediately")
    ap.add_argument("--vlm-only", action="store_true")
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--console-port", type=int, default=5554)
    ap.add_argument("--python", default=None)
    ap.add_argument("--adb", default=DEFAULT_ADB)
    ap.add_argument("--binary", default=DEFAULT_BINARY)
    ap.add_argument("--server", default=DEFAULT_SCORER_SERVER)
    ap.add_argument("--gguf", default=DEFAULT_SCORER_GGUF)
    ap.add_argument("--mai-ui-server", default=DEFAULT_MAI_UI_SERVER)
    ap.add_argument("--mai-ui-gguf", default=None)
    ap.add_argument("--mmproj-gguf", default=DEFAULT_MMPROJ_GGUF)
    ap.add_argument("--gpu-layers", type=int, default=99)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--history-images", type=int, default=1)
    ap.add_argument("--max-pixels", type=int, default=524288)
    ap.add_argument("--qa-max-pixels", type=int, default=786432)
    ap.add_argument("--sticky-vlm", default="0")
    ap.add_argument("--no-a11y-in-vlm", action="store_true")
    ap.add_argument("--no-skills-v1", action="store_true")
    ap.add_argument("--no-app-skills", action="store_true")
    ap.add_argument("--app-skills", action="store_true", help="enable app-specific (non-generic) skill hints")
    ap.add_argument("--non-generic", action="store_true", help="enable the non-generic optimization flag (HOPA_NON_GENERIC=1)")
    ap.add_argument(
        "--vlm-backend",
        default="mai_ui",
        choices=("mai_ui", "holo"),
        help="fallback VLM backend (default: mai_ui)",
    )
    ap.add_argument("--holo-openai-url", default=None, help="OpenAI-compatible endpoint for the holo backend (requires --vlm-backend holo)")
    ap.add_argument("--holo-top-k", type=int, default=None, help="a11y top-K compressor cap for holo decision prompts (emits HOPA_HOLO_TOP_K; requires --vlm-backend holo)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    meta = launch_batch(args)
    sys.stdout.write(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return int(meta["returncode"] or 0) if meta.get("returncode") is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
