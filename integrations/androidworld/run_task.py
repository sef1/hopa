"""Run one AndroidWorld task with the HOPA Decision Model wrapper (emulator already booted).

  python run_task.py --task SystemWifiTurnOff --binary <awbridge> --server <scorer_server> --gguf <model.gguf> \
      --adb <path to adb> [--console-port 5554] [--seed 30] [--max-steps N] [--wall-s 600]

Layers (environment variables, see README): HOPA_SKILLS_ALL_OFF=1 ranker alone; unset = + skill_v0; HOPA_SKILLS_V1=1 = + skill_v1.
Status: written from our live driver's calls. NOT run in this form (the drivers we ran carry private run-control code), so expect to fix small things.
AndroidWorld's task checker is only used to print the result after the run. It is never a stop signal for the agent.
"""
import argparse, os, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from android_world import registry, suite_utils
from android_world.env import env_launcher, adb_utils
from aw_agent_p5 import make_setting_transport

DEFAULT_MIN_STEPS = 15

# Baseline runtime permissions matching android_world/env/setup_device/apps.py so
# -no-snapshot boots (emulator_setup=False) do not stall on runtime permission popups.
STARTUP_PERMISSIONS = (
    ("com.android.camera2", ("android.permission.ACCESS_COARSE_LOCATION",)),
    ("com.simplemobiletools.calendar.pro", (
        "android.permission.READ_CALENDAR",
        "android.permission.WRITE_CALENDAR",
        "android.permission.POST_NOTIFICATIONS",
    )),
    ("com.simplemobiletools.gallery.pro", (
        "android.permission.WRITE_EXTERNAL_STORAGE",
        "android.permission.ACCESS_MEDIA_LOCATION",
        "android.permission.READ_MEDIA_IMAGES",
        "android.permission.READ_MEDIA_VIDEO",
        "android.permission.POST_NOTIFICATIONS",
    )),
    ("com.dimowner.audiorecorder", (
        "android.permission.RECORD_AUDIO",
        "android.permission.POST_NOTIFICATIONS",
    )),
    ("de.dennisguse.opentracks", (
        "android.permission.ACCESS_COARSE_LOCATION",
        "android.permission.ACCESS_FINE_LOCATION",
        "android.permission.POST_NOTIFICATIONS",
    )),
    ("org.videolan.vlc", ("android.permission.POST_NOTIFICATIONS",)),
    ("code.name.monkey.retromusic", (
        "android.permission.READ_MEDIA_AUDIO",
        "android.permission.POST_NOTIFICATIONS",
    )),
    ("com.simplemobiletools.smsmessenger", (
        "android.permission.READ_SMS",
        "android.permission.SEND_SMS",
        "android.permission.RECEIVE_SMS",
        "android.permission.READ_CONTACTS",
        "android.permission.POST_NOTIFICATIONS",
    )),
    ("com.google.android.contacts", (
        "android.permission.READ_CONTACTS",
        "android.permission.WRITE_CONTACTS",
        "android.permission.POST_NOTIFICATIONS",
    )),
)

MANAGE_EXTERNAL_STORAGE_PKGS = (
    "net.gsantner.markor",
    "com.simplemobiletools.gallery.pro",
    "org.videolan.vlc",
)


def compute_max_steps(task_complexity, explicit_max_steps=None, default_min=DEFAULT_MIN_STEPS):
    """Derive episode step budget from task complexity unless --max-steps was given."""
    if explicit_max_steps is not None:
        return int(explicit_max_steps)
    if task_complexity is None:
        return int(default_min)
    return max(int(default_min), int(round(float(task_complexity) * 10)))


def bind_step_budget(agent, explicit_max_steps=None, default_min=DEFAULT_MIN_STEPS):
    """Wrap agent.set_max_steps so suite_utils honors dynamic or explicit step budgets."""
    orig_set = getattr(agent, "_orig_set_max_steps", None)
    if orig_set is None:
        orig_set = agent.set_max_steps
        agent._orig_set_max_steps = orig_set

    def _set_budget(n):
        if explicit_max_steps is not None:
            orig_set(int(explicit_max_steps))
        else:
            orig_set(max(int(default_min), int(n)))

    agent.set_max_steps = _set_budget
    return _set_budget


def retry_adb(fn, retries=3, delay=0.5):
    """Run an adb/controller callable with bounded retries on transient failure."""
    last_err = None
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < attempts and delay > 0:
                time.sleep(delay)
    raise last_err


def setup_emulator_baseline(env, retries=2):
    """Restore AndroidWorld baseline SMS role + runtime permissions on -no-snapshot boots."""
    try:
        env.hide_automation_ui()
    except Exception:
        pass
    ctrl = getattr(env, "controller", env)
    a11y_enabled = False
    try:
        retry_adb(
            lambda: adb_utils.issue_generic_request(
                ["shell", "settings", "put", "secure", "accessibility_enabled", "1"],
                ctrl,
            ),
            retries=retries,
        )
        a11y_enabled = True
    except Exception:
        a11y_enabled = False

    sms_role = False
    try:
        retry_adb(
            lambda: adb_utils.set_default_app(
                "sms_default_application", "com.simplemobiletools.smsmessenger", ctrl
            ),
            retries=retries,
        )
        retry_adb(
            lambda: adb_utils.issue_generic_request(
                ["shell", "cmd", "role", "add-role-holder", "android.app.role.SMS", "com.simplemobiletools.smsmessenger"],
                ctrl,
            ),
            retries=retries,
        )
        sms_role = True
    except Exception:
        sms_role = False

    installed = None
    try:
        pkgs = adb_utils.get_all_package_names(ctrl)
        if pkgs:
            installed = set(pkgs)
    except Exception:
        installed = None

    granted, appops = 0, 0
    for pkg, perms in STARTUP_PERMISSIONS:
        if installed is not None and pkg not in installed:
            continue
        for perm in perms:
            try:
                adb_utils.grant_permissions(pkg, perm, ctrl)
                granted += 1
            except Exception:
                pass
    for pkg in MANAGE_EXTERNAL_STORAGE_PKGS:
        if installed is not None and pkg not in installed:
            continue
        try:
            adb_utils.issue_generic_request(
                ["shell", "appops", "set", pkg, "MANAGE_EXTERNAL_STORAGE", "allow"],
                ctrl,
            )
            appops += 1
        except Exception:
            pass
    return {"accessibility_enabled": a11y_enabled, "sms_role": sms_role, "granted": granted, "appops": appops}


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="AndroidWorld task class name, e.g. SystemWifiTurnOff")
    ap.add_argument("--binary", required=True); ap.add_argument("--server", default=None); ap.add_argument("--gguf", default=None)
    ap.add_argument("--adb", required=True); ap.add_argument("--console-port", type=int, default=5554)
    ap.add_argument("--seed", type=int, default=30); ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--wall-s", type=int, default=600)
    ap.add_argument("--vlm-only", action="store_true", help="skip the mmbert scorer and route every step to MAI-UI-2B")
    ap.add_argument("--allow-mock-vlm", action="store_true", help="use the mock VLM when --vlm-only is set but no real MAI-UI-2B weights are configured")
    ap.add_argument("--files-disposable-root", metavar="CONFIGURED_BENCHMARK_ROOT", help="enable the Files verifier only on a private disposable AVD, using the task's configured root name; independently checks the primary provider and UI title")
    ap.add_argument("--auto-approve", action="store_true", help="auto-approve destructive/commit MAI-UI-2B actions (benchmark mode)")
    return ap


def main(argv=None):
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    if not a.vlm_only and (not a.server or not a.gguf):
        ap.error("--server and --gguf are required unless --vlm-only is set")

    env = env_launcher.load_and_setup_env(console_port=a.console_port, emulator_setup=False, adb_path=a.adb)
    setup_emulator_baseline(env)
    suite = suite_utils.create_suite(
        registry.TaskRegistry().get_registry("android_world"),
        n_task_combinations=1,
        seed=a.seed,
        tasks=[a.task],
        use_identical_params=False,
    )
    suite.suite_family = "android_world"
    task_obj = suite[a.task][0] if suite.get(a.task) else None
    budget = compute_max_steps(getattr(task_obj, "complexity", None), explicit_max_steps=a.max_steps)

    agent = (
        __import__("aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]).HopaAWAgentWithMaiFallback(
            env, a.binary, None, None, max_steps=budget,
            vlm_only=True, allow_mock_vlm=a.allow_mock_vlm, auto_approve=a.auto_approve,
        )
        if a.vlm_only
        else __import__("aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]).HopaAWAgentWithMaiFallback(
            env, a.binary, a.server, a.gguf, max_steps=budget,
            vlm_only=False, auto_approve=a.auto_approve,
        )
    )
    agent.setting_reader = make_setting_transport(env.controller)   # independent Settings reader; without it the toggle probe fails closed
    if a.files_disposable_root is not None:
        from app_skills.files_emulator_reader import make_reader
        agent.files_target_reader = make_reader(a.adb, a.console_port, a.files_disposable_root)
    bind_step_budget(agent, explicit_max_steps=a.max_steps, default_min=budget)

    def _timeout(*_): raise TimeoutError("wall cap %d s" % a.wall_s)
    # SIGALRM is Unix-only; on Windows the wall cap is skipped and --max-steps is the
    # only bound (the awbridge child dies with this process when it exits).
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _timeout); signal.alarm(a.wall_s)
    t0 = time.time()
    try:
        res = suite_utils.run(suite, agent, demo_mode=False, return_full_episode_data=True)
        print("RESULT", a.task, res)
    except TimeoutError as e:
        print("WALL_CAP", e)
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        try:
            agent.close()
        except Exception:
            pass
        print("seconds %.0f" % (time.time() - t0))


if __name__ == "__main__":
    main()
