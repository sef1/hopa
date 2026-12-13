"""Run several AndroidWorld tasks with the HOPA agent and print a compact summary.

Reuses one env + agent across tasks (the scorer_server stays alive), creating a fresh
suite per task. Prints one line per task: success / run_time / steps / fallback usage.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from android_world import registry, suite_utils
from android_world.env import env_launcher, adb_utils
from aw_agent_p5 import make_setting_transport

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", required=True, help="comma-separated task names")
ap.add_argument("--binary", required=True); ap.add_argument("--server", default=None); ap.add_argument("--gguf", default=None)
ap.add_argument("--adb", required=True); ap.add_argument("--console-port", type=int, default=5554)
ap.add_argument("--max-steps", type=int, default=15); ap.add_argument("--seed", type=int, default=30)
a = ap.parse_args()
TASKS = [t.strip() for t in a.tasks.split(",") if t.strip()]

env = env_launcher.load_and_setup_env(console_port=a.console_port, emulator_setup=False, adb_path=a.adb)
env.hide_automation_ui()
# -no-snapshot boots fresh and emulator_setup=False skips SimpleSMSMessengerApp.setup,
# so the SMS role is still Google Messages and Simple SMS Messenger shows a "Set as
# default" dialog that derails SimpleSmsSend/Reply. Restore AndroidWorld's baseline:
# Android 13 (API 33) keys the default SMS app off the ROLE, not the legacy
# sms_default_application setting (a no-op). Grant the role directly — the
# programmatic equivalent of setup_device/apps.py clicking "Set as default".
adb_utils.set_default_app("sms_default_application", "com.simplemobiletools.smsmessenger", env.controller)
adb_utils.issue_generic_request(
    ["shell", "cmd", "role", "add-role-holder", "android.app.role.SMS", "com.simplemobiletools.smsmessenger"],
    env.controller,
)

agent = __import__("aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]).HopaAWAgentWithMaiFallback(
    env, a.binary, a.server, a.gguf, max_steps=a.max_steps, vlm_only=False, auto_approve=True,
)
agent.setting_reader = make_setting_transport(env.controller)

reg = registry.TaskRegistry().get_registry("android_world")
print("=== HOPA AndroidWorld batch (%d tasks) ===" % len(TASKS), flush=True)
header = "%-32s %8s %10s %7s %s" % ("task", "result", "run_time", "steps", "vlm/pe")
print(header, flush=True)
print("-" * len(header), flush=True)

for task_name in TASKS:
    if task_name not in reg:
        print("%-32s %8s %10s %7s %s" % (task_name, "SKIP", "-", "-", "not in registry"), flush=True)
        continue
    t0 = time.time()
    # slice the shared telemetry log to THIS task: the agent is reused across tasks,
    # so records accumulated before this task belong to earlier tasks.
    telemetry = getattr(agent, "telemetry_logger", None)
    start_idx = len(telemetry.records) if telemetry else 0
    try:
        suite = suite_utils.create_suite(reg, n_task_combinations=1, seed=a.seed, tasks=[task_name], use_identical_params=False)
        suite.suite_family = "android_world"
        res = suite_utils.run(suite, agent, demo_mode=False, return_full_episode_data=True)
        wall = time.time() - t0
        # res is a list of per-task result dicts
        r = res[0] if isinstance(res, list) and res else res
        ok = r.get("is_successful")
        rt = r.get("run_time")
        # count vlm fallback + param-extractor calls from this task's telemetry only
        recs = telemetry.records[start_idx:] if telemetry else []
        vlm = sum(1 for x in recs if x.get("model_role") == "fallback_vlm")
        pe = sum(1 for x in recs if x.get("model_role") == "param_extractor")
        # steps: count executed actions in the episode data if present
        steps = None
        try:
            ep = r.get("episode_data", {}).get("hopa", [{}])
            if ep:
                steps = len(ep[0].get("steps", []))
        except Exception:
            steps = None
        print("%-32s %8s %10.2fs %7s %s" % (task_name, "PASS" if ok else "FAIL", rt if rt is not None else wall, steps if steps is not None else "-", "%d/%d" % (vlm, pe)), flush=True)
    except Exception as e:
        print("%-32s %8s %10s %7s %s  (%s)" % (task_name, "ERROR", "%.2fs" % (time.time()-t0), "-", "-", str(e)[:60]), flush=True)

try:
    agent.close()
except Exception:
    pass
print("=== done ===", flush=True)
