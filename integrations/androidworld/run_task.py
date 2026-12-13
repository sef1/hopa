"""Run one AndroidWorld task with the HOPA Decision Model wrapper (emulator already booted).

  python run_task.py --task SystemWifiTurnOff --binary <awbridge> --server <scorer_server> --gguf <model.gguf> \
      --adb <path to adb> [--console-port 5554] [--seed 30] [--max-steps 15] [--wall-s 600]

Layers (environment variables, see README): HOPA_SKILLS_ALL_OFF=1 ranker alone; unset = + skill_v0; HOPA_SKILLS_V1=1 = + skill_v1.
Status: written from our live driver's calls. NOT run in this form (the drivers we ran carry private run-control code), so expect to fix small things.
AndroidWorld's task checker is only used to print the result after the run. It is never a stop signal for the agent."""
import argparse, os, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from android_world import registry, suite_utils
from android_world.env import env_launcher, adb_utils
from aw_agent_p5 import make_setting_transport
from aw_agent_p6 import HopaAWAgentP6

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True, help="AndroidWorld task class name, e.g. SystemWifiTurnOff")
ap.add_argument("--binary", required=True); ap.add_argument("--server", default=None); ap.add_argument("--gguf", default=None)
ap.add_argument("--adb", required=True); ap.add_argument("--console-port", type=int, default=5554)
ap.add_argument("--seed", type=int, default=30); ap.add_argument("--max-steps", type=int, default=15); ap.add_argument("--wall-s", type=int, default=600)
ap.add_argument("--vlm-only", action="store_true", help="skip the mmbert scorer and route every step to MAI-UI-2B")
ap.add_argument("--allow-mock-vlm", action="store_true", help="use the mock VLM when --vlm-only is set but no real MAI-UI-2B weights are configured")
ap.add_argument("--auto-approve", action="store_true", help="auto-approve destructive/commit MAI-UI-2B actions (benchmark mode)")
a = ap.parse_args()
if not a.vlm_only and (not a.server or not a.gguf):
    ap.error("--server and --gguf are required unless --vlm-only is set")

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
suite = suite_utils.create_suite(registry.TaskRegistry().get_registry("android_world"), n_task_combinations=1, seed=a.seed, tasks=[a.task], use_identical_params=False)
suite.suite_family = "android_world"

agent = (
    __import__("aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]).HopaAWAgentWithMaiFallback(
        env, a.binary, None, None, max_steps=a.max_steps,
        vlm_only=True, allow_mock_vlm=a.allow_mock_vlm, auto_approve=a.auto_approve,
    )
    if a.vlm_only
    else __import__("aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]).HopaAWAgentWithMaiFallback(
        env, a.binary, a.server, a.gguf, max_steps=a.max_steps,
        vlm_only=False, auto_approve=a.auto_approve,
    )
)
agent.setting_reader = make_setting_transport(env.controller)   # independent Settings reader; without it the toggle probe fails closed
_set = agent.set_max_steps
agent.set_max_steps = lambda n: _set(min(int(n), a.max_steps))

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
