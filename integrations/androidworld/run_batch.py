"""Run several AndroidWorld tasks with the HOPA agent and print a compact summary.

Reuses one env + agent across tasks (the scorer_server stays alive), creating a fresh
suite per task. Prints one line per task: success / run_time / steps / fallback usage.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from android_world import registry, suite_utils
from android_world.env import env_launcher
from aw_agent_p5 import make_setting_transport
from run_task import (
    DEFAULT_MIN_STEPS,
    bind_step_budget,
    compute_max_steps,
    setup_emulator_baseline,
)


def classify_result(is_successful):
    """Map AndroidWorld `is_successful` score into PASS (>=1.0), PARTIAL (0<s<1), or FAIL."""
    if isinstance(is_successful, bool):
        return "PASS" if is_successful else "FAIL"
    try:
        score = float(is_successful)
    except (TypeError, ValueError):
        return "FAIL"
    if score >= 1.0:
        return "PASS"
    if score > 0.0:
        return "PARTIAL"
    return "FAIL"


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task names")
    ap.add_argument("--binary", required=True); ap.add_argument("--server", default=None); ap.add_argument("--gguf", default=None)
    ap.add_argument("--adb", required=True); ap.add_argument("--console-port", type=int, default=5554)
    ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--seed", type=int, default=30)
    return ap


def main(argv=None):
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]

    env = env_launcher.load_and_setup_env(console_port=a.console_port, emulator_setup=False, adb_path=a.adb)
    setup_emulator_baseline(env)

    initial_steps = a.max_steps if a.max_steps is not None else DEFAULT_MIN_STEPS
    agent = __import__("aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]).HopaAWAgentWithMaiFallback(
        env, a.binary, a.server, a.gguf, max_steps=initial_steps, vlm_only=False, auto_approve=True,
    )
    agent.setting_reader = make_setting_transport(env.controller)
    bind_step_budget(agent, explicit_max_steps=a.max_steps, default_min=initial_steps)

    reg = registry.TaskRegistry().get_registry("android_world")
    print("=== HOPA AndroidWorld batch (%d tasks) ===" % len(tasks), flush=True)
    header = "%-32s %8s %10s %7s %s" % ("task", "result", "run_time", "steps", "vlm/pe")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "ERROR": 0, "SKIP": 0}
    for task_name in tasks:
        if task_name not in reg:
            counts["SKIP"] += 1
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
            task_obj = suite[task_name][0] if suite.get(task_name) else None
            budget = compute_max_steps(getattr(task_obj, "complexity", None), explicit_max_steps=a.max_steps)
            bind_step_budget(agent, explicit_max_steps=a.max_steps, default_min=budget)
            res = suite_utils.run(suite, agent, demo_mode=False, return_full_episode_data=True)
            wall = time.time() - t0
            # res is a list of per-task result dicts
            r = res[0] if isinstance(res, list) and res else res
            ok = r.get("is_successful")
            status = classify_result(ok)
            counts[status] += 1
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
            print("%-32s %8s %10.2fs %7s %s" % (task_name, status, rt if rt is not None else wall, steps if steps is not None else "-", "%d/%d" % (vlm, pe)), flush=True)
        except Exception as e:
            counts["ERROR"] += 1
            print("%-32s %8s %10s %7s %s  (%s)" % (task_name, "ERROR", "%.2fs" % (time.time()-t0), "-", "-", str(e)[:60]), flush=True)

    try:
        agent.close()
    except Exception:
        pass
    ran = counts["PASS"] + counts["PARTIAL"] + counts["FAIL"] + counts["ERROR"]
    print(
        "=== done: %d/%d PASS (%d PARTIAL, %d FAIL, %d ERROR) ==="
        % (counts["PASS"], ran, counts["PARTIAL"], counts["FAIL"], counts["ERROR"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
