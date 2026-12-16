"""Run AndroidWorld tasks with the HOPA agent and print a compact summary.

Reuses one env + agent across tasks (the scorer_server stays alive), creating a fresh
suite per task. Prints one line per task: result / run_time / steps / calls, then an
aggregate summary with pass rate, mean success, calls by role, tokens and LLM cost.
Results are also written to CSV + JSON next to this folder unless --out is given.
"""
import argparse, csv, datetime, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mai_ui_fallback import load_env_file
load_env_file()
from android_world import registry, suite_utils
from android_world.env import env_launcher
from aw_agent_p5 import make_setting_transport
from run_task import (
    DEFAULT_MIN_STEPS,
    bind_step_budget,
    compute_max_steps,
    setup_emulator_baseline,
)

LLM_ROLES = ("fallback_vlm", "answer_qa", "param_extractor")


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


def numeric_score(is_successful):
    if isinstance(is_successful, bool):
        return 1.0 if is_successful else 0.0
    try:
        score = float(is_successful)
    except (TypeError, ValueError):
        return 0.0
    return score if score == score else 0.0  # NaN -> 0


def summarize_records(recs):
    """Aggregate model call count, per-role counts, and token usage from telemetry."""
    roles = {}
    prompt_tokens = 0
    generated_tokens = 0
    llm_calls = 0
    for rec in recs:
        role = rec.get("model_role") or "unknown"
        roles[role] = roles.get(role, 0) + 1
        if role == "primary_scorer":
            continue
        llm_calls += 1
        prompt_tokens += int(rec.get("prompt_tokens") or 0)
        generated_tokens += int(rec.get("generated_tokens") or 0)
    return {
        "llm_calls": llm_calls,
        "roles": roles,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
    }


def llm_cost(prompt_tokens, generated_tokens):
    """Return cost in USD if price env vars are set, else None."""
    try:
        in_price = float(os.environ.get("HOPA_LLM_INPUT_COST_PER_1M", "") or "nan")
        out_price = float(os.environ.get("HOPA_LLM_OUTPUT_COST_PER_1M", "") or "nan")
    except ValueError:
        return None
    if in_price != in_price or out_price != out_price:  # NaN check
        return None
    return (prompt_tokens / 1_000_000.0) * in_price + (generated_tokens / 1_000_000.0) * out_price


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task names, or 'all' for the 116-task suite")
    ap.add_argument("--binary", required=True); ap.add_argument("--server", default=None); ap.add_argument("--gguf", default=None)
    ap.add_argument("--adb", required=True); ap.add_argument("--console-port", type=int, default=5554)
    ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--vlm-only", action="store_true", help="skip the mmbert scorer and route every step to the VLM endpoint")
    ap.add_argument("--allow-mock-vlm", action="store_true", help="use the mock VLM when --vlm-only is set but no real weights/endpoint are configured")
    ap.add_argument("--out", default=None, help="output path prefix for .csv and .json (default: build/batch_results_<utc>)")
    return ap


def main(argv=None):
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    if not a.vlm_only and (not a.server or not a.gguf):
        ap.error("--server and --gguf are required unless --vlm-only is set")
    if a.tasks.strip().lower() == "all":
        tasks = sorted(registry.TaskRegistry().get_registry("android_world").keys())
    else:
        tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]

    env = env_launcher.load_and_setup_env(console_port=a.console_port, emulator_setup=False, adb_path=a.adb)
    setup_emulator_baseline(env)

    initial_steps = a.max_steps if a.max_steps is not None else DEFAULT_MIN_STEPS
    agent = __import__("aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]).HopaAWAgentWithMaiFallback(
        env, a.binary, None if a.vlm_only else a.server, None if a.vlm_only else a.gguf,
        max_steps=initial_steps, vlm_only=a.vlm_only, allow_mock_vlm=a.allow_mock_vlm, auto_approve=True,
    )
    agent.setting_reader = make_setting_transport(env.controller)
    bind_step_budget(agent, explicit_max_steps=a.max_steps, default_min=initial_steps)

    reg = registry.TaskRegistry().get_registry("android_world")
    print("=== HOPA AndroidWorld batch (%d tasks%s) ===" % (len(tasks), ", vlm-only" if a.vlm_only else ""), flush=True)
    header = "%-32s %8s %10s %7s %9s %7s %7s" % ("task", "result", "run_time", "steps", "llm/pe", "ptok", "gtok")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "ERROR": 0, "SKIP": 0}
    rows = []
    total_records = []
    for task_name in tasks:
        if task_name not in reg:
            counts["SKIP"] += 1
            print("%-32s %8s %10s %7s %9s %7s %7s" % (task_name, "SKIP", "-", "-", "-", "-", "-"), flush=True)
            rows.append({"task": task_name, "status": "SKIP", "is_successful": "", "run_time_s": "",
                         "wall_s": "", "steps": "", "llm_calls": "", "param_extractor_calls": "",
                         "prompt_tokens": "", "generated_tokens": "", "error": "not in registry"})
            continue
        t0 = time.time()
        # slice the shared telemetry log to THIS task: the agent is reused across tasks,
        # so records accumulated before this task belong to earlier tasks.
        telemetry = getattr(agent, "telemetry_logger", None)
        start_idx = len(telemetry.records) if telemetry else 0
        row = {"task": task_name, "status": "", "is_successful": "", "run_time_s": "",
               "wall_s": "", "steps": "", "llm_calls": "", "param_extractor_calls": "",
               "prompt_tokens": "", "generated_tokens": "", "error": ""}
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
            recs = telemetry.records[start_idx:] if telemetry else []
            total_records.extend(recs)
            stats = summarize_records(recs)
            # steps: count executed actions in the episode data if present
            steps = None
            try:
                ep = r.get("episode_data", {}).get("hopa", [{}])
                if ep:
                    steps = len(ep[0].get("steps", []))
            except Exception:
                steps = None
            pe = stats["roles"].get("param_extractor", 0)
            exc_info = r.get("exception_info")
            row.update({
                "status": status,
                "is_successful": numeric_score(ok),
                "run_time_s": round(rt if rt is not None else wall, 3),
                "wall_s": round(wall, 3),
                "steps": steps if steps is not None else "",
                "llm_calls": stats["llm_calls"],
                "param_extractor_calls": pe,
                "prompt_tokens": stats["prompt_tokens"],
                "generated_tokens": stats["generated_tokens"],
                "error": (str(exc_info)[:300] if exc_info and not isinstance(exc_info, float) else ""),
            })
            print("%-32s %8s %9.2fs %7s %9s %7d %7d" % (
                task_name, status, rt if rt is not None else wall,
                steps if steps is not None else "-",
                "%d/%d" % (stats["llm_calls"], pe),
                stats["prompt_tokens"], stats["generated_tokens"],
            ), flush=True)
        except Exception as e:
            counts["ERROR"] += 1
            row.update({"status": "ERROR", "wall_s": round(time.time() - t0, 3), "error": str(e)[:300]})
            print("%-32s %8s %10s %7s %9s %7s %7s  (%s)" % (
                task_name, "ERROR", "%.2fs" % (time.time() - t0), "-", "-", "-", "-", str(e)[:60],
            ), flush=True)
        rows.append(row)

    try:
        agent.close()
    except Exception:
        pass
    ran = counts["PASS"] + counts["PARTIAL"] + counts["FAIL"] + counts["ERROR"]
    succeeded = counts["PASS"] + counts["PARTIAL"]
    scores = [float(r["is_successful"]) for r in rows if r.get("is_successful") not in ("", None)]
    mean_success = (sum(scores) / ran) if ran else 0.0
    totals = summarize_records(total_records)
    cost = llm_cost(totals["prompt_tokens"], totals["generated_tokens"])

    summary = {
        "total_entries": len(tasks),
        "ran": ran,
        "passed": counts["PASS"],
        "partial": counts["PARTIAL"],
        "failed": counts["FAIL"],
        "errors": counts["ERROR"],
        "skipped": counts["SKIP"],
        "pass_rate": (counts["PASS"] / ran) if ran else 0.0,
        "partial_rate": (counts["PARTIAL"] / ran) if ran else 0.0,
        "mean_success": mean_success,
        "llm_only": a.vlm_only,
        "llm_calls": totals["llm_calls"],
        "calls_by_role": totals["roles"],
        "prompt_tokens": totals["prompt_tokens"],
        "generated_tokens": totals["generated_tokens"],
        "llm_cost_usd": cost,
    }
    print(
        "=== done: %d/%d PASS (%.1f%%), %d PARTIAL (%.1f%%), %d FAIL, %d ERROR, %d SKIP ==="
        % (counts["PASS"], ran, 100.0 * summary["pass_rate"], counts["PARTIAL"],
           100.0 * summary["partial_rate"], counts["FAIL"], counts["ERROR"], counts["SKIP"]),
        flush=True,
    )
    print("=== mean_success: %.4f (%d scored tasks) ===" % (mean_success, len(scores)), flush=True)
    print("=== LLM calls: %d  %s ===" % (totals["llm_calls"], totals["roles"]), flush=True)
    print("=== tokens: prompt=%d generated=%d ===" % (totals["prompt_tokens"], totals["generated_tokens"]), flush=True)
    if cost is None:
        print("=== cost: n/a (set HOPA_LLM_INPUT_COST_PER_1M and HOPA_LLM_OUTPUT_COST_PER_1M) ===", flush=True)
    else:
        print("=== cost: $%.4f (input $%s/1M, output $%s/1M) ===" % (
            cost, os.environ.get("HOPA_LLM_INPUT_COST_PER_1M"), os.environ.get("HOPA_LLM_OUTPUT_COST_PER_1M"),
        ), flush=True)

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_prefix = a.out or os.path.join("build", "batch_results_%s" % stamp)
    out_dir = os.path.dirname(os.path.abspath(out_prefix))
    os.makedirs(out_dir, exist_ok=True)
    fields = ["task", "status", "is_successful", "run_time_s", "wall_s", "steps",
              "llm_calls", "param_extractor_calls", "prompt_tokens", "generated_tokens", "error"]
    with open(out_prefix + ".csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(out_prefix + ".json", "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=2)
    print("=== results written: %s.csv / .json ===" % out_prefix, flush=True)


if __name__ == "__main__":
    main()
