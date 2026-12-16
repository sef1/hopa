"""Run several AndroidWorld tasks with the HOPA agent and print a compact summary.

Reuses one env + agent across tasks (the scorer_server stays alive), creating a fresh
suite per task. Prints one line per task: success / run_time / steps / fallback usage,
and optionally emits one structured JSONL record per task via ``--results-out``.
"""
import argparse
import datetime as _dt
import json
import os
import sys
import time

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


def _numeric_score(is_successful):
    if isinstance(is_successful, bool):
        return 1.0 if is_successful else 0.0
    try:
        if is_successful is None:
            return None
        return float(is_successful)
    except (TypeError, ValueError):
        return None


def detect_quantization(env=None):
    """Resolve active VLM quantization tag from HOPA_MAI_UI_QUANTIZATION or GGUF path."""
    source = env if env is not None else os.environ
    raw_quant = str(source.get("HOPA_MAI_UI_QUANTIZATION") or "").strip()
    if raw_quant:
        return raw_quant
    gguf_name = os.path.basename(str(source.get("HOPA_MAI_UI_LLM_GGUF") or "")).lower()
    if "q8_0" in gguf_name:
        return "Q8_0"
    if "q4_k_m" in gguf_name:
        return "Q4_K_M"
    return "Q4_K_M"


def summarize_telemetry_records(records):
    """Summarize deduplicated per-role counts and VLM timing metrics for one episode."""
    deduped = []
    seen = set()
    for rec in records or ():
        if not isinstance(rec, dict):
            continue
        key = (
            rec.get("step_index"),
            rec.get("model_role"),
            rec.get("model_response"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(rec)

    vlm_recs = [r for r in deduped if r.get("model_role") == "fallback_vlm"]
    pe_recs = [r for r in deduped if r.get("model_role") == "param_extractor"]
    qa_recs = [r for r in deduped if r.get("model_role") == "answer_qa"]
    scorer_steps = {
        r.get("step_index")
        for r in deduped
        if r.get("model_role") == "primary_scorer"
    }

    reasons = {}
    tps_vals = []
    pre_vals = []
    dec_vals = []
    ptok_vals = []
    vlm_rt_total = 0.0
    for r in vlm_recs:
        reason = r.get("fallback_reason")
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        if isinstance(r.get("tokens_per_sec"), (int, float)):
            tps_vals.append(float(r["tokens_per_sec"]))
        if isinstance(r.get("prefill_ms"), (int, float)):
            pre_vals.append(float(r["prefill_ms"]))
        if isinstance(r.get("decode_ms"), (int, float)):
            dec_vals.append(float(r["decode_ms"]))
        if isinstance(r.get("prompt_tokens"), (int, float)):
            ptok_vals.append(float(r["prompt_tokens"]))
        if isinstance(r.get("total_runtime_ms"), (int, float)):
            vlm_rt_total += float(r["total_runtime_ms"])

    return {
        "vlm_calls": len(vlm_recs),
        "raw_vlm_records": sum(
            1 for r in (records or ()) if isinstance(r, dict) and r.get("model_role") == "fallback_vlm"
        ),
        "param_extractor_calls": len(pe_recs),
        "answer_qa_calls": len(qa_recs),
        "scorer_steps": len(scorer_steps),
        "mean_tokens_per_sec": round(sum(tps_vals) / len(tps_vals), 3) if tps_vals else None,
        "mean_prefill_ms": round(sum(pre_vals) / len(pre_vals), 3) if pre_vals else None,
        "mean_decode_ms": round(sum(dec_vals) / len(dec_vals), 3) if dec_vals else None,
        "mean_prompt_tokens": round(sum(ptok_vals) / len(ptok_vals), 1) if ptok_vals else None,
        "total_vlm_runtime_ms": round(vlm_rt_total, 3) if vlm_recs else 0.0,
        "fallback_reasons": reasons,
    }


def build_task_result_record(
    *,
    task,
    result,
    is_successful=None,
    run_time_s=None,
    wall_time_s=None,
    steps=None,
    telemetry_summary=None,
    quant=None,
    vlm_only=False,
    seed=30,
    max_steps=None,
    error=None,
):
    """Build a single per-task structured result dict suitable for JSONL output."""
    ts = telemetry_summary or summarize_telemetry_records(())
    return {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "task": task,
        "result": result,
        "is_successful": _numeric_score(is_successful),
        "run_time_s": round(float(run_time_s), 3) if run_time_s is not None else None,
        "wall_time_s": round(float(wall_time_s), 3) if wall_time_s is not None else None,
        "steps": int(steps) if steps is not None else None,
        "vlm_calls": int(ts.get("vlm_calls", 0)),
        "raw_vlm_records": int(ts.get("raw_vlm_records", 0)),
        "param_extractor_calls": int(ts.get("param_extractor_calls", 0)),
        "answer_qa_calls": int(ts.get("answer_qa_calls", 0)),
        "scorer_steps": int(ts.get("scorer_steps", 0)),
        "quant": quant or detect_quantization(),
        "vlm_only": bool(vlm_only),
        "seed": int(seed),
        "max_steps": int(max_steps) if max_steps is not None else None,
        "mean_tokens_per_sec": ts.get("mean_tokens_per_sec"),
        "mean_prefill_ms": ts.get("mean_prefill_ms"),
        "mean_decode_ms": ts.get("mean_decode_ms"),
        "mean_prompt_tokens": ts.get("mean_prompt_tokens"),
        "total_vlm_runtime_ms": ts.get("total_vlm_runtime_ms", 0.0),
        "fallback_reasons": dict(ts.get("fallback_reasons") or {}),
        "error": error,
    }


def _write_result_record(fh, record):
    if fh is None:
        return
    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    fh.flush()


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task names")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--server", default=None)
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--adb", required=True)
    ap.add_argument("--console-port", type=int, default=5554)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--vlm-only", action="store_true", help="skip primary mmbert scorer")
    ap.add_argument(
        "--results-out",
        default=None,
        help="optional path to write one JSONL summary record per task",
    )
    return ap


def main(argv=None):
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]

    results_fh = None
    if a.results_out:
        out_dir = os.path.dirname(os.path.abspath(a.results_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        results_fh = open(a.results_out, "w", encoding="utf-8")

    env = None
    agent = None
    try:
        env = env_launcher.load_and_setup_env(
            console_port=a.console_port,
            emulator_setup=False,
            adb_path=a.adb,
        )
        setup_emulator_baseline(env)

        initial_steps = a.max_steps if a.max_steps is not None else DEFAULT_MIN_STEPS
        agent_cls = __import__(
            "aw_agent_mai_fallback", fromlist=["HopaAWAgentWithMaiFallback"]
        ).HopaAWAgentWithMaiFallback
        agent = agent_cls(
            env,
            a.binary,
            a.server,
            a.gguf,
            max_steps=initial_steps,
            vlm_only=bool(a.vlm_only),
            auto_approve=True,
        )
        agent.setting_reader = make_setting_transport(env.controller)
        bind_step_budget(agent, explicit_max_steps=a.max_steps, default_min=initial_steps)

        reg = registry.TaskRegistry().get_registry("android_world")
        quant = detect_quantization()
        print("=== HOPA AndroidWorld batch (%d tasks) ===" % len(tasks), flush=True)
        header = "%-32s %8s %10s %7s %s" % ("task", "result", "run_time", "steps", "vlm/pe")
        print(header, flush=True)
        print("-" * len(header), flush=True)

        counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "ERROR": 0, "SKIP": 0}
        for task_name in tasks:
            if task_name not in reg:
                counts["SKIP"] += 1
                print("%-32s %8s %10s %7s %s" % (task_name, "SKIP", "-", "-", "not in registry"), flush=True)
                _write_result_record(
                    results_fh,
                    build_task_result_record(
                        task=task_name,
                        result="SKIP",
                        quant=quant,
                        vlm_only=a.vlm_only,
                        seed=a.seed,
                        max_steps=a.max_steps,
                        error="not in registry",
                    ),
                )
                continue

            t0 = time.time()
            # slice the shared telemetry log to THIS task: the agent is reused across tasks,
            # so records accumulated before this task belong to earlier tasks.
            telemetry = getattr(agent, "telemetry_logger", None)
            start_idx = len(telemetry.records) if telemetry else 0
            try:
                suite = suite_utils.create_suite(
                    reg,
                    n_task_combinations=1,
                    seed=a.seed,
                    tasks=[task_name],
                    use_identical_params=False,
                )
                suite.suite_family = "android_world"
                task_obj = suite[task_name][0] if suite.get(task_name) else None
                budget = compute_max_steps(
                    getattr(task_obj, "complexity", None),
                    explicit_max_steps=a.max_steps,
                )
                bind_step_budget(agent, explicit_max_steps=a.max_steps, default_min=budget)
                res = suite_utils.run(suite, agent, demo_mode=False, return_full_episode_data=True)
                wall = time.time() - t0
                r = res[0] if isinstance(res, list) and res else res
                ok = r.get("is_successful")
                status = classify_result(ok)
                counts[status] += 1
                rt = r.get("run_time")
                recs = telemetry.records[start_idx:] if telemetry else []
                ts = summarize_telemetry_records(recs)
                steps = None
                try:
                    ep = r.get("episode_data", {}).get("hopa", [{}])
                    if ep:
                        steps = len(ep[0].get("steps", []))
                except Exception:
                    steps = None
                print(
                    "%-32s %8s %10.2fs %7s %s"
                    % (
                        task_name,
                        status,
                        rt if rt is not None else wall,
                        steps if steps is not None else "-",
                        "%d/%d" % (ts["vlm_calls"], ts["param_extractor_calls"]),
                    ),
                    flush=True,
                )
                _write_result_record(
                    results_fh,
                    build_task_result_record(
                        task=task_name,
                        result=status,
                        is_successful=ok,
                        run_time_s=rt if rt is not None else wall,
                        wall_time_s=wall,
                        steps=steps,
                        telemetry_summary=ts,
                        quant=quant,
                        vlm_only=a.vlm_only,
                        seed=a.seed,
                        max_steps=budget,
                    ),
                )
            except Exception as e:
                wall = time.time() - t0
                counts["ERROR"] += 1
                recs = telemetry.records[start_idx:] if telemetry else []
                ts = summarize_telemetry_records(recs)
                print(
                    "%-32s %8s %10s %7s %s  (%s)"
                    % (task_name, "ERROR", "%.2fs" % wall, "-", "-", str(e)[:60]),
                    flush=True,
                )
                _write_result_record(
                    results_fh,
                    build_task_result_record(
                        task=task_name,
                        result="ERROR",
                        wall_time_s=wall,
                        telemetry_summary=ts,
                        quant=quant,
                        vlm_only=a.vlm_only,
                        seed=a.seed,
                        max_steps=a.max_steps,
                        error=str(e),
                    ),
                )

        ran = counts["PASS"] + counts["PARTIAL"] + counts["FAIL"] + counts["ERROR"]
        print(
            "=== done: %d/%d PASS (%d PARTIAL, %d FAIL, %d ERROR) ==="
            % (counts["PASS"], ran, counts["PARTIAL"], counts["FAIL"], counts["ERROR"]),
            flush=True,
        )
    finally:
        if agent is not None:
            try:
                agent.close()
            except Exception:
                pass
        if results_fh is not None:
            results_fh.close()


if __name__ == "__main__":
    main()
