"""Compare two AndroidWorld run_batch per-task JSONL result files."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_STATUS_PASS = "PASS"


def load_results(paths_spec: str | Sequence[str]) -> List[Dict[str, Any]]:
    """Load per-task result JSONL records from one path or comma-separated paths.

    If a task appears multiple times, later records override earlier ones while
    preserving first-seen task order.
    """
    if isinstance(paths_spec, str):
        paths = [p.strip() for p in paths_spec.split(",") if p.strip()]
    else:
        paths = [str(p).strip() for p in paths_spec if str(p).strip()]

    by_task: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for path in paths:
        with open(path, "r", encoding="utf-8-sig") as fh:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
                task = str(rec.get("task") or rec.get("task_name") or "").strip()
                if not task:
                    continue
                norm = dict(rec)
                norm["task"] = task
                norm["result"] = str(rec.get("result") or rec.get("status") or "FAIL").upper()
                if "run_time_s" not in norm and rec.get("run_time") is not None:
                    norm["run_time_s"] = rec.get("run_time")
                if task not in by_task:
                    order.append(task)
                by_task[task] = norm
    return [by_task[t] for t in order]


def classify_family(task_name: str) -> str:
    """Map an AndroidWorld task name to a high-level family label."""
    if task_name in {
        "NotesIsTodo",
        "NotesTodoItemCount",
        "NotesMeetingAttendeeCount",
        "NotesRecipeIngredientCount",
        "SimpleCalendarNextEvent",
        "SimpleCalendarAnyEventsOnDate",
        "SimpleCalendarLocationOfEvent",
        "SimpleCalendarEventsInTimeRange",
        "SimpleCalendarEventsInNextWeek",
        "SimpleCalendarFirstEventAfterStartTime",
        "SimpleCalendarEventOnDateAtTime",
        "SimpleCalendarNextMeetingWithPerson",
    } or task_name.startswith(("Tasks", "SportsTracker")):
        return "information_retrieval"
    if task_name.startswith(("System", "TurnOff", "TurnOn")):
        return "system"
    if task_name.startswith("Contacts"):
        return "contacts"
    if task_name.startswith("Clock"):
        return "clock"
    if task_name.startswith("SimpleSms"):
        return "sms"
    if task_name.startswith("SimpleCalendar"):
        return "calendar"
    if task_name.startswith("Markor"):
        return "markor"
    if task_name.startswith("Expense"):
        return "expense"
    if task_name.startswith("Recipe"):
        return "recipe"
    if task_name.startswith("Files"):
        return "files"
    if task_name.startswith("Retro"):
        return "retro_music"
    if task_name.startswith("AudioRecorder"):
        return "media"
    return "other"


def _mean(vals: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if isinstance(v, (int, float))]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 3)


def summarize_side(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate counts, pass rate, runtime, and VLM stats for one run."""
    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "ERROR": 0, "SKIP": 0}
    quants = set()
    for r in records:
        res = str(r.get("result") or "FAIL").upper()
        counts[res] = counts.get(res, 0) + 1
        q = str(r.get("quant") or "").strip()
        if q:
            quants.add(q)
    ran = counts["PASS"] + counts["PARTIAL"] + counts["FAIL"] + counts["ERROR"]
    pass_rate = round((100.0 * counts["PASS"] / ran), 1) if ran else 0.0

    rt_vals = [float(r["run_time_s"]) for r in records if isinstance(r.get("run_time_s"), (int, float))]
    step_vals = [int(r["steps"]) for r in records if isinstance(r.get("steps"), (int, float))]
    vlm_total = sum(int(r.get("vlm_calls") or 0) for r in records)
    pe_total = sum(int(r.get("param_extractor_calls") or 0) for r in records)

    # Weight per-task means by vlm_calls when available so busy episodes count proportionally.
    weighted_tps: List[Tuple[float, int]] = []
    weighted_pre: List[Tuple[float, int]] = []
    weighted_dec: List[Tuple[float, int]] = []
    for r in records:
        w = int(r.get("vlm_calls") or 0) or 1
        if isinstance(r.get("mean_tokens_per_sec"), (int, float)):
            weighted_tps.append((float(r["mean_tokens_per_sec"]), w))
        if isinstance(r.get("mean_prefill_ms"), (int, float)):
            weighted_pre.append((float(r["mean_prefill_ms"]), w))
        if isinstance(r.get("mean_decode_ms"), (int, float)):
            weighted_dec.append((float(r["mean_decode_ms"]), w))

    def _wmean(pairs: List[Tuple[float, int]]) -> Optional[float]:
        denom = sum(w for _, w in pairs)
        if not denom:
            return None
        return round(sum(val * w for val, w in pairs) / denom, 3)

    return {
        "total_records": len(records),
        "ran": ran,
        "counts": counts,
        "pass_rate_pct": pass_rate,
        "quants": sorted(quants),
        "total_run_time_s": round(sum(rt_vals), 2) if rt_vals else 0.0,
        "mean_run_time_s": _mean(rt_vals),
        "total_steps": sum(step_vals),
        "vlm_calls": vlm_total,
        "param_extractor_calls": pe_total,
        "mean_tokens_per_sec": _wmean(weighted_tps),
        "mean_prefill_ms": _wmean(weighted_pre),
        "mean_decode_ms": _wmean(weighted_dec),
    }


def compare_runs(
    baseline_records: Sequence[Dict[str, Any]],
    candidate_records: Sequence[Dict[str, Any]],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
) -> Dict[str, Any]:
    """Compare baseline vs candidate per-task results and compute deltas/transitions."""
    b_map = {r["task"]: r for r in baseline_records}
    c_map = {r["task"]: r for r in candidate_records}

    ordered_tasks: List[str] = []
    for r in candidate_records:
        if r["task"] not in ordered_tasks:
            ordered_tasks.append(r["task"])
    for r in baseline_records:
        if r["task"] not in ordered_tasks:
            ordered_tasks.append(r["task"])

    newly_passing: List[str] = []
    newly_failing: List[str] = []
    unchanged_passing: List[str] = []
    unchanged_failing: List[str] = []
    only_in_baseline: List[str] = []
    only_in_candidate: List[str] = []
    rows: List[Dict[str, Any]] = []
    families: Dict[str, Dict[str, int]] = {}

    for task in ordered_tasks:
        b = b_map.get(task)
        c = c_map.get(task)
        b_res = b["result"] if b else None
        c_res = c["result"] if c else None
        fam = classify_family(task)
        fstat = families.setdefault(fam, {"total": 0, "baseline_pass": 0, "candidate_pass": 0})
        if b is not None and c is not None:
            fstat["total"] += 1
            if b_res == _STATUS_PASS:
                fstat["baseline_pass"] += 1
            if c_res == _STATUS_PASS:
                fstat["candidate_pass"] += 1

        if b is None:
            only_in_candidate.append(task)
            delta = "ONLY_CANDIDATE"
        elif c is None:
            only_in_baseline.append(task)
            delta = "ONLY_BASELINE"
        elif b_res != _STATUS_PASS and c_res == _STATUS_PASS:
            newly_passing.append(task)
            delta = "GAIN"
        elif b_res == _STATUS_PASS and c_res != _STATUS_PASS:
            newly_failing.append(task)
            delta = "REGRESSION"
        elif c_res == _STATUS_PASS:
            unchanged_passing.append(task)
            delta = "SAME_PASS"
        else:
            unchanged_failing.append(task)
            delta = "SAME_FAIL"

        b_rt = b.get("run_time_s") if b else None
        c_rt = c.get("run_time_s") if c else None
        rt_delta = (
            round(float(c_rt) - float(b_rt), 2)
            if isinstance(b_rt, (int, float)) and isinstance(c_rt, (int, float))
            else None
        )
        rows.append(
            {
                "task": task,
                "family": fam,
                "baseline_result": b_res,
                "candidate_result": c_res,
                "delta": delta,
                "baseline_time_s": b_rt,
                "candidate_time_s": c_rt,
                "time_delta_s": rt_delta,
                "baseline_steps": b.get("steps") if b else None,
                "candidate_steps": c.get("steps") if c else None,
                "baseline_vlm": b.get("vlm_calls") if b else None,
                "candidate_vlm": c.get("vlm_calls") if c else None,
                "baseline_pe": b.get("param_extractor_calls") if b else None,
                "candidate_pe": c.get("param_extractor_calls") if c else None,
            }
        )

    b_sum = summarize_side(baseline_records)
    c_sum = summarize_side(candidate_records)
    return {
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "baseline_summary": b_sum,
        "candidate_summary": c_sum,
        "delta_pass_count": c_sum["counts"]["PASS"] - b_sum["counts"]["PASS"],
        "delta_pass_rate_pp": round(c_sum["pass_rate_pct"] - b_sum["pass_rate_pct"], 1),
        "newly_passing": newly_passing,
        "newly_failing": newly_failing,
        "unchanged_passing": unchanged_passing,
        "unchanged_failing": unchanged_failing,
        "only_in_baseline": only_in_baseline,
        "only_in_candidate": only_in_candidate,
        "families": families,
        "rows": rows,
    }


def _fmt_num(val: Optional[float], suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val}{suffix}"


def format_markdown(comp: Dict[str, Any]) -> str:
    """Render a comparison dict as Markdown tables + deltas."""
    b_lbl = comp["baseline_label"]
    c_lbl = comp["candidate_label"]
    bs = comp["baseline_summary"]
    cs = comp["candidate_summary"]

    lines: List[str] = [
        f"## Comparison: {c_lbl} vs {b_lbl}",
        "",
        f"| Metric | {b_lbl} | {c_lbl} | Delta |",
        "|---|---:|---:|---:|",
        (
            f"| Pass Rate | {bs['counts']['PASS']}/{bs['ran']} ({bs['pass_rate_pct']}%) | "
            f"{cs['counts']['PASS']}/{cs['ran']} ({cs['pass_rate_pct']}%) | "
            f"{comp['delta_pass_count']:+d} ({comp['delta_pass_rate_pp']:+.1f} pp) |"
        ),
        (
            f"| Total Runtime | {bs['total_run_time_s']:.1f}s | "
            f"{cs['total_run_time_s']:.1f}s | "
            f"{cs['total_run_time_s'] - bs['total_run_time_s']:+.1f}s |"
        ),
        f"| VLM / PE Calls | {bs['vlm_calls']}/{bs['param_extractor_calls']} | {cs['vlm_calls']}/{cs['param_extractor_calls']} | {cs['vlm_calls'] - bs['vlm_calls']:+d}/{cs['param_extractor_calls'] - bs['param_extractor_calls']:+d} |",
        (
            f"| Mean VLM Speed (tok/s) | {_fmt_num(bs['mean_tokens_per_sec'])} | "
            f"{_fmt_num(cs['mean_tokens_per_sec'])} | "
            + (
                f"{cs['mean_tokens_per_sec'] - bs['mean_tokens_per_sec']:+.2f}"
                if bs["mean_tokens_per_sec"] is not None and cs["mean_tokens_per_sec"] is not None
                else "-"
            )
            + " |"
        ),
        (
            f"| Mean Prefill / Decode (ms) | {_fmt_num(bs['mean_prefill_ms'])} / {_fmt_num(bs['mean_decode_ms'])} | "
            f"{_fmt_num(cs['mean_prefill_ms'])} / {_fmt_num(cs['mean_decode_ms'])} | - |"
        ),
        "",
        f"- **Newly passing ({len(comp['newly_passing'])}):** {', '.join(comp['newly_passing']) if comp['newly_passing'] else 'none'}",
        f"- **Newly failing ({len(comp['newly_failing'])}):** {', '.join(comp['newly_failing']) if comp['newly_failing'] else 'none'}",
        "",
        f"### Per-Task Results",
        "",
        f"| # | Task | {b_lbl} | {c_lbl} | Delta | Time ({b_lbl} -> {c_lbl}) | Steps | VLM/PE |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for idx, row in enumerate(comp["rows"], start=1):
        bt = _fmt_num(row["baseline_time_s"], "s")
        ct = _fmt_num(row["candidate_time_s"], "s")
        bs_steps = row["baseline_steps"] if row["baseline_steps"] is not None else "-"
        cs_steps = row["candidate_steps"] if row["candidate_steps"] is not None else "-"
        bv = row["baseline_vlm"] if row["baseline_vlm"] is not None else "-"
        cv = row["candidate_vlm"] if row["candidate_vlm"] is not None else "-"
        bp = row["baseline_pe"] if row["baseline_pe"] is not None else "-"
        cp = row["candidate_pe"] if row["candidate_pe"] is not None else "-"
        lines.append(
            f"| {idx} | `{row['task']}` | {row['baseline_result'] or '-'} | "
            f"{row['candidate_result'] or '-'} | {row['delta']} | "
            f"{bt} -> {ct} | {bs_steps} -> {cs_steps} | {bv}/{bp} -> {cv}/{cp} |"
        )
    return "\n".join(lines) + "\n"


def format_text(comp: Dict[str, Any]) -> str:
    """Render a compact ASCII summary table."""
    b_lbl = comp["baseline_label"]
    c_lbl = comp["candidate_label"]
    bs = comp["baseline_summary"]
    cs = comp["candidate_summary"]
    out = [
        f"=== {c_lbl} vs {b_lbl} ===",
        f"PASS: {bs['counts']['PASS']}/{bs['ran']} ({bs['pass_rate_pct']}%) -> "
        f"{cs['counts']['PASS']}/{cs['ran']} ({cs['pass_rate_pct']}%) "
        f"[{comp['delta_pass_count']:+d}, {comp['delta_pass_rate_pp']:+.1f} pp]",
        f"Newly passing ({len(comp['newly_passing'])}): {', '.join(comp['newly_passing']) or 'none'}",
        f"Newly failing ({len(comp['newly_failing'])}): {', '.join(comp['newly_failing']) or 'none'}",
        "",
        f"{'task':32s}  {'base':8s}  {'cand':8s}  {'delta':12s}  {'base_s':8s}  {'cand_s':8s}",
        "-" * 86,
    ]
    for r in comp["rows"]:
        out.append(
            f"{r['task']:32s}  {str(r['baseline_result'] or '-'):8s}  "
            f"{str(r['candidate_result'] or '-'):8s}  {r['delta']:12s}  "
            f"{_fmt_num(r['baseline_time_s']):8s}  {_fmt_num(r['candidate_time_s']):8s}"
        )
    return "\n".join(out) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Compare two run_batch --results-out JSONL files.")
    ap.add_argument("--baseline", required=True, help="baseline results JSONL path (or comma-separated paths)")
    ap.add_argument("--candidate", required=True, help="candidate results JSONL path (or comma-separated paths)")
    ap.add_argument("--baseline-label", default="baseline")
    ap.add_argument("--candidate-label", default="candidate")
    ap.add_argument("--format", choices=("markdown", "text", "json"), default="markdown")
    ap.add_argument("--out", default=None, help="optional output file path")
    ap.add_argument(
        "--exit-on-regression",
        action="store_true",
        help="return non-zero exit code if newly_failing is non-empty",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    base_recs = load_results(args.baseline)
    cand_recs = load_results(args.candidate)
    comp = compare_runs(
        base_recs,
        cand_recs,
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
    )
    if args.format == "json":
        rendered = json.dumps(comp, indent=2, ensure_ascii=False) + "\n"
    elif args.format == "text":
        rendered = format_text(comp)
    else:
        rendered = format_markdown(comp)

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(rendered)
    sys.stdout.write(rendered)
    if args.exit_on_regression and comp["newly_failing"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
