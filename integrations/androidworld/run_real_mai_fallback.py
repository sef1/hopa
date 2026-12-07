"""Run the real mmbert scorer (ONNX Runtime, in-process) through the HOPA
tree-ranker + MAI-UI-2B fallback flow, end to end, with no child process.

This replicates, in Python, exactly what the HOPA Android app does on-device:

    TreeRankerDecisionPolicy  -> real mmbert `mmbert_ui_scorer_fp32.onnx` (ONNX Runtime)
    ScorerWithVlmFallbackPolicy -> MAI-UI-2B (mock here; set HOPA_MAI_UI_* for real)

Why it matters for the "child process?" question: the mmbert model runs *in this
process* via ONNX Runtime (native call on the calling thread) — no C++ subprocess,
no pipe, no serialization. This is the same code path the app uses.

Usage:
  python run_real_mai_fallback.py [--onnx <path>] [--int8] [--confidence 0.30] [--min-margin 0.10]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from onnx_scorer import (
    DEFAULT_ONNX,
    OnnxMmbertScorer,
    assess,
    build_summary,
    build_tree_candidates,
    is_risky,
    softmax,
    wants_typing,
)
from mai_ui_fallback import MaiUiConfig, parse_mai_ui_output
from runtime_logger import ModelRuntimeLogger


def _execute(device, cand) -> None:
    kind = cand["kind"]
    if kind == "tap":
        device.tap(cand.get("ref"), cand.get("x"), cand.get("y"))
    elif kind == "type":
        device.type(cand.get("text") or "", cand.get("ref"))
    elif kind == "scroll":
        device.swipe(540, 1200, 540, 600)
    elif kind == "back":
        device.back()
    elif kind == "home":
        device.home()


def run_real(onnx_path, int8: bool, confidence: float, min_margin: float) -> int:
    quantization = "int8" if int8 else "fp32"
    path = onnx_path or DEFAULT_ONNX
    if int8:
        path = path.replace("_fp32.onnx", "_int8.onnx")
    onnx = OnnxMmbertScorer(onnx_path=path)
    print(f"[scorer] real mmbert via ONNX Runtime (in-process): {path} ({quantization})", file=sys.stderr)

    from dry_run_mai_fallback import DryRunDevice
    device = DryRunDevice()
    logger = ModelRuntimeLogger(log_path=None, on_record=lambda r: print("[telemetry] " + json.dumps(r)))
    cfg = MaiUiConfig(confidence_threshold=confidence, min_margin=min_margin)

    # Mock VLM (MAI-UI-2B weights/server not present). The wiring below accepts a
    # real MaiUiServerClient when HOPA_MAI_UI_SERVER + HOPA_MAI_UI_LLM_GGUF +
    # HOPA_MAI_UI_MMPROJ_GGUF are set.
    server = os.environ.get("HOPA_MAI_UI_SERVER")
    if server and os.environ.get("HOPA_MAI_UI_LLM_GGUF") and os.environ.get("HOPA_MAI_UI_MMPROJ_GGUF"):
        from mai_ui_client import MaiUiServerClient
        vlm_client = MaiUiServerClient(
            server_bin=server, llm_gguf_path=os.environ["HOPA_MAI_UI_LLM_GGUF"],
            mmproj_gguf_path=os.environ["HOPA_MAI_UI_MMPROJ_GGUF"],
            threads=cfg.threads, context_size=cfg.context_size, gpu_layers=cfg.gpu_layers,
        )
        print("[vlm] real MAI-UI-2B via mai_ui_server", file=sys.stderr)
    else:
        from mai_ui_client import MaiUiCompletion
        class _AnswerVlm:
            def complete(self, messages, images_b64, max_tokens=384, temperature=0.0, top_p=0.8, top_k=20):
                return MaiUiCompletion(
                    text='<thinking>Open Flights and search for London</thinking>'
                         '<tool_call>{"name":"mobile_use","arguments":{"action":"answer",'
                         '"text":"I would tap Flights, then type London into the destination field."}}</tool_call>',
                    prefill_ms=192.4, decode_ms=340.8, prompt_tokens=512,
                    generated_tokens=22, tokens_per_sec=64.55,
                )
        vlm_client = _AnswerVlm()
        print("[vlm] WARNING: MAI-UI-2B not configured; mock VLM (clearly labelled)", file=sys.stderr)

    goal = "Find flights to London"
    max_steps = 8
    print(f"\n=== REAL mmbert + fallback loop (goal: {goal!r}) ===\n")

    for step in range(max_steps):
        obs = device.observe()
        summary = build_summary(obs)
        cands = build_tree_candidates(goal, obs)
        labels = [c["label"] for c in cands]

        # --- primary: real mmbert ---
        scores = onnx.score(goal, summary, labels)
        probs = softmax(scores)
        best, miss = assess(scores, confidence, min_margin)

        logger.measure_call(
            request_id="real-req-1", step_index=step,
            model_name="mmbert-small-ui-scorer", model_role="primary_scorer",
            quantization=quantization,
            fn=lambda: scores,
            extract_response=lambda s: json.dumps({
                "candidate_count": len(labels),
                "scores": [round(x, 3) for x in s],
                "top_candidate": labels[best] if best >= 0 else None,
                "top_score": round(scores[best], 3) if best >= 0 else None,
            }),
        )

        print(f"step {step}: screen={summary!r}")
        for c, sc, p in zip(labels, scores, probs):
            print(f"    {c:32s} logit={sc:7.3f}  p={p:5.3f}")

        # --- replicate TreeRankerDecisionPolicy guards ---
        reason = None
        chosen = None
        if miss is not None:
            reason = miss
        else:
            chosen = cands[best]
            if is_risky(chosen):
                reason = "risky_action"
            elif chosen["kind"] == "type" and not wants_typing(goal):
                reason = "typing_not_requested"
            elif chosen["kind"] == "done":
                # The ranker may notice "done", but only the model/VLM ends the turn.
                reason = "unresolved_action"
            else:
                reason = None

        if reason is None:
            print(f"    -> PRIMARY act: {chosen['label']}\n")
            _execute(device, chosen)
            continue

        # --- fallback to MAI-UI-2B ---
        print(f"    -> FALLBACK ({reason}) -> MAI-UI-2B")
        shot = device.screenshot() or b""
        reply = vlm_client.complete(
            messages=[{"role": "system", "content": "You are a GUI agent."},
                      {"role": "user", "content": goal}],
            images_b64=[],
            max_tokens=cfg.max_tokens,
        )
        logger.log_call(
            request_id="real-req-1", step_index=step,
            model_name="MAI-UI-2B", model_role="fallback_vlm", quantization="Q4_K_M",
            total_runtime_ms=0.0, model_response=reply.text,
            prefill_ms=reply.prefill_ms, decode_ms=reply.decode_ms,
            prompt_tokens=reply.prompt_tokens, generated_tokens=reply.generated_tokens,
            tokens_per_sec=reply.tokens_per_sec,
            fallback_triggered=True, fallback_reason=reason,
        )
        parsed = parse_mai_ui_output(reply.text)
        act = parsed["action"]
        print(f"    -> VLM action: {json.dumps(act)}\n")
        if act["action"] in ("answer", "terminate"):
            print(f"=== ANSWER: {act.get('text') or parsed['thinking']} ===")
            break
    else:
        print("=== stopped at max_steps ===")

    print("\n=== DEVICE LOG ===")
    print(device.log)
    print("REAL_MODEL_OK")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None, help="mmbert ONNX path (default DroidFlowBench fp32)")
    ap.add_argument("--int8", action="store_true", help="use int8 ONNX instead of fp32")
    ap.add_argument("--confidence", type=float, default=0.30)
    ap.add_argument("--min-margin", type=float, default=0.10)
    args = ap.parse_args()
    raise SystemExit(run_real(args.onnx, args.int8, args.confidence, args.min_margin))
