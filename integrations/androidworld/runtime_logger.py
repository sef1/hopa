"""Unified monotonic runtime & response telemetry logger for all models.

Covers both the primary `mmbert` / `sef1` scorer and the `MAI-UI-2B` fallback
VLM (plus any auxiliary local/cloud models), emitting one JSONL record per
model invocation with `time.perf_counter()` timing and optional redaction.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import threading
import time
from typing import Any, Callable, Dict, Optional

_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_OTP_RE = re.compile(r"(?i)\b(?:code|otp|verification|pin)\D{0,10}(\d{4,8})\b")
_TOKEN_RE = re.compile(
    r"(?i)\b(?:bearer|token|password|passcode)(?:\s+(?:bearer|token|password|passcode))*\s*[:=]?\s*\S{6,}"
)
_HEX_RE = re.compile(r"\b[A-Fa-f0-9]{32,}\b")
_TYPED_JSON_RE = re.compile(r'("text"\s*:\s*")((?:\\.|[^"\\])*)(")')


def redact_sensitive_text(text: str, redact_typed_payloads: bool = True) -> str:
    """Mask card numbers, OTPs, secrets, and optionally typed user payloads."""
    out = _CARD_RE.sub("[redacted]", text)
    out = _OTP_RE.sub(lambda m: m.group(0).replace(m.group(1), "[redacted]"), out)
    out = _TOKEN_RE.sub("[redacted]", out)
    out = _HEX_RE.sub("[redacted]", out)
    if redact_typed_payloads:
        out = _TYPED_JSON_RE.sub(r"\1[redacted]\3", out)
    return out


def _round_ms(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 3)


class ModelRuntimeLogger:
    """Thread-safe JSONL logger recording latency and response for every model call."""

    def __init__(
        self,
        log_path: Optional[str] = None,
        redact_sensitive: bool = False,
        redact_typed_payloads: bool = False,
        on_record: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.log_path = log_path
        self.redact_sensitive = redact_sensitive
        self.redact_typed_payloads = redact_typed_payloads
        self.on_record = on_record
        self._lock = threading.Lock()
        self.records: list[Dict[str, Any]] = []

    def log_call(
        self,
        *,
        request_id: str,
        step_index: int,
        model_name: str,
        model_role: str,
        quantization: str,
        total_runtime_ms: float,
        model_response: str,
        image_preprocess_ms: Optional[float] = None,
        prefill_ms: Optional[float] = None,
        decode_ms: Optional[float] = None,
        prompt_tokens: Optional[int] = None,
        generated_tokens: Optional[int] = None,
        tokens_per_sec: Optional[float] = None,
        fallback_triggered: bool = False,
        fallback_reason: Optional[str] = None,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload_text = (
            redact_sensitive_text(
                model_response,
                redact_typed_payloads=self.redact_typed_payloads,
            )
            if self.redact_sensitive
            else model_response
        )
        record: Dict[str, Any] = {
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "request_id": request_id,
            "step_index": int(step_index),
            "model_name": model_name,
            "model_role": model_role,
            "quantization": quantization,
            "total_runtime_ms": _round_ms(total_runtime_ms),
            "image_preprocess_ms": _round_ms(image_preprocess_ms),
            "prefill_ms": _round_ms(prefill_ms),
            "decode_ms": _round_ms(decode_ms),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "tokens_per_sec": _round_ms(tokens_per_sec),
            "fallback_triggered": bool(fallback_triggered),
            "fallback_reason": fallback_reason,
            "model_response": payload_text,
        }
        if extra_fields:
            record.update(extra_fields)
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.records.append(record)
            if self.log_path:
                parent = os.path.dirname(os.path.abspath(self.log_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        if self.on_record is not None:
            self.on_record(record)
        return record

    def measure_call(
        self,
        *,
        request_id: str,
        step_index: int,
        model_name: str,
        model_role: str,
        quantization: str,
        fn: Callable[[], Any],
        extract_response: Callable[[Any], str],
        extract_metrics: Optional[Callable[[Any], Dict[str, Any]]] = None,
        fallback_triggered: bool = False,
        fallback_reason: Optional[str] = None,
        extra_fields: Optional[Dict[str, Any]] = None,
    ) -> Any:
        t0 = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.log_call(
                request_id=request_id,
                step_index=step_index,
                model_name=model_name,
                model_role=model_role,
                quantization=quantization,
                total_runtime_ms=elapsed_ms,
                model_response=f"ERROR: {type(exc).__name__}: {exc}",
                fallback_triggered=fallback_triggered,
                fallback_reason=fallback_reason,
                extra_fields=extra_fields,
            )
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = extract_metrics(result) if extract_metrics else {}
        self.log_call(
            request_id=request_id,
            step_index=step_index,
            model_name=model_name,
            model_role=model_role,
            quantization=quantization,
            total_runtime_ms=elapsed_ms,
            model_response=extract_response(result),
            image_preprocess_ms=metrics.get("image_preprocess_ms"),
            prefill_ms=metrics.get("prefill_ms"),
            decode_ms=metrics.get("decode_ms"),
            prompt_tokens=metrics.get("prompt_tokens"),
            generated_tokens=metrics.get("generated_tokens"),
            tokens_per_sec=metrics.get("tokens_per_sec"),
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            extra_fields=extra_fields,
        )
        return result


class TimedScorer:
    """Wrap `scorer_client.Scorer` so every primary scorer call is logged."""

    def __init__(
        self,
        scorer: Any,
        logger: ModelRuntimeLogger,
        model_name: str = "mmbert-small-ui-scorer",
        quantization: str = "fp32",
    ) -> None:
        self._scorer = scorer
        self._logger = logger
        self.model_name = model_name
        self.quantization = quantization
        self.request_id = "untracked"
        self.step_index = 0
        self.fallback_triggered = False
        self.fallback_reason: Optional[str] = None

    @property
    def last(self) -> Dict[str, Any]:
        return getattr(self._scorer, "last", {})

    @property
    def p(self) -> Any:
        return getattr(self._scorer, "p", None)

    def set_context(
        self,
        request_id: str,
        step_index: int,
        fallback_triggered: bool = False,
        fallback_reason: Optional[str] = None,
    ) -> None:
        self.request_id = request_id
        self.step_index = step_index
        self.fallback_triggered = fallback_triggered
        self.fallback_reason = fallback_reason

    def score(self, goal_text: str, hist_text: str, screen_text: str, cand_texts: list[str]) -> list[float]:
        def _run() -> list[float]:
            return self._scorer.score(goal_text, hist_text, screen_text, cand_texts)

        def _extract_resp(scores: list[float]) -> str:
            top_idx = max(range(len(scores)), key=lambda i: scores[i]) if scores else -1
            payload: Dict[str, Any] = {
                "candidate_count": len(cand_texts),
                "scores": scores,
            }
            if 0 <= top_idx < len(cand_texts):
                payload["top_candidate"] = cand_texts[top_idx]
                payload["top_score"] = scores[top_idx]
            return json.dumps(payload, ensure_ascii=False)

        def _extract_metrics(_: list[float]) -> Dict[str, Any]:
            last = getattr(self._scorer, "last", {}) or {}
            ptok = last.get("prefix_tokens")
            return {"prompt_tokens": ptok} if ptok is not None else {}

        return self._logger.measure_call(
            request_id=self.request_id,
            step_index=self.step_index,
            model_name=self.model_name,
            model_role="primary_scorer",
            quantization=self.quantization,
            fn=_run,
            extract_response=_extract_resp,
            extract_metrics=_extract_metrics,
            fallback_triggered=self.fallback_triggered,
            fallback_reason=self.fallback_reason,
        )

    def close(self) -> None:
        if hasattr(self._scorer, "close"):
            self._scorer.close()
