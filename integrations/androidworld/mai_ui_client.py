"""Python clients for 4-bit quantized MAI-UI-2B via llama.cpp (libmtmd).

Supports:
1. `MaiUiServerClient`: lazy-loaded `mai_ui_server` child process (`llama.cpp` `libmtmd`).
2. `MaiUiOpenAiClient`: optional local `llama-server` OpenAI-compatible multimodal endpoint.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class MaiUiCompletion:
    text: str
    prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    generated_tokens: Optional[int] = None
    tokens_per_sec: Optional[float] = None


def validate_mmproj_path(mmproj_path: str) -> None:
    lower = os.path.basename(mmproj_path).lower()
    for bad in ("q4_0", "q4_1", "q4_k", "iq4_", "q2_k", "q3_k"):
        if bad in lower:
            raise ValueError(
                f"mmproj must use F16 or Q8_0 (not 4-bit quantization): {mmproj_path}"
            )


class MaiUiServerClient:
    """Lazy-loading subprocess client for `mai_ui_server` (`llama.cpp` `libmtmd`)."""

    def __init__(
        self,
        server_bin: str,
        llm_gguf_path: str,
        mmproj_gguf_path: str,
        threads: int = 4,
        context_size: int = 8192,
        gpu_layers: int = 0,
        preload: bool = False,
    ) -> None:
        validate_mmproj_path(mmproj_gguf_path)
        self.server_bin = server_bin
        self.llm_gguf_path = llm_gguf_path
        self.mmproj_gguf_path = mmproj_gguf_path
        self.threads = int(threads)
        self.context_size = int(context_size)
        self.gpu_layers = int(gpu_layers)
        self._proc: Optional[subprocess.Popen[str]] = None
        if preload:
            self.ensure_loaded()

    def is_loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ensure_loaded(self) -> None:
        if self.is_loaded():
            return
        cmd = [
            self.server_bin,
            self.llm_gguf_path,
            self.mmproj_gguf_path,
            str(self.threads),
            str(self.context_size),
            str(self.gpu_layers),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline().strip()
        if ready != "READY":
            self.close()
            raise RuntimeError(f"mai_ui_server failed to initialize (got {ready!r})")

    def complete(
        self,
        messages: List[Dict[str, str]],
        images_b64: List[str],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.8,
        top_k: int = 20,
    ) -> MaiUiCompletion:
        self.ensure_loaded()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        def _hex(s: str) -> str:
            return s.encode("utf-8").hex()

        parts = [
            str(int(max_tokens)),
            f"{float(temperature):.4f}",
            f"{float(top_p):.4f}",
            str(int(top_k)),
            str(len(messages)),
        ]
        for msg in messages:
            parts.append(_hex(msg["role"]))
            parts.append(_hex(msg["content"]))
        parts.append(str(len(images_b64)))
        parts.extend(images_b64)

        self._proc.stdin.write("\t".join(parts) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline().rstrip("\r\n")
        fields = line.split("\t")
        if not fields or fields[0] != "OK" or len(fields) < 7:
            raise RuntimeError(f"mai_ui_server error: {line}")
        text = bytes.fromhex(fields[6]).decode("utf-8", errors="replace")
        return MaiUiCompletion(
            text=text,
            prefill_ms=float(fields[1]),
            decode_ms=float(fields[2]),
            prompt_tokens=int(fields[3]),
            generated_tokens=int(fields[4]),
            tokens_per_sec=float(fields[5]),
        )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                pass
            self._proc = None


class MaiUiOpenAiClient:
    """Optional client for `llama-server` OpenAI-compatible multimodal endpoint."""

    def __init__(self, base_url: str, model_name: str = "MAI-UI-2B", timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_s = timeout_s

    def complete(
        self,
        messages: List[Dict[str, str]],
        images_b64: List[str],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.8,
        top_k: int = 20,
    ) -> MaiUiCompletion:
        img_idx = 0
        api_messages: List[Dict[str, Any]] = []
        for msg in messages:
            content_str = msg["content"]
            if "<__media__>" in content_str and img_idx < len(images_b64):
                parts: List[Dict[str, Any]] = []
                segments = content_str.split("<__media__>")
                for seg_idx, seg in enumerate(segments):
                    text_seg = seg.strip("\n")
                    if text_seg:
                        parts.append({"type": "text", "text": text_seg})
                    if seg_idx < len(segments) - 1 and img_idx < len(images_b64):
                        b64 = images_b64[img_idx]
                        img_idx += 1
                        mime = "image/jpeg" if b64.startswith("/9j/") else "image/png"
                        parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        })
                api_messages.append({"role": msg["role"], "content": parts})
            else:
                api_messages.append({"role": msg["role"], "content": content_str})

        payload = json.dumps({
            "model": self.model_name,
            "messages": api_messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        return MaiUiCompletion(
            text=text,
            prefill_ms=timings.get("prompt_ms"),
            decode_ms=timings.get("predicted_ms"),
            prompt_tokens=usage.get("prompt_tokens"),
            generated_tokens=usage.get("completion_tokens"),
            tokens_per_sec=timings.get("predicted_per_second"),
        )

    def close(self) -> None:
        pass
