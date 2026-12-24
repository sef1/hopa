"""OpenAI-compatible HTTP client for the Holo3.1-4B VLM served by llama-server.

Holo3.1-4B (H Company, Apache 2.0, Qwen3.5-4B base, 262k ctx) is deployed as a
Q4_K_M quant via `llama-server`'s OpenAI-compatible `/v1/chat/completions`
endpoint. This client mirrors `MaiUiOpenAiClient` (same urllib request style,
error handling, timeout, and timing/token extraction) and additionally surfaces
the model's `reasoning` and `tool_calls` fields for tool-calling calls.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class HoloConfig:
    """Environment-driven configuration for the Holo3.1-4B fallback backend."""

    openai_base_url: str = "http://127.0.0.1:8080/v1"
    model_name: str = "Holo3.1-4B"
    temperature: float = 0.8
    max_tokens: int = 1024
    context_size: int = 8192
    timeout_s: float = 600.0
    quantization: str = "Q4_K_M"

    @classmethod
    def from_env(cls) -> "HoloConfig":
        env = os.environ
        return cls(
            openai_base_url=env.get("HOPA_HOLO_OPENAI_URL", "http://127.0.0.1:8080/v1"),
            model_name=env.get("HOPA_HOLO_MODEL_NAME", "Holo3.1-4B"),
            temperature=float(env.get("HOPA_HOLO_TEMPERATURE", "0.8")),
            max_tokens=int(env.get("HOPA_HOLO_MAX_TOKENS", "1024")),
            context_size=int(env.get("HOPA_HOLO_CTX", "8192")),
            timeout_s=float(env.get("HOPA_HOLO_TIMEOUT_S", "600")),
            quantization="Q4_K_M",
        )


def apply_holo_settings(mai_config, holo_config) -> None:
    """Copy the 5 Holo runtime fields onto a MAI-UI-style config object.

    ``mai_config`` is duck-typed: it only needs the five attributes below, so
    this helper is shared by the agent and offline tests without importing the
    MAI-UI config class. Every other config field (top_p, top_k, pixel limits,
    history images, thresholds, ...) is left untouched.
    """
    mai_config.model_name = holo_config.model_name
    mai_config.quantization = holo_config.quantization
    mai_config.temperature = holo_config.temperature
    mai_config.max_tokens = holo_config.max_tokens
    mai_config.context_size = holo_config.context_size


@dataclass
class HoloCompletion:
    """Timing/token parity with `MaiUiCompletion`, plus reasoning + tool calls."""

    text: str
    reasoning: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    generated_tokens: Optional[int] = None
    tokens_per_sec: Optional[float] = None


class HoloOpenAiClient:
    """Client for the `llama-server` OpenAI-compatible Holo3.1-4B endpoint."""

    def __init__(self, base_url: str, model_name: str = "Holo3.1-4B", timeout_s: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_s = timeout_s

    def _expand_media_messages(
        self, messages: List[Dict[str, Any]], images_b64: List[str]
    ) -> List[Dict[str, Any]]:
        """Expand each `<__media__>` placeholder into an OpenAI image content part.

        Mirrors `MaiUiOpenAiClient.complete` exactly: text segments are stripped
        of surrounding newlines, and images are consumed from `images_b64` in
        order as `image_url` parts (JPEG detected by its `/9j/` base64 prefix,
        otherwise PNG). Replayed assistant history turns already carry a
        ``tool_calls`` key and are forwarded verbatim (their empty text content is
        not a media slot).
        """
        img_idx = 0
        api_messages: List[Dict[str, Any]] = []
        for msg in messages:
            # Replayed assistant tool-call turns and tool-result turns must pass
            # through untouched; rebuilding them as {role, content} would drop
            # their tool_calls / tool_call_id.
            if "tool_calls" in msg or msg.get("role") == "tool":
                api_messages.append(msg)
                continue
            content_str = msg.get("content") or ""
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
        return api_messages

    def _post_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read()
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                try:
                    return json.loads(text)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"HoloOpenAiClient invalid JSON response: {text.strip()[:500]}"
                    ) from exc
        except urllib.error.HTTPError as exc:
            snippet = ""
            try:
                raw = exc.read()
                snippet = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            except Exception:
                snippet = ""
            snippet = snippet.strip()[:500]
            raise RuntimeError(f"HoloOpenAiClient HTTP {exc.code}: {snippet}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"HoloOpenAiClient connection error: {exc}") from exc
        except OSError as exc:
            raise RuntimeError(f"HoloOpenAiClient read error: {exc}") from exc

    @staticmethod
    def _extract_tool_calls(message: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Map OpenAI `message.tool_calls` entries to `{name, arguments}` pairs.

        `arguments` may already be a JSON string (the common llama-server form);
        it is kept as a string. A dict value is serialized back to a JSON string.
        """
        tool_calls: List[Dict[str, Any]] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            fn = fn if isinstance(fn, dict) else {}
            name = fn.get("name") or tc.get("name") or ""
            arguments = fn.get("arguments")
            if arguments is None:
                arguments = tc.get("arguments")
            if arguments is None:
                arguments = ""
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False)
            tool_calls.append({"name": name, "arguments": arguments})
        return tool_calls

    def _to_completion(self, data: Dict[str, Any], parse_tools: bool) -> HoloCompletion:
        message = (data.get("choices") or [{}])[0].get("message") or {}
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        return HoloCompletion(
            text=(message.get("content") or "").strip(),
            reasoning=message.get("reasoning") if parse_tools else None,
            tool_calls=self._extract_tool_calls(message) if parse_tools else [],
            prefill_ms=timings.get("prompt_ms"),
            decode_ms=timings.get("predicted_ms"),
            prompt_tokens=usage.get("prompt_tokens"),
            generated_tokens=usage.get("completion_tokens"),
            tokens_per_sec=timings.get("predicted_per_second"),
        )

    def complete(
        self,
        messages: List[Dict[str, str]],
        images_b64: List[str],
        max_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.8,
        top_k: int = 20,
    ) -> HoloCompletion:
        api_messages = self._expand_media_messages(messages, images_b64)
        data = self._post_json({
            "model": self.model_name,
            "messages": api_messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            # Plain-text callers (ParamExtractor, QA) use small token budgets
            # and expect direct answers, not reasoning traces that exhaust max_tokens.
            "chat_template_kwargs": {"enable_thinking": False},
        })
        return self._to_completion(data, parse_tools=False)

    def complete_tools(
        self,
        messages: List[Dict[str, str]],
        images_b64: List[str],
        tools: List[Dict[str, Any]],
        tool_choice: str = "required",
        max_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: Optional[float] = 0.8,
        top_k: Optional[int] = 20,
    ) -> HoloCompletion:
        api_messages = self._expand_media_messages(messages, images_b64)
        body = {
            "model": self.model_name,
            "messages": api_messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "tools": tools,
            "tool_choice": tool_choice,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        if top_p is not None:
            body["top_p"] = float(top_p)
        if top_k is not None:
            body["top_k"] = int(top_k)
        data = self._post_json(body)
        return self._to_completion(data, parse_tools=True)

    def close(self) -> None:
        pass
