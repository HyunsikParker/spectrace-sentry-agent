"""OpenAI-compatible local open-weight LLM client plus deterministic offline backend for CI tests."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResponse:
    content: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str


def approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


class LocalLLMClient:
    """Calls a local OpenAI-compatible open-weight server (llama-server / Ollama)."""

    def __init__(
        self,
        api_url: str | None = None,
        model: str | None = None,
        timeout: int = 60,
    ) -> None:
        self.api_url = api_url or os.environ.get(
            "SPECTRACE_API_URL", "http://127.0.0.1:8090/v1/chat/completions"
        )
        self.model = model or os.environ.get("SPECTRACE_MODEL", "local-open-weight")
        self.timeout = timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 256) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout) as resp:
            body: dict[str, Any] = json.load(resp)
        content = (body["choices"][0]["message"]["content"] or "").strip()
        usage = body.get("usage") or {}
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        in_tok = int(usage.get("prompt_tokens") or approx_tokens(prompt_text))
        out_tok = int(usage.get("completion_tokens") or approx_tokens(content))
        return LLMResponse(
            content=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            model=str(body.get("model") or self.model),
            provider="local-openai-compat",
        )


class OfflineDeterministicLLM:
    """Deterministic zero-cost replay backend for unit tests and reproducible trace demos."""

    def __init__(self, model: str = "qwen3-local-replay") -> None:
        self.model = model

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 256) -> LLMResponse:
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        # Extract the first cited spec clause from context so answers remain grounded.
        m = re.search(r"\[(SPEC-\d+)\s+Clause\s+([\d.]+)\]\s*([^\n]+)", prompt_text)
        if m:
            spec_id, clause, body = m.group(1), m.group(2), m.group(3).strip()
            answer = f"Per {spec_id} Clause {clause}: {body}"
        else:
            answer = "Insufficient specification evidence found."
        return LLMResponse(
            content=answer[: max_tokens * 4],
            input_tokens=approx_tokens(prompt_text),
            output_tokens=approx_tokens(answer),
            model=self.model,
            provider="offline-replay",
        )
