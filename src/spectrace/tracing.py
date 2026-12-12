"""Sentry AI Agent Monitoring helpers (sentry-sdk 3.x unified span API)."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import sentry_sdk
from sentry_sdk.consts import OP, SPANDATA


def load_dotenv_if_present(env_path: Path | None = None) -> bool:
    """Load KEY=VALUE pairs from local .env without printing or overriding existing env vars."""
    path = env_path or (Path(__file__).resolve().parents[2] / ".env")
    if not path.is_file():
        return False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    return True


def init_sentry(
    *,
    dsn: str | None = None,
    transport: Callable[[dict[str, Any]], None] | None = None,
    environment: str | None = None,
    traces_sample_rate: float = 1.0,
) -> bool:
    """Initialize Sentry from SENTRY_DSN env var (or explicit test transport).

    Returns True when Sentry tracing is active, False when running unconfigured.
    """
    resolved_dsn = dsn if dsn is not None else os.environ.get("SENTRY_DSN", "").strip()
    if not resolved_dsn and transport is None:
        return False
    kwargs: dict[str, Any] = {
        "dsn": resolved_dsn or None,
        "environment": environment or os.environ.get("SENTRY_ENVIRONMENT", "development"),
        "traces_sample_rate": traces_sample_rate,
    }
    if transport is not None:
        kwargs["transport"] = transport
    sentry_sdk.init(**kwargs)
    return True


@contextmanager
def trace_agent_invocation(agent_name: str, mode: str, question: str) -> Iterator[Any]:
    """Top-level gen_ai.invoke_agent span for an agent run (Sentry SDK 3.x)."""
    with sentry_sdk.start_span(
        name=f"invoke_agent {agent_name} [{mode}]",
        attributes={
            "sentry.op": OP.GEN_AI_INVOKE_AGENT,
            SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
            SPANDATA.GEN_AI_AGENT_NAME: agent_name,
            "spectrace.mode": mode,
            "spectrace.question_length": len(question),
        },
    ) as span:
        yield span


@contextmanager
def trace_llm_call(model: str, provider: str, prompt_chars: int) -> Iterator[Any]:
    """Emit a gen_ai.chat span and allow caller to attach real token usage."""
    with sentry_sdk.start_span(
        name=f"chat {model}",
        attributes={
            "sentry.op": OP.GEN_AI_CHAT,
            SPANDATA.GEN_AI_OPERATION_NAME: "chat",
            SPANDATA.GEN_AI_PROVIDER_NAME: provider,
            SPANDATA.GEN_AI_REQUEST_MODEL: model,
            "spectrace.prompt_chars": prompt_chars,
        },
    ) as span:
        yield span


def record_token_usage(span: Any, input_tokens: int, output_tokens: int, response_model: str) -> None:
    span.set_attributes(
        {
            SPANDATA.GEN_AI_RESPONSE_MODEL: response_model,
            SPANDATA.GEN_AI_USAGE_INPUT_TOKENS: int(input_tokens),
            SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS: int(output_tokens),
            SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS: int(input_tokens + output_tokens),
        }
    )


@contextmanager
def trace_tool_call(tool_name: str, arguments: dict[str, Any]) -> Iterator[Any]:
    """Emit a gen_ai.execute_tool span with sanitized tool arguments."""
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": OP.GEN_AI_EXECUTE_TOOL,
            SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
            SPANDATA.GEN_AI_TOOL_NAME: tool_name,
            SPANDATA.GEN_AI_TOOL_INPUT: json.dumps(arguments, sort_keys=True),
        },
    ) as span:
        yield span
