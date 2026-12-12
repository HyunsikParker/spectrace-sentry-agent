"""Unit tests verifying SpecTrace modes, grounding, Sentry AI spans, and zero secret leakage."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import sentry_sdk

from spectrace.agent import run_agent
from spectrace.tracing import init_sentry


def _capture_envelopes() -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []

    class MemoryTransport(sentry_sdk.transport.Transport):
        def capture_envelope(self, envelope: Any) -> None:
            for item in envelope.items:
                captured.append(item.get_bytes())

    init_sentry(dsn="https://public@example.invalid/1", transport=MemoryTransport())
    return captured


def test_optimized_reduces_tokens_and_tool_calls_with_grounding() -> None:
    question = "Under SPEC-101, after how many seconds does a session expire and what status code is emitted?"
    base = run_agent(question, mode="baseline")
    opt = run_agent(question, mode="optimized")

    assert base.grounded is True
    assert opt.grounded is True
    assert "SPEC-101" in opt.cited_specs
    assert opt.tool_calls < base.tool_calls
    assert opt.llm_calls < base.llm_calls
    assert opt.input_tokens * 3 < base.input_tokens


def test_sentry_emits_gen_ai_agent_chat_and_tool_spans() -> None:
    captured = _capture_envelopes()
    question = "Under SPEC-309, what is the maximum replay window for webhook timestamps?"
    res = run_agent(question, mode="optimized")
    sentry_sdk.flush(timeout=2.0)

    assert res.grounded is True
    assert len(captured) >= 1
    payload_text = b"".join(captured).decode("utf-8", errors="ignore")
    assert "gen_ai.invoke_agent" in payload_text
    assert "gen_ai.chat" in payload_text
    assert "gen_ai.execute_tool" in payload_text
    assert "gen_ai.usage.input_tokens" in payload_text
    assert "gen_ai.usage.output_tokens" in payload_text
    assert "gen_ai.tool.name" in payload_text


def test_unknown_spec_triggers_error_in_baseline_and_clean_refusal_in_optimized() -> None:
    captured = _capture_envelopes()
    q = "Under SPEC-999, what is the maximum TLS certificate rotation window?"
    base = run_agent(q, mode="baseline")
    opt = run_agent(q, mode="optimized")
    sentry_sdk.flush(timeout=2.0)

    assert base.error_captured is True
    assert opt.error_captured is False
    assert opt.llm_calls == 0
    assert opt.input_tokens == 0
    assert opt.grounded is True
    payload_text = b"".join(captured).decode("utf-8", errors="ignore")
    assert "LookupError" in payload_text


def test_no_hardcoded_dsn_or_secrets_in_source() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    for py_file in src_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "@o" not in text or "ingest.sentry.io" not in text
        assert "sk-" not in text
