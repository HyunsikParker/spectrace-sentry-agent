"""SpecTrace agent with baseline (unbounded retrieval + retry loop + unhandled missing spec) and optimized modes."""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

import sentry_sdk
from sentry_sdk.consts import SPANDATA

from .llm import LocalLLMClient, OfflineDeterministicLLM
from .tools import extract_clause, load_corpus, search_specs, verify_citation
from .tracing import (
    init_sentry,
    load_dotenv_if_present,
    record_token_usage,
    trace_agent_invocation,
    trace_llm_call,
    trace_tool_call,
)

SPEC_ID_RE = re.compile(r"\b(SPEC-\d+)\b", re.I)


@dataclass
class AgentResult:
    mode: str
    question: str
    answer: str
    grounded: bool
    error_captured: bool
    tool_calls: int
    llm_calls: int
    input_tokens: int
    output_tokens: int
    elapsed_ms: float
    cited_specs: list[str]


def _format_evidence(chunks: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"[{c['spec_id']} Clause {c['clause']}] {c['title']}: {c['body']}"
        for c in chunks
    )


def run_agent(
    question: str,
    *,
    mode: str = "optimized",
    llm: Any | None = None,
    corpus: list[dict[str, str]] | None = None,
) -> AgentResult:
    """Execute SpecTrace in either `baseline` (buggy) or `optimized` (fixed) mode."""
    if mode not in {"baseline", "optimized"}:
        raise ValueError(f"Unsupported mode: {mode}")

    docs = corpus if corpus is not None else load_corpus()
    known_specs = {d["spec_id"].upper() for d in docs}
    client = llm if llm is not None else OfflineDeterministicLLM()
    started = time.perf_counter()

    tool_calls = 0
    llm_calls = 0
    total_in = 0
    total_out = 0
    error_captured = False
    evidence: list[dict[str, Any]] = []
    tool_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}

    sentry_sdk.set_tag("spectrace.mode", mode)
    with trace_agent_invocation("SpecTrace", mode, question) as tx:
        spec_match = SPEC_ID_RE.search(question)
        spec_filter = spec_match.group(1).upper() if spec_match else None

        # Optimized mode validates cited spec_id upfront so unknown specs never waste LLM tokens.
        if mode == "optimized" and spec_filter and spec_filter not in known_specs:
            with trace_tool_call("validate_spec_id", {"spec_id": spec_filter}) as span:
                tool_calls += 1
                span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, "unknown_spec_id")
            answer = f"Specification {spec_filter} is not present in the local corpus; refusing to guess."
            tx.set_attributes(
                {
                    "spectrace.tool_calls": tool_calls,
                    "spectrace.llm_calls": 0,
                    "spectrace.total_tokens": 0,
                    "spectrace.grounded": True,
                    "spectrace.error_captured": False,
                }
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return AgentResult(
                mode=mode,
                question=question,
                answer=answer,
                grounded=True,
                error_captured=False,
                tool_calls=tool_calls,
                llm_calls=0,
                input_tokens=0,
                output_tokens=0,
                elapsed_ms=elapsed_ms,
                cited_specs=[],
            )

        if mode == "baseline":
            # Bug 1 & 2 reproduced for Sentry trace analysis:
            # - Unbounded retrieval (top_k=len(docs), ignores cited spec_filter) bloats context tokens.
            # - Unguarded retry loop re-runs identical search_specs + redundant extract_clause calls.
            for attempt in range(3):
                with trace_tool_call("search_specs", {"query": question, "top_k": len(docs), "attempt": attempt + 1}) as span:
                    evidence = search_specs(question, docs, top_k=len(docs), spec_filter=None)
                    tool_calls += 1
                    span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, f"hits={len(evidence)}")
            # Bug 3: Attempting exact lookup on an unknown spec triggers a real LookupError captured in Sentry.
            if spec_filter and spec_filter not in known_specs:
                with trace_tool_call("extract_clause", {"spec_id": spec_filter, "clause": "1.0.0"}) as span:
                    tool_calls += 1
                    try:
                        found = extract_clause(spec_filter, "1.0.0", docs)
                        if found is None:
                            raise LookupError(f"Unknown specification identifier: {spec_filter}")
                    except LookupError as exc:
                        error_captured = True
                        span.set_attribute("error", True)
                        span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, f"LookupError: {exc}")
                        sentry_sdk.capture_exception(exc)
            for item in evidence[:3]:
                with trace_tool_call("extract_clause", {"spec_id": item["spec_id"], "clause": item["clause"]}) as span:
                    _ = extract_clause(item["spec_id"], item["clause"], docs)
                    tool_calls += 1
                    span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, "ok")
        else:
            # Optimized fix guided by Sentry waterfall trace:
            # - Scope retrieval to cited spec_id and tight top_k=1.
            # - Cache tool calls by normalized key so duplicate calls never fire.
            cache_key = (question.strip().lower(), spec_filter or "")
            if cache_key not in tool_cache:
                with trace_tool_call("search_specs", {"query": question, "top_k": 1, "spec_filter": spec_filter}) as span:
                    tool_cache[cache_key] = search_specs(question, docs, top_k=1, spec_filter=spec_filter)
                    tool_calls += 1
                    span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, f"hits={len(tool_cache[cache_key])}")
            evidence = tool_cache[cache_key]

        context_block = _format_evidence(evidence)
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer concisely in 1-2 sentences using ONLY the provided specification clauses. "
                    "Cite exact spec_id and clause number. If the cited spec_id is not in Evidence, say it is not found."
                ),
            },
            {
                "role": "user",
                "content": f"Evidence:\n{context_block}\n\nQuestion: {question}",
            },
        ]

        prompt_chars = sum(len(m["content"]) for m in messages)
        with trace_llm_call(getattr(client, "model", "unknown"), getattr(client, "provider", "local"), prompt_chars) as span:
            span.set_attribute(SPANDATA.GEN_AI_INPUT_MESSAGES, json.dumps([{"role": "user", "content": question[:200]}]))
            resp = client.chat(messages)
            llm_calls += 1
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            span.set_attribute(SPANDATA.GEN_AI_OUTPUT_MESSAGES, json.dumps([{"role": "assistant", "content": resp.content[:240]}]))
            record_token_usage(span, resp.input_tokens, resp.output_tokens, resp.model)

        # In baseline mode, a redundant second LLM self-check pass doubles model calls.
        answer = resp.content
        if mode == "baseline":
            verify_msgs = [
                {"role": "system", "content": "Double-check the draft against all evidence in 1-2 sentences."},
                {"role": "user", "content": f"Evidence:\n{context_block}\n\nDraft:\n{answer}"},
            ]
            with trace_llm_call(getattr(client, "model", "unknown"), getattr(client, "provider", "local"), sum(len(m["content"]) for m in verify_msgs)) as span:
                resp2 = client.chat(verify_msgs)
                llm_calls += 1
                total_in += resp2.input_tokens
                total_out += resp2.output_tokens
                span.set_attribute(SPANDATA.GEN_AI_OUTPUT_MESSAGES, json.dumps([{"role": "assistant", "content": resp2.content[:240]}]))
                record_token_usage(span, resp2.input_tokens, resp2.output_tokens, resp2.model)
                answer = resp2.content

        with trace_tool_call("verify_citation", {"evidence_count": len(evidence)}) as span:
            check = verify_citation(answer, evidence)
            tool_calls += 1
            span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, json.dumps(check))

        tx.set_attributes(
            {
                "spectrace.tool_calls": tool_calls,
                "spectrace.llm_calls": llm_calls,
                "spectrace.total_tokens": total_in + total_out,
                "spectrace.grounded": bool(check["grounded"]),
                "spectrace.error_captured": error_captured,
            }
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return AgentResult(
        mode=mode,
        question=question,
        answer=answer,
        grounded=bool(check["grounded"]),
        error_captured=error_captured,
        tool_calls=tool_calls,
        llm_calls=llm_calls,
        input_tokens=total_in,
        output_tokens=total_out,
        elapsed_ms=elapsed_ms,
        cited_specs=check["cited_specs"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpecTrace agent with Sentry Agent Tracing.")
    parser.add_argument("--mode", choices=("baseline", "optimized"), default="optimized")
    parser.add_argument(
        "--question",
        default="Under SPEC-101, after how many seconds does a session expire and what status code is emitted?",
    )
    parser.add_argument("--backend", choices=("offline", "local"), default="offline")
    args = parser.parse_args()

    load_dotenv_if_present()
    sentry_active = init_sentry()
    llm = LocalLLMClient() if args.backend == "local" else OfflineDeterministicLLM()
    result = run_agent(args.question, mode=args.mode, llm=llm)
    if sentry_active:
        sentry_sdk.flush(timeout=5.0)
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
