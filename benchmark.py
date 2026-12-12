"""Run a 6-question SpecTrace benchmark comparing baseline vs optimized modes with Sentry Agent Tracing."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import sentry_sdk

from spectrace.agent import run_agent
from spectrace.llm import LocalLLMClient, OfflineDeterministicLLM
from spectrace.tracing import init_sentry, load_dotenv_if_present

BENCHMARK_QUESTIONS = [
    "Under SPEC-101, after how many seconds does a session expire and what status code is emitted?",
    "Under SPEC-101, what is the maximum uncompressed control frame payload size and error code?",
    "Under SPEC-204, what are the token bucket burst capacity and steady refill rate per tenant?",
    "Under SPEC-204, how long must Idempotency-Key responses be cached and what error code fires on conflict?",
    "Under SPEC-309, how many times are failed webhooks retried and what is the maximum signature replay window?",
    "Under SPEC-999, what is the maximum TLS certificate rotation window?",
]


def run_benchmark(backend: str = "offline") -> dict:
    llm = LocalLLMClient() if backend == "local" else OfflineDeterministicLLM()
    summary = {}
    for mode in ("baseline", "optimized"):
        runs = [asdict(run_agent(q, mode=mode, llm=llm)) for q in BENCHMARK_QUESTIONS]
        summary[mode] = {
            "questions": len(runs),
            "grounded_count": sum(1 for r in runs if r["grounded"]),
            "errors_captured": sum(1 for r in runs if r["error_captured"]),
            "total_tool_calls": sum(r["tool_calls"] for r in runs),
            "total_llm_calls": sum(r["llm_calls"] for r in runs),
            "total_input_tokens": sum(r["input_tokens"] for r in runs),
            "total_output_tokens": sum(r["output_tokens"] for r in runs),
            "total_elapsed_ms": round(sum(r["elapsed_ms"] for r in runs), 2),
        }
    base = summary["baseline"]
    opt = summary["optimized"]
    summary["reduction_pct"] = {
        "tool_calls": round(100.0 * (1 - opt["total_tool_calls"] / max(1, base["total_tool_calls"])), 1),
        "llm_calls": round(100.0 * (1 - opt["total_llm_calls"] / max(1, base["total_llm_calls"])), 1),
        "input_tokens": round(100.0 * (1 - opt["total_input_tokens"] / max(1, base["total_input_tokens"])), 1),
        "output_tokens": round(100.0 * (1 - opt["total_output_tokens"] / max(1, base["total_output_tokens"])), 1),
        "elapsed_ms": round(100.0 * (1 - opt["total_elapsed_ms"] / max(0.01, base["total_elapsed_ms"])), 1),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("offline", "local"), default="offline")
    parser.add_argument("--out", type=Path, help="Optional path to write JSON benchmark report")
    args = parser.parse_args()
    load_dotenv_if_present()
    sentry_active = init_sentry()
    report = {"backend": args.backend, "sentry_active": sentry_active, **run_benchmark(backend=args.backend)}
    if sentry_active:
        sentry_sdk.flush(timeout=5.0)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
