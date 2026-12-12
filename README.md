# SpecTrace

SpecTrace is a local technical-spec verification agent built to run against open-weight models (via `llama-server` or Ollama) and instrumented with Sentry SDK 3.x AI Agent Tracing (`gen_ai.invoke_agent`, `gen_ai.chat`, `gen_ai.execute_tool`).

## What the Sentry traces caught

Running the 6-question specification benchmark against a local `google/gemma-4-12b-it` (`llama-server`) instance surfaced three concrete failures in the Sentry AI Agents dashboard and trace waterfall:

1. **Context bloat**: `baseline` retrieved every clause in the corpus (`top_k=len(docs)`) without filtering by the cited `SPEC-*` identifier, inflating input tokens by 8.5x (`6,875` vs `805`).
2. **Redundant tool staircase**: an unguarded retrieval loop fired `search_specs` three times per question plus three extra `extract_clause` lookups, visible as 6 sequential `gen_ai.execute_tool` spans before the model ever ran.
3. **Double LLM pass + unhandled unknown-spec lookup**: `baseline` ran a second `gen_ai.chat` self-check pass (~20s extra per question) and raised an unhandled `LookupError: Unknown specification identifier: SPEC-999` (captured in Sentry Issues as `SPECTRACE-1`) before still spending two model calls on an unanswerable query.

Switching to `optimized` mode validates the cited spec ID upfront, scopes retrieval to `top_k=1`, caches normalized tool calls, and replaces the second LLM pass with deterministic numeric citation verification (`verify_citation`).

### Measured results (`google/gemma-4-12b-it` via local `llama-server`, 6 queries, live Sentry ingestion)

| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Total wall-clock time | 285.03 s (~47.5 s/query) | 101.05 s (~20.2 s/query, 0.08 ms guard) | **-64.5%** |
| Input tokens | 6,875 | 805 | **-88.3%** |
| Output tokens | 3,072 | 1,280 | **-58.3%** |
| Tool calls (`gen_ai.execute_tool`) | 43 | 11 | **-74.4%** |
| Model calls (`gen_ai.chat`) | 12 | 5 | **-58.3%** |
| Captured `LookupError` issues | 1 (`SPECTRACE-1`) | 0 | **-100%** |
| Grounded citations | 6 / 6 | 6 / 6 | unchanged |

### Live Sentry screenshots

**Traces overview (`baseline` ~47s vs `optimized` ~20s / 0.08ms)**

![Sentry traces overview](assets/sentry-traces-overview.png)

**Baseline waterfall (redundant tool calls + double `gen_ai.chat`)**

![Sentry baseline waterfall](assets/sentry-baseline-waterfall.png)

**Optimized waterfall (single scoped `search_specs` -> single `gen_ai.chat` -> `verify_citation`)**

![Sentry optimized waterfall](assets/sentry-optimized-waterfall.png)

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

To send live traces to a free Sentry Developer Tier project, copy `.env.example` to `.env`, set `SENTRY_DSN`, and run:

```bash
.venv/bin/python benchmark.py --backend offline
```

To run against a local OpenAI-compatible open-weight server (`llama-server` or Ollama), set `SPECTRACE_API_URL` and `SPECTRACE_MODEL` in `.env`, then pass `--backend local`.
