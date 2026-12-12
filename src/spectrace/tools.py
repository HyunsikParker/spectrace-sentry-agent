"""Deterministic local specification search, clause extraction, and citation verification tools."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "corpus" / "specs.json"
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", re.I)


def load_corpus(path: Path = DEFAULT_CORPUS) -> list[dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in TOKEN_RE.findall(text) if len(t) >= 2}


def search_specs(
    query: str,
    corpus: list[dict[str, str]],
    *,
    top_k: int = 2,
    spec_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Rank clauses by lexical overlap; optionally scope to a cited spec_id."""
    q_toks = _tokens(query)
    scored: list[tuple[int, dict[str, str]]] = []
    for item in corpus:
        if spec_filter and item["spec_id"].upper() != spec_filter.upper():
            continue
        text = f"{item['spec_id']} {item['clause']} {item['title']} {item['body']}"
        overlap = len(q_toks & _tokens(text))
        scored.append((overlap, item))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["spec_id"], pair[1]["clause"]))
    return [
        {**item, "score": score}
        for score, item in scored[: max(1, top_k)]
    ]


def extract_clause(spec_id: str, clause: str, corpus: list[dict[str, str]]) -> dict[str, str] | None:
    """Exact lookup of a specification clause by spec_id and clause number."""
    for item in corpus:
        if item["spec_id"].upper() == spec_id.upper() and item["clause"] == clause:
            return item
    return None


def verify_citation(answer: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every numeric value and clause ID mentioned in the answer appears in retrieved evidence."""
    evidence_text = " ".join(
        f"{e.get('spec_id', '')} {e.get('clause', '')} {e.get('body', '')}" for e in evidence
    )
    answer_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer))
    evidence_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", evidence_text))
    unsupported = sorted(answer_nums - evidence_nums)
    cited_specs = sorted({e["spec_id"] for e in evidence if e.get("spec_id") in answer})
    return {
        "grounded": len(unsupported) == 0 and len(evidence) > 0,
        "unsupported_numbers": unsupported,
        "cited_specs": cited_specs,
    }
