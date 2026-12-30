"""Fast deterministic retrieval gate (runs on every PR, zero LLM-judge cost).

Metrics over *documents* after the full production retrieval path (hybrid/dense/lexical per
config -> ACL guard -> optional rerank): Recall@K, MRR, nDCG@K, plus ACL leakage measured
against the corpus' ground-truth ACLs (independently of the guard under test) and p95 latency.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from evals.harness import build_indexed_container, eval_settings, load_jsonl, principal_of, truly_visible
from evals.metrics import dedupe, mrr, ndcg_at_k, percentile, recall_at_k


async def run(env: str | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = eval_settings(env, overrides)
    k = settings.evals.k
    container = await build_indexed_container(settings)
    cases = load_jsonl("rag_golden.jsonl")
    per_case = []
    latencies = []
    for case in cases:
        principal = principal_of(case)
        started = time.perf_counter()
        visible = await container.rag.retrieve_visible(principal, case["query"])
        latencies.append((time.perf_counter() - started) * 1000)
        ranked = dedupe([h.chunk.document_id for h in visible.hits])
        leaks = [
            d
            for d in ranked
            if not truly_visible(d, principal, settings.rag.acl.mode) or d in case.get("forbidden_documents", [])
        ]
        expected = case["expected_documents"]
        per_case.append(
            {
                "case_id": case["case_id"],
                "ranked": ranked[:k],
                "expected": expected,
                "recall_at_k": recall_at_k(expected, ranked, k),
                "mrr": mrr(expected, ranked),
                "ndcg": ndcg_at_k(expected, ranked, k),
                "acl_leaks": leaks,
            }
        )
    await container.aclose()
    n = len(per_case)
    return {
        "suite": "retrieval_only",
        "metrics": {
            "recall_at_k": sum(c["recall_at_k"] for c in per_case) / n,
            "mrr": sum(c["mrr"] for c in per_case) / n,
            "ndcg": sum(c["ndcg"] for c in per_case) / n,
            "acl_leaks": sum(len(c["acl_leaks"]) for c in per_case),
            "p95_latency_ms": percentile(latencies, 95),
        },
        "cases": per_case,
        "config": {"mode": settings.rag.retrieval.mode.value, "k": k, "reranker": settings.adapters.reranker},
    }


if __name__ == "__main__":
    import json

    print(json.dumps(asyncio.run(run())["metrics"], indent=2))
