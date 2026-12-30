"""Config / model A/B comparison on recorded traces (shadow traffic replay).

Replays the same queries through two configurations (e.g. ``hybrid`` vs ``dense`` retrieval,
reranker on/off, or a candidate model tier) and reports answer changes, citation overlap,
groundedness flips, and cost/latency deltas. Defaults to ``rag_golden.jsonl`` queries; point
``--traces`` at sampled production traces (same JSONL shape) for real shadow diffs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

from evals.harness import build_indexed_container, eval_settings, load_jsonl, principal_of
from evals.metrics import percentile


async def _replay(overrides: dict[str, Any], traces: list[dict[str, Any]], env: str | None) -> list[dict[str, Any]]:
    container = await build_indexed_container(eval_settings(env, overrides))
    out = []
    for t in traces:
        started = time.perf_counter()
        ans = await container.rag.answer(principal_of(t), t["query"])
        out.append(
            {
                "answer": ans.answer,
                "docs": sorted({c.document_id for c in ans.citations}),
                "grounded": ans.grounded,
                "latency_ms": (time.perf_counter() - started) * 1000,
                "tokens": ans.usage.total_tokens,
            }
        )
    cost = 0.0
    for tenant in ("default", "acme"):
        cost += sum(e.cost_usd for e in await container.ports.ledger.entries(tenant))
    await container.aclose()
    for row in out:
        row["cost_usd"] = cost / max(1, len(out))
    return out


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


async def run(
    baseline: dict[str, Any] | None = None,
    candidate: dict[str, Any] | None = None,
    traces_file: str = "rag_golden.jsonl",
    env: str | None = None,
) -> dict[str, Any]:
    baseline = baseline or {}
    candidate = candidate or {"rag": {"retrieval": {"mode": "dense"}}}
    traces = load_jsonl(traces_file)
    a, b = await _replay(baseline, traces, env), await _replay(candidate, traces, env)
    cases = [
        {
            "case_id": t.get("case_id", str(i)),
            "answer_changed": x["answer"] != y["answer"],
            "citation_jaccard": _jaccard(x["docs"], y["docs"]),
            "grounded_flip": x["grounded"] != y["grounded"],
        }
        for i, (t, x, y) in enumerate(zip(traces, a, b, strict=True))
    ]
    n = len(cases)
    return {
        "suite": "shadow_diff",
        "baseline": baseline,
        "candidate": candidate,
        "metrics": {
            "answer_change_rate": sum(c["answer_changed"] for c in cases) / n,
            "mean_citation_jaccard": sum(c["citation_jaccard"] for c in cases) / n,
            "grounded_regressions": sum(1 for x, y in zip(a, b, strict=True) if x["grounded"] and not y["grounded"]),
            "cost_delta_usd": sum(r["cost_usd"] for r in b) - sum(r["cost_usd"] for r in a),
            "p95_latency_delta_ms": percentile([r["latency_ms"] for r in b], 95)
            - percentile([r["latency_ms"] for r in a], 95),
        },
        "cases": cases,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", default='{"rag": {"retrieval": {"mode": "dense"}}}', help="JSON settings overrides")
    p.add_argument("--traces", default="rag_golden.jsonl")
    args = p.parse_args()
    print(
        json.dumps(asyncio.run(run(candidate=json.loads(args.candidate), traces_file=args.traces))["metrics"], indent=2)
    )
