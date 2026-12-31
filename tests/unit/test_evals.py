"""Eval metric math, gate evaluation, and a guarantee that the retrieval gate can actually fail."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from evals.metrics import dedupe, mrr, ndcg_at_k, percentile, recall_at_k
from evals.runners.ci_gate import evaluate_gates
from evals.suites import agent_guards, retrieval_only


def test_recall_mrr_ndcg() -> None:
    ranked = ["x", "a", "y", "b"]
    assert recall_at_k(["a", "b"], ranked, 2) == 0.5
    assert recall_at_k(["a", "b"], ranked, 4) == 1.0
    assert mrr(["a", "b"], ranked) == 0.5
    assert mrr(["z"], ranked) == 0.0
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b"], ranked, 4) == pytest.approx(expected)
    assert ndcg_at_k(["x"], ranked, 4) == 1.0


def test_empty_relevant_set_is_perfect_and_dedupe_keeps_order() -> None:
    assert recall_at_k([], ["a"], 5) == mrr([], ["a"]) == ndcg_at_k([], ["a"], 5) == 1.0
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    assert percentile([5, 1, 3, 2, 4], 95) == 5
    assert percentile([], 95) == 0.0


def test_gate_evaluation_directions_and_skips() -> None:
    thresholds = SimpleNamespace(
        recall_at_k=0.8,
        mrr=0.7,
        ndcg=0.7,
        acl_leaks=0,
        max_p95_latency_ms=100,
        agent_guard_pass_rate=1.0,
        max_cost_usd=1.0,
        faithfulness=0.8,
        contextual_precision=0.7,
        contextual_recall=0.7,
        answer_relevancy=0.7,
    )
    results = {
        "retrieval_only": {
            "metrics": {"recall_at_k": 0.9, "mrr": 0.6, "ndcg": 0.8, "acl_leaks": 1, "p95_latency_ms": 10}
        },
        "deepeval_rag": {"skipped": "no key", "metrics": {}},
    }
    checks = {c["metric"]: c["passed"] for c in evaluate_gates(results, thresholds)}
    assert checks == {"recall_at_k": True, "mrr": False, "ndcg": True, "acl_leaks": False, "p95_latency_ms": True}


async def test_retrieval_gate_passes_on_shipped_config() -> None:
    report = await retrieval_only.run()
    assert report["metrics"]["acl_leaks"] == 0
    assert report["metrics"]["recall_at_k"] >= 0.8


async def test_retrieval_gate_detects_acl_leaks_when_mode_is_loosened() -> None:
    # "tenant" mode lets untagged docs through; the leak oracle reads corpus ACLs + forbidden lists
    # independently of the guard, so a misconfigured guard must surface as leaks.
    report = await retrieval_only.run(overrides={"rag": {"acl": {"mode": "tenant"}}})
    assert report["metrics"]["acl_leaks"] > 0


async def test_agent_guard_suite_all_cases_pass() -> None:
    report = await agent_guards.run()
    failed = [c for c in report["cases"] if not c["passed"]]
    assert not failed, failed


async def test_regression_cannot_replace_passing_baseline(monkeypatch, tmp_path):
    from evals.runners import ci_gate

    costs = iter([0.01, 0.02, 0.02])

    async def suite(env):
        return {"metrics": {"agent_guard_pass_rate": 1.0, "eval_cost_usd": next(costs)}}

    monkeypatch.setitem(ci_gate.SUITES, "agent_guards", suite)
    for expected in (0, 1, 1):
        rc = await ci_gate.main_async(
            ["agent_guards"], "local", tmp_path, baseline=True, store_path=str(tmp_path / "eval.db")
        )
        assert rc == expected
