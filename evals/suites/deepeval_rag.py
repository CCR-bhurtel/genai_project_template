"""LLM-judged RAG quality (nightly / pre-release): DeepEval Faithfulness, Contextual Precision,
Contextual Recall and Answer Relevancy over ``rag_golden.jsonl``.

Requires ``pip install -e '.[evals]'``, a judge key (``OPENAI_API_KEY`` for the default judge
model) and, for meaningful scores, a live generation tier (e.g. ``GENAI_ENV=staging`` with a
real provider in ``configs/models.yaml``). Without them the suite reports ``skipped`` instead of
failing, so PR CI stays hermetic.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from evals.harness import build_indexed_container, eval_settings, load_jsonl, principal_of


def _skip(reason: str) -> dict[str, Any]:
    return {"suite": "deepeval_rag", "skipped": reason, "metrics": {}}


async def run(env: str | None = None) -> dict[str, Any]:
    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )
        from deepeval.test_case import LLMTestCase
    except ImportError:
        return _skip("deepeval not installed (pip install -e '.[evals]')")
    if not os.environ.get("OPENAI_API_KEY"):
        return _skip("OPENAI_API_KEY not set for the judge model")

    settings = eval_settings(env)
    t = settings.evals.thresholds
    judge = settings.evals.judge_model
    container = await build_indexed_container(settings)
    scores: dict[str, list[float]] = {
        "faithfulness": [],
        "contextual_precision": [],
        "contextual_recall": [],
        "answer_relevancy": [],
    }
    cases_out = []
    for case in load_jsonl("rag_golden.jsonl"):
        if not case["expected_documents"]:
            continue  # ACL-denied cases are covered by the retrieval gate
        answer = await container.rag.answer(principal_of(case), case["query"])
        tc = LLMTestCase(
            input=case["query"],
            actual_output=answer.answer,
            expected_output=case["ground_truth"],
            retrieval_context=[h.chunk.text for h in answer.hits],
        )
        metrics = {
            "faithfulness": FaithfulnessMetric(threshold=t.faithfulness, model=judge),
            "contextual_precision": ContextualPrecisionMetric(threshold=t.contextual_precision, model=judge),
            "contextual_recall": ContextualRecallMetric(threshold=t.contextual_recall, model=judge),
            "answer_relevancy": AnswerRelevancyMetric(threshold=t.answer_relevancy, model=judge),
        }
        row: dict[str, Any] = {"case_id": case["case_id"], "grounded": answer.grounded}
        for name, metric in metrics.items():
            await metric.a_measure(tc)  # TODO(live-adapter): judge LLM call (requires API key)
            scores[name].append(float(metric.score or 0.0))
            row[name] = metric.score
            row[f"{name}_reason"] = metric.reason
        cases_out.append(row)
    await container.aclose()
    return {
        "suite": "deepeval_rag",
        "metrics": {k: (sum(v) / len(v) if v else 0.0) for k, v in scores.items()},
        "cases": cases_out,
        "judge_model": judge,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(asyncio.run(run()), indent=2, default=str))
