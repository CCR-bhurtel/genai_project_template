"""Eval history over HTTP (read + compare). Writing runs/datasets happens via `genai-eval` CLI/CI."""

from __future__ import annotations

import dataclasses
from typing import Any

from fastapi import APIRouter

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, EvalOperatorDep
from genai_platform.domain.errors import NotFound

router = APIRouter(prefix="/v1/evals", tags=["evals"])


@router.get("/runs")
async def runs(
    container: ContainerDep, principal: EvalOperatorDep, label: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    return [
        r.model_dump(mode="json", exclude={"report"})
        for r in await container.ports.eval_store.list_runs(label=label, limit=min(limit, 500))
    ]


@router.get("/runs/{run_id}")
async def run(run_id: str, container: ContainerDep, principal: EvalOperatorDep) -> dict[str, Any]:
    r = await container.ports.eval_store.get_run(run_id)
    if r is None:
        raise NotFound("eval run not found")
    return r.model_dump(mode="json")


@router.get("/compare")
async def compare(base: str, candidate: str, container: ContainerDep, principal: EvalOperatorDep) -> dict[str, Any]:
    e = container.settings.evals
    result = await container.evals.compare(
        base, candidate, tolerance=e.regression_tolerance, latency_factor=e.latency_regression_factor
    )
    return dataclasses.asdict(result)


@router.get("/datasets")
async def datasets(container: ContainerDep, principal: EvalOperatorDep) -> dict[str, Any]:
    store = container.ports.eval_store
    out: dict[str, Any] = {}
    for name in await store.dataset_names():
        out[name] = {
            "versions": [v.model_dump(mode="json") for v in await store.dataset_versions(name)],
            "labels": [lab.model_dump(mode="json") for lab in await store.dataset_labels(name)],
        }
    return out
