"""Liveness vs. readiness. ``/livez`` = process alive; ``/readyz`` = should receive traffic."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, DrainDep

router = APIRouter(tags=["health"])


@router.get("/livez")
async def livez() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/readyz")
async def readyz(container: ContainerDep, drain: DrainDep) -> JSONResponse:
    if drain.draining:
        return JSONResponse(status_code=503, content={"status": "draining", "inflight": drain.inflight})
    checks = await container.readiness()
    ok = all(checks.values())
    return JSONResponse(
        status_code=200 if ok else 503, content={"status": "ready" if ok else "degraded", "checks": checks}
    )
