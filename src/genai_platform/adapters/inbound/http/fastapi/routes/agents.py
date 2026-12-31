"""Agent runs: synchronous (bounded by guards) or queued; pause for human approval and resume."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, PrincipalDep
from genai_platform.domain.errors import AccessDenied, NotFound
from genai_platform.domain.models.budgets import AgentRunResult, RunBudget
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.queue import Job

router = APIRouter(prefix="/v1/agents", tags=["agents"])


class AgentBody(BaseModel):
    task: str = Field(min_length=1, max_length=16_000)
    entry_agent: str = "researcher"
    max_steps: int | None = Field(default=None, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)
    async_mode: bool = False
    idempotency_key: str | None = Field(default=None, max_length=200)


def _budget(container: Any, body: AgentBody) -> RunBudget:
    base = container.agents.policy.budget
    # Callers may only tighten budgets, never loosen the platform caps.
    return RunBudget(
        max_steps=min(body.max_steps or base.max_steps, base.max_steps),
        max_tool_calls=base.max_tool_calls,
        wall_clock_deadline_ms=base.wall_clock_deadline_ms,
        max_cost_usd=min(body.max_cost_usd or base.max_cost_usd, base.max_cost_usd),
    )


async def _run_sync(
    container: Any, principal: Principal, *, run_id: str, entry_agent: str, task: str, budget: RunBudget, resume: bool
) -> AgentRunResult:
    agents, refs = await container.agent_specs(principal, run_id)
    if entry_agent not in agents:
        raise NotFound(f"unknown agent {entry_agent!r}")
    context = {"async_mode": False, "entry_agent": entry_agent, "task": task, "budget": budget.model_dump()}
    result: AgentRunResult = await container.agents.run(
        principal,
        agents=agents,
        entry_agent=entry_agent,
        task=task,
        run_id=run_id,
        budget=budget,
        resume=resume,
        approval_context=context,
        prompt_refs=refs,
    )
    return result


@router.post("/run", response_model=None)
async def run(body: AgentBody, container: ContainerDep, principal: PrincipalDep) -> AgentRunResult | JSONResponse:
    budget = _budget(container, body)
    run_id = uuid.uuid4().hex
    if body.async_mode:
        if container.catalog.definitions and body.entry_agent not in container.catalog.definitions:
            raise NotFound("unknown agent")
        key = None
        if body.idempotency_key:
            scope = [principal.tenant_id, principal.user_id, body.idempotency_key]
            key = "agent:" + hashlib.sha256(json.dumps(scope).encode()).hexdigest()
        payload = {
            "task": body.task,
            "entry_agent": body.entry_agent,
            "principal": principal.model_dump(mode="json"),
            "budget": budget.model_dump(),
        }
        job = Job(
            job_id=run_id,
            kind="agent.run",
            tenant_id=principal.tenant_id,
            idempotency_key=key,
            payload=payload,
        )
        accepted = await container.ports.queue.enqueue(job)
        return JSONResponse(status_code=202, content={"run_id": run_id, "queued": accepted})
    return await _run_sync(
        container, principal, run_id=run_id, entry_agent=body.entry_agent, task=body.task, budget=budget, resume=False
    )


@router.post("/runs/{run_id}/resume", response_model=None)
async def resume(run_id: str, container: ContainerDep, principal: PrincipalDep) -> AgentRunResult:
    """Continue a synchronous run that paused for approval (after the approval was decided).

    Only the user who started the run may resume it; it continues from the checkpoint and
    re-gates the pending tool calls (approved -> executed, rejected -> reported to the model).
    """
    approvals = [
        a
        for a in await container.ports.approvals.list(principal.tenant_id, status=None, limit=1000)
        if a.run_id == run_id
    ]
    if not approvals:
        raise NotFound("no approvals recorded for this run")
    ctx = approvals[0].context
    if approvals[0].requested_by != principal.user_id:
        raise AccessDenied("only the requester can resume this run")
    return await _run_sync(
        container,
        principal,
        run_id=run_id,
        entry_agent=str(ctx.get("entry_agent", "researcher")),
        task=str(ctx.get("task", "")),
        budget=RunBudget(**ctx["budget"]) if "budget" in ctx else container.agents.policy.budget,
        resume=True,
    )
