"""Agent worker: leased execution with heartbeat, fencing and checkpoint-on-SIGTERM.

SIGTERM -> runner.drain() -> each in-flight run's cancel_event is set -> the supervisor stops at
the step boundary, checkpoints the last committed state (fenced), returns CANCELLED -> the job
is requeued and another worker resumes from the checkpoint.
"""

from __future__ import annotations

import asyncio
import os

from genai_platform.application.jobs.leased_runner import (
    JobContext,
    JobHandler,
    JobResult,
    LeasedJobRunner,
    RunnerConfig,
)
from genai_platform.bootstrap.container import Container
from genai_platform.domain.errors import LeaseLost
from genai_platform.domain.models.budgets import RunBudget, StopReason
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.queue import Job
from workers._runtime import drain_all, run_until_signal


def make_agent_handler(container: Container) -> JobHandler:
    async def handle(job: Job, ctx: JobContext) -> JobResult:
        p = job.payload
        principal = Principal.model_validate(p["principal"])
        agents, refs = await container.agent_specs(principal, job.job_id)
        # Context stored with any approval request so a decision can re-enqueue this exact job.
        approval_context = {
            "async_mode": True,
            "entry_agent": p.get("entry_agent", "researcher"),
            "task": p["task"],
            "job_payload": {k: v for k, v in p.items() if k != "resume"},
        }
        result = await container.agents.run(
            principal,
            agents=agents,
            entry_agent=p.get("entry_agent", "researcher"),
            task=p["task"],
            run_id=job.job_id,
            fencing_token=ctx.fencing_token,
            cancel_event=ctx.cancel_event,
            resume=True,
            budget=RunBudget(**p["budget"]) if "budget" in p else None,
            approval_context=approval_context,
            prompt_refs=refs,
        )
        if result.reason_code is StopReason.LEASE_LOST:
            raise LeaseLost(f"run {job.job_id}: fenced out")
        if result.reason_code is StopReason.CANCELLED:
            return JobResult.REQUEUE
        if result.reason_code is StopReason.AWAITING_APPROVAL:
            # Parked: the checkpoint holds the proposal; ApprovalService enqueues the resume job.
            ctx.ensure_lease()
            await container.ports.audit.write(
                "agent.run.awaiting_approval",
                tenant_id=principal.tenant_id,
                data={"run_id": job.job_id, "approvals": list(result.pending_approvals)},
            )
            return JobResult.DONE
        ctx.ensure_lease()
        await container.ports.audit.write(
            "agent.run.finished",
            tenant_id=principal.tenant_id,
            data=result.model_dump(mode="json", exclude={"trajectory"}),
        )
        return JobResult.DONE

    return handle


def make_runner(container: Container, handlers: dict[str, JobHandler], owner: str) -> LeasedJobRunner:
    s = container.settings
    return LeasedJobRunner(
        queue=container.ports.queue,
        dlq=container.ports.dlq,
        leases=container.ports.lease,
        metrics=container.ports.metrics,
        handlers=handlers,
        owner_id=owner,
        config=RunnerConfig(
            lease_ttl_seconds=s.leases.ttl_seconds,
            heartbeat_seconds=s.leases.heartbeat_seconds,
            visibility_timeout_seconds=s.leases.visibility_timeout_seconds,
        ),
    )


async def main() -> None:
    concurrency = int(os.environ.get("AGENT_WORKER_CONCURRENCY", "4"))
    runners: list[LeasedJobRunner] = []

    async def body(container: Container, stop: asyncio.Event) -> None:
        owner = f"{container.settings.app.instance_id}:agent:{os.getpid()}"
        runners.extend(
            make_runner(container, {"agent.run": make_agent_handler(container)}, f"{owner}:{i}")
            for i in range(concurrency)
        )
        async with asyncio.TaskGroup() as tg:
            for r in runners:
                tg.create_task(r.run_forever())

    await run_until_signal("agent_worker", body, on_stop=lambda: drain_all(runners))


if __name__ == "__main__":
    asyncio.run(main())
