"""Ingest worker: idempotent chunk/embed/upsert consumer with a fence check before writes."""

from __future__ import annotations

import asyncio
import base64
import os
from collections.abc import Awaitable, Callable

from genai_platform.application.jobs.leased_runner import JobContext, JobHandler, JobResult, LeasedJobRunner
from genai_platform.bootstrap.container import Container
from genai_platform.domain.errors import LeaseLost
from genai_platform.domain.models.documents import RawDocument
from genai_platform.domain.models.rag import Document
from genai_platform.domain.ports.queue import Job
from workers._runtime import drain_all, run_until_signal
from workers.agent_worker import make_runner
from workers.dispatch import shared_handlers


def _fence(container: Container, job: Job, ctx: JobContext) -> Callable[[], Awaitable[None]]:
    async def fence_check() -> None:
        ctx.ensure_lease()
        if not await container.ports.lease.validate_fence(f"job:{job.job_id}", ctx.fencing_token):
            raise LeaseLost(f"ingest {job.job_id}: superseded by a newer owner")

    return fence_check


def make_ingest_handler(container: Container) -> JobHandler:
    """``ingest`` (text document) and ``ingest.raw`` (uploaded bytes -> parser -> pipeline)."""

    async def handle(job: Job, ctx: JobContext) -> JobResult:
        fence = _fence(container, job, ctx)
        if job.kind == "ingest.raw":
            payload = dict(job.payload["raw"])
            if job.payload.get("encoding") == "base64":
                payload["content"] = base64.b64decode(payload["content"], validate=True)
            raw = RawDocument.model_validate(payload)
            await container.ingest.ingest_raw(raw, fence_check=fence)
        else:
            doc = Document.model_validate(job.payload["document"])
            await container.ingest.ingest(doc, fence_check=fence)
        return JobResult.DONE

    return handle


def make_delete_handler(container: Container) -> JobHandler:
    async def handle(job: Job, ctx: JobContext) -> JobResult:
        p = job.payload
        await container.ingest.delete(
            p["tenant_id"], p["document_id"], purge=bool(p.get("purge")), fence_check=_fence(container, job, ctx)
        )
        return JobResult.DONE

    return handle


def make_reindex_handler(container: Container) -> JobHandler:
    """Rebuild documents whose index profile is stale (embedding model / chunker changed)."""

    async def handle(job: Job, ctx: JobContext) -> JobResult:
        p = job.payload
        report = await container.ingest.reindex(tenant_id=p.get("tenant_id"), all_documents=bool(p.get("all")))
        ctx.ensure_lease()
        await container.ports.audit.write(
            "index.reindexed",
            tenant_id=p.get("tenant_id") or "_platform",
            data={"scanned": report.scanned, "reindexed": report.reindexed, "failed": len(report.failed)},
        )
        return JobResult.DONE

    return handle


def handlers(container: Container) -> dict[str, JobHandler]:
    ingest = make_ingest_handler(container)
    return {
        "ingest": ingest,
        "ingest.raw": ingest,
        "ingest.delete": make_delete_handler(container),
        "ingest.reindex": make_reindex_handler(container),
    }


async def main() -> None:
    concurrency = int(os.environ.get("INGEST_WORKER_CONCURRENCY", "4"))
    runners: list[LeasedJobRunner] = []

    async def body(container: Container, stop: asyncio.Event) -> None:
        owner = f"{container.settings.app.instance_id}:ingest:{os.getpid()}"
        runners.extend(make_runner(container, shared_handlers(container), f"{owner}:{i}") for i in range(concurrency))
        async with asyncio.TaskGroup() as tg:
            for r in runners:
                tg.create_task(r.run_forever())

    await run_until_signal("ingest_worker", body, on_stop=lambda: drain_all(runners))


if __name__ == "__main__":
    asyncio.run(main())
