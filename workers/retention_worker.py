"""Governance worker (singleton via leader lease):

* data retention per data class (``compliance.retention_days``, tenant overrides, legal hold),
* memory forgetting (expiry, decay, capacity),
* expiry of stale approval requests,
* operational gauges (pending approvals, stale index documents).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import structlog

from genai_platform.bootstrap.container import Container
from genai_platform.domain.models.documents import DocumentQuery
from workers._runtime import leader_loop, run_until_signal

log = structlog.get_logger("retention")


async def governance_pass(container: Container, ensure_held: Callable[[], None] = lambda: None) -> dict[str, object]:
    m = container.ports.metrics
    report = await container.compliance.sweep()
    ensure_held()
    forgetting = await container.memory.forgetting.sweep()
    ensure_held()
    expired = await container.approvals.expire_stale()
    profile = container.ingest.index_profile
    for tenant in await container.ports.documents.tenants():
        stale = await container.ports.documents.find(DocumentQuery(tenant_id=tenant, profile_not=profile, limit=10_000))
        m.gauge("index.stale_documents", float(len(stale)), tags={"tenant": tenant})
        m.gauge(
            "approvals.pending", float(await container.compliance.pending_approvals(tenant)), tags={"tenant": tenant}
        )
    m.gauge("retention.last_run_timestamp", container.clock.now().timestamp())
    summary = {
        "retention": report.model_dump(mode="json"),
        "memory": forgetting.__dict__,
        "approvals_expired": expired,
    }
    log.info("governance_pass", **summary)
    return summary


async def body(container: Container, stop: asyncio.Event) -> None:
    async def run(ensure_held: Callable[[], None]) -> None:
        await governance_pass(container, ensure_held)

    await leader_loop(
        container,
        stop,
        name="retention",
        interval_seconds=min(
            container.settings.compliance.retention_interval_seconds, container.settings.memory.forget_interval_seconds
        ),
        fn=run,
    )


if __name__ == "__main__":
    asyncio.run(run_until_signal("retention_worker", body))
