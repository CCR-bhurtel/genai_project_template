"""Deliver outbox events and reconcile the previous UTC day with a billing service."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import httpx
import structlog
from pydantic import FiniteFloat, TypeAdapter

from genai_platform.bootstrap.container import Container
from genai_platform.domain.ports.queue import OutboxEvent
from workers._runtime import periodic, run_until_signal

log = structlog.get_logger("reconciliation")
ProviderUsageSource = Callable[[datetime, datetime], Awaitable[dict[str, float]]]


class ReconciliationClient:
    """Protocol for a deployment-owned event receiver and attributed usage export."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client

    async def publish(self, event: OutboxEvent) -> None:
        response = await self.client.post(
            "events", json=event.model_dump(mode="json"), headers={"Idempotency-Key": event.event_id}
        )
        response.raise_for_status()

    async def usage(self, start: datetime, end: datetime) -> dict[str, float]:
        response = await self.client.get("usage", params={"start": start.isoformat(), "end": end.isoformat()})
        response.raise_for_status()
        return TypeAdapter(dict[str, FiniteFloat]).validate_json(response.content, strict=True)


async def run_audit(container: Container, source: ProviderUsageSource) -> int:
    end = container.clock.now().astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=1)
    totals = await source(start, end)
    if set(totals) != set(container.settings.tenants):
        raise ValueError("usage must cover exactly the configured tenants, including zero-spend tenants")
    records = await container.billing_audit.run(totals, period=start.date().isoformat(), since=start, until=end)
    flagged = [r for r in records if r.flagged]
    for r in flagged:
        log.warning("billing_drift", **r.model_dump())
    return len(flagged)


async def relay_outbox(container: Container, publish: Callable[[OutboxEvent], Awaitable[None]]) -> int:
    events = await container.ports.outbox.fetch_unpublished(limit=200)
    for ev in events:
        await publish(ev)
        await container.ports.outbox.mark_published([ev.event_id])
    return len(events)


async def body(container: Container, stop: asyncio.Event) -> None:
    url = os.getenv("RECONCILIATION_URL")
    token = os.getenv("RECONCILIATION_TOKEN")
    if not url:
        log.warning("reconciliation_disabled_outbox_retained")
        await stop.wait()
        return
    if not token or httpx.URL(url).scheme != "https":
        raise ValueError("reconciliation requires HTTPS and RECONCILIATION_TOKEN")
    audit_every = float(os.environ.get("BILLING_AUDIT_INTERVAL_SECONDS", str(6 * 3600)))
    relay_every = float(os.environ.get("OUTBOX_RELAY_INTERVAL_SECONDS", "2"))
    async with httpx.AsyncClient(base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=10) as client:
        service = ReconciliationClient(client)

        async def audit() -> None:
            flagged = await run_audit(container, service.usage)
            log.info("billing_audit_done", flagged=flagged)

        async def relay() -> None:
            await relay_outbox(container, service.publish)

        async with asyncio.TaskGroup() as tg:
            tg.create_task(periodic(stop, audit_every, audit))
            tg.create_task(periodic(stop, relay_every, relay))


if __name__ == "__main__":
    asyncio.run(run_until_signal("reconciliation_worker", body))
