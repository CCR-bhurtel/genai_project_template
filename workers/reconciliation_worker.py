"""Reconciliation worker: outbox relay + periodic ledger-vs-provider billing audit."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import structlog

from genai_platform.bootstrap.container import Container
from workers._runtime import periodic, run_until_signal

log = structlog.get_logger("reconciliation")
ProviderUsageSource = Callable[[datetime, datetime], Awaitable[dict[str, float]]]


async def provider_usage_placeholder(start: datetime, end: datetime) -> dict[str, float]:
    # TODO(live-adapter): fetch invoiced usage per tenant from the provider usage/cost APIs
    # (OpenAI /v1/organization/costs, Anthropic Admin usage API, AWS CUR) or Stripe meters.
    return {}


async def run_audit(container: Container, source: ProviderUsageSource = provider_usage_placeholder) -> int:
    end = container.clock.now()
    start = end - timedelta(days=1)
    totals = await source(start, end)
    records = await container.billing_audit.run(totals, period=start.date().isoformat(), since=start)
    flagged = [r for r in records if r.flagged]
    for r in flagged:
        log.warning("billing_drift", **r.model_dump())
    return len(flagged)


async def relay_outbox(container: Container, publish: Callable[[str, dict[str, object]], Awaitable[None]]) -> int:
    events = await container.ports.outbox.fetch_unpublished(limit=200)
    for ev in events:
        await publish(ev.topic, ev.payload)  # at-least-once; consumers dedupe on event_id
    await container.ports.outbox.mark_published([e.event_id for e in events])
    return len(events)


async def log_publish(topic: str, payload: dict[str, object]) -> None:
    # TODO(live-adapter): publish to Kafka/SNS/EventBridge.
    log.info("outbox_event", topic=topic, payload=payload)


async def body(container: Container, stop: asyncio.Event) -> None:
    audit_every = float(os.environ.get("BILLING_AUDIT_INTERVAL_SECONDS", str(6 * 3600)))
    relay_every = float(os.environ.get("OUTBOX_RELAY_INTERVAL_SECONDS", "2"))

    async def audit() -> None:
        await run_audit(container)
        log.info("billing_audit_done", at=datetime.now(UTC).isoformat())

    async def relay() -> None:
        await relay_outbox(container, log_publish)

    async with asyncio.TaskGroup() as tg:
        tg.create_task(periodic(stop, audit_every, audit))
        tg.create_task(periodic(stop, relay_every, relay))


if __name__ == "__main__":
    asyncio.run(run_until_signal("reconciliation_worker", body))
