"""Usage meter, reaper, billing audit, leased job runner."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from genai_platform.adapters.outbound.leases.memory import InMemoryLeaseStore
from genai_platform.adapters.outbound.queue.memory import InMemoryDeadLetter, InMemoryQueue
from genai_platform.adapters.outbound.telemetry.memory import RecordingMetrics
from genai_platform.application.jobs.leased_runner import (
    JobContext,
    JobOutcome,
    JobResult,
    LeasedJobRunner,
    RunnerConfig,
)
from genai_platform.domain.errors import ProviderError, ProviderRejected
from genai_platform.domain.models.leases import ReservationStatus
from genai_platform.domain.models.messages import TokenUsage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.policies.pricing import ModelPricing
from genai_platform.domain.ports.queue import Job
from genai_platform.testing import ManualClock

PRICE = ModelPricing(input_per_1k_usd=1.0, output_per_1k_usd=2.0)


class TestMeterAndReaper:
    async def test_settle_refunds_unused_tokens(
        self, make_container: Callable[..., Any], alice: Principal, clock: ManualClock
    ) -> None:
        c = await make_container(clock=clock)
        res = await c.meter.reserve(alice, limiter_key="m", estimated_tokens=1000)
        assert await c.ports.rate_limiter.current_tokens("default", "m") == 1000
        entry = await c.meter.settle(
            res, usage=TokenUsage(input_tokens=100, output_tokens=50), provider="p", model="m", pricing=PRICE
        )
        assert entry is not None and entry.cost_usd == 0.2
        assert await c.ports.rate_limiter.current_tokens("default", "m") == 150
        assert await c.meter.settle(res, usage=TokenUsage(), provider="p", model="m", pricing=PRICE) is None

    async def test_reaper_refunds_orphans_and_late_settle_still_bills(
        self, make_container: Callable[..., Any], alice: Principal, clock: ManualClock
    ) -> None:
        c = await make_container(clock=clock)
        res = await c.meter.reserve(alice, limiter_key="m", estimated_tokens=800, job_id="job-9")
        # worker SIGKILLed here: no settle. Time passes beyond the reservation TTL.
        clock.advance(c.settings.leases.reservation_ttl_seconds + 1)
        report = await c.reaper.sweep()
        assert (report.expired, report.refunded_tokens, report.orphaned_jobs) == (1, 800, 1)
        assert (await c.ports.ledger.get(res.reservation_id)).status is ReservationStatus.EXPIRED  # type: ignore[union-attr]
        events = await c.ports.outbox.fetch_unpublished()
        assert events[-1].topic == "job.lease_expired" and events[-1].payload["job_id"] == "job-9"
        assert (await c.reaper.sweep()).expired == 0  # idempotent
        late = await c.meter.settle(
            res, usage=TokenUsage(input_tokens=10, output_tokens=10), provider="p", model="m", pricing=PRICE
        )
        assert late is not None  # billing captured even after expiry
        assert c.ports.metrics.counters["ledger.late_settlement"] == 1

    async def test_release_refunds_everything(
        self, make_container: Callable[..., Any], alice: Principal, clock: ManualClock
    ) -> None:
        c = await make_container(clock=clock)
        res = await c.meter.reserve(alice, limiter_key="m", estimated_tokens=500)
        await c.meter.release(res)
        assert await c.ports.rate_limiter.current_tokens("default", "m") == 0
        assert (await c.ports.ledger.get(res.reservation_id)).status is ReservationStatus.REFUNDED  # type: ignore[union-attr]

    async def test_billing_audit_flags_drift(self, make_container: Callable[..., Any], alice: Principal) -> None:
        c = await make_container()
        res = await c.meter.reserve(alice, limiter_key="m", estimated_tokens=100)
        await c.meter.settle(res, usage=TokenUsage(input_tokens=1000), provider="p", model="m", pricing=PRICE)
        records = await c.billing_audit.run({"default": 1.0, "acme": 0.5}, period="2026-01-01")
        by = {r.tenant_id: r for r in records}
        assert not by["default"].flagged and by["acme"].flagged
        assert [r.tenant_id for r in await c.ports.reconciliation.flagged()] == ["acme"]


def make_runner(
    handler: Any, *, clock: Any = None, leases: Any = None, hb: float = 0.05, ttl: float = 0.2
) -> tuple[LeasedJobRunner, InMemoryQueue, InMemoryDeadLetter]:
    q, dlq = InMemoryQueue(clock=clock), InMemoryDeadLetter(clock=clock)
    runner = LeasedJobRunner(
        queue=q,
        dlq=dlq,
        leases=leases or InMemoryLeaseStore(),
        metrics=RecordingMetrics(),
        handlers={"k": handler},
        owner_id="w1",
        config=RunnerConfig(
            lease_ttl_seconds=ttl, heartbeat_seconds=hb, retry_base_delay_seconds=0, busy_requeue_delay_seconds=0
        ),
    )
    return runner, q, dlq


class TestJobRunner:
    async def test_ack_on_success_and_fencing_token_exposed(self) -> None:
        seen: list[int] = []

        async def ok(job: Job, ctx: JobContext) -> JobResult:
            seen.append(ctx.fencing_token)
            return JobResult.DONE

        runner, q, _ = make_runner(ok)
        await q.enqueue(Job(job_id="j", kind="k", tenant_id="t"))
        assert await runner.run_once() is JobOutcome.ACKED
        assert seen == [1] and q.depth() == 0

    async def test_retry_then_dead_letter(self) -> None:
        async def flaky(job: Job, ctx: JobContext) -> JobResult:
            raise ProviderError("503")

        runner, q, dlq = make_runner(flaky)
        await q.enqueue(Job(job_id="j", kind="k", tenant_id="t", max_attempts=2))
        assert await runner.run_once() is JobOutcome.RETRIED
        assert await runner.run_once() is JobOutcome.DEAD_LETTERED
        assert [d.job.job_id for d in await dlq.list()] == ["j"]

    async def test_terminal_error_dead_letters_immediately(self) -> None:
        async def bad(job: Job, ctx: JobContext) -> JobResult:
            raise ProviderRejected("400")

        runner, q, _dlq = make_runner(bad)
        await q.enqueue(Job(job_id="j", kind="k", tenant_id="t"))
        assert await runner.run_once() is JobOutcome.DEAD_LETTERED

    async def test_duplicate_delivery_while_leased_is_requeued(self) -> None:
        leases = InMemoryLeaseStore()
        held = await leases.acquire("job:j", "other-worker", ttl_seconds=30)
        assert held is not None

        async def never(job: Job, ctx: JobContext) -> JobResult:
            raise AssertionError("must not run concurrently with the lease holder")

        runner, q, _ = make_runner(never, leases=leases)
        await q.enqueue(Job(job_id="j", kind="k", tenant_id="t"))
        assert await runner.run_once() is JobOutcome.LEASE_BUSY
        job = await q.dequeue(visibility_timeout_seconds=1)
        assert job is not None and job.attempts == 0  # busy requeue does not burn an attempt

    async def test_drain_signals_handler_to_checkpoint_and_requeue(self) -> None:
        started = asyncio.Event()

        async def long(job: Job, ctx: JobContext) -> JobResult:
            started.set()
            await ctx.cancel_event.wait()
            return JobResult.REQUEUE

        runner, q, _ = make_runner(long)
        await q.enqueue(Job(job_id="j", kind="k", tenant_id="t"))
        task = asyncio.create_task(runner.run_once())
        await started.wait()
        runner.drain()
        assert await task is JobOutcome.REQUEUED
        assert await runner.run_once() is None  # draining: no new work

    async def test_heartbeat_keeps_long_job_alive(self) -> None:
        async def slow(job: Job, ctx: JobContext) -> JobResult:
            await asyncio.sleep(0.5)  # > 2x TTL; heartbeat must renew
            ctx.ensure_lease()
            return JobResult.DONE

        runner, q, _ = make_runner(slow)
        await q.enqueue(Job(job_id="j", kind="k", tenant_id="t"))
        assert await runner.run_once() is JobOutcome.ACKED


async def test_relay_holds_failed_delivery_for_retry(make_container):
    import httpx
    import pytest

    from genai_platform.domain.ports.queue import OutboxEvent
    from workers.reconciliation_worker import ReconciliationClient, relay_outbox

    c = await make_container()
    event = OutboxEvent(event_id="e-1", topic="example", payload={}, created_at=c.clock.now())
    await c.ports.outbox.add(event)
    statuses = iter([503, 202])

    def handler(request):
        assert request.headers["Idempotency-Key"] == event.event_id
        return httpx.Response(next(statuses))

    async with httpx.AsyncClient(base_url="https://example.test", transport=httpx.MockTransport(handler)) as client:
        service = ReconciliationClient(client)
        with pytest.raises(httpx.HTTPStatusError):
            await relay_outbox(c, service.publish)
        assert await relay_outbox(c, service.publish) == 1
        assert await relay_outbox(c, service.publish) == 0
