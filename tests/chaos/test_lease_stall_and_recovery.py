"""Redis stalls / expired leases: the heartbeat detects loss, the runner aborts the handler
before it can write, and another worker recovers the job with a higher fence."""

from __future__ import annotations

import asyncio
from typing import Any

import fakeredis

from genai_platform.adapters.outbound.leases.redis.lease import RedisLeaseStore
from genai_platform.adapters.outbound.queue.memory import InMemoryDeadLetter, InMemoryQueue
from genai_platform.adapters.outbound.telemetry.memory import RecordingMetrics
from genai_platform.application.jobs.leased_runner import (
    JobContext,
    JobOutcome,
    JobResult,
    LeasedJobRunner,
    RunnerConfig,
)
from genai_platform.domain.models.leases import LeaseToken
from genai_platform.domain.ports.queue import Job


class StallingLeases(RedisLeaseStore):
    """Renewals hang (Redis failover / network partition) after the first ``ok_beats``."""

    def __init__(self, redis: Any, ok_beats: int) -> None:
        super().__init__(redis)
        self.ok_beats = ok_beats

    async def renew(self, lease: LeaseToken, *, ttl_seconds: float) -> LeaseToken:
        if self.ok_beats <= 0:
            await asyncio.sleep(3600)
        self.ok_beats -= 1
        return await super().renew(lease, ttl_seconds=ttl_seconds)


async def test_stalled_renewal_aborts_handler_and_job_is_recovered() -> None:
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    queue, dlq, metrics = InMemoryQueue(), InMemoryDeadLetter(), RecordingMetrics()
    cfg = RunnerConfig(lease_ttl_seconds=0.4, heartbeat_seconds=0.1, visibility_timeout_seconds=0.3)
    writes: list[tuple[str, int]] = []

    async def slow_handler(job: Job, ctx: JobContext) -> JobResult:
        await asyncio.sleep(2)  # long step; must be cancelled when the lease is lost
        writes.append(("a", ctx.fencing_token))
        return JobResult.DONE

    stalling = StallingLeases(redis, ok_beats=1)
    a = LeasedJobRunner(
        queue=queue, dlq=dlq, leases=stalling, metrics=metrics, handlers={"k": slow_handler}, owner_id="a", config=cfg
    )
    await queue.enqueue(Job(job_id="j", kind="k", tenant_id="t"))
    outcome = await asyncio.wait_for(a.run_once(), timeout=3)
    assert outcome is JobOutcome.LEASE_LOST and writes == []
    assert metrics.counters["jobs.lease_lost"] == 1

    async def good_handler(job: Job, ctx: JobContext) -> JobResult:
        writes.append(("b", ctx.fencing_token))
        return JobResult.DONE

    await asyncio.sleep(0.5)  # visibility timeout + lease TTL lapse
    b = LeasedJobRunner(
        queue=queue,
        dlq=dlq,
        leases=RedisLeaseStore(redis),
        metrics=metrics,
        handlers={"k": good_handler},
        owner_id="b",
        config=cfg,
    )
    assert await b.run_once() is JobOutcome.ACKED
    assert writes == [("b", 2)]
    await redis.aclose()
