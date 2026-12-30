"""Worker dies without running ``finally`` (SIGKILL / OOM / node loss).

Asserts: the lease lapses, a new worker takes over with a higher fencing token, the dead
worker's late writes are rejected (split-brain blocked), orphaned TPM is refunded by the reaper,
and the job is redelivered and completed exactly once.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from typing import Any

import pytest

from genai_platform.application.jobs.leased_runner import JobContext, JobOutcome, JobResult, LeasedJobRunner
from genai_platform.domain.errors import StaleFencingToken
from genai_platform.domain.models.budgets import AgentCheckpoint
from genai_platform.domain.models.leases import Reservation
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.queue import Job
from genai_platform.testing import ManualClock


async def test_simulated_sigkill_recovery(
    make_container: Callable[..., Any], alice: Principal, clock: ManualClock
) -> None:
    c = await make_container(clock=clock)
    ttl = c.settings.leases.ttl_seconds
    await c.ports.queue.enqueue(Job(job_id="job-1", kind="agent.run", tenant_id="default"))

    # --- worker A claims the job, takes the lease, reserves TPM, checkpoints... then is SIGKILLed.
    job = await c.ports.queue.dequeue(visibility_timeout_seconds=c.settings.leases.visibility_timeout_seconds)
    assert job is not None
    lease_a = await c.ports.lease.acquire("job:job-1", "worker-a", ttl_seconds=ttl)
    assert lease_a is not None
    await c.meter.reserve(alice, limiter_key="fake:deterministic-chat", estimated_tokens=5_000, job_id="job-1")

    def checkpoint(step: int) -> AgentCheckpoint:
        return AgentCheckpoint(
            run_id="job-1",
            tenant_id="default",
            step=step,
            active_agent="a",
            messages=(),
            tool_calls_made=0,
            cost_usd=0,
            created_at=clock.now(),
        )

    await c.ports.stm.save_checkpoint(checkpoint(1), fencing_token=lease_a.fencing_token.value)
    # (no release, no settle, no ack: the process is gone)

    # --- time passes: lease TTL, reservation TTL and visibility timeout all lapse.
    clock.advance(max(ttl, c.settings.leases.reservation_ttl_seconds, c.settings.leases.visibility_timeout_seconds) + 1)

    report = await c.reaper.sweep()
    assert report.expired == 1 and report.refunded_tokens == 5_000
    assert await c.ports.rate_limiter.current_tokens("default", "fake:deterministic-chat") == 0

    # --- worker B gets the redelivered job and a strictly higher fence.
    done: list[int] = []

    async def handler(job: Job, ctx: JobContext) -> JobResult:
        await c.ports.stm.save_checkpoint(checkpoint(2), fencing_token=ctx.fencing_token)
        done.append(ctx.fencing_token)
        return JobResult.DONE

    runner_b = LeasedJobRunner(
        queue=c.ports.queue,
        dlq=c.ports.dlq,
        leases=c.ports.lease,
        metrics=c.ports.metrics,
        handlers={"agent.run": handler},
        owner_id="worker-b",
    )
    assert await runner_b.run_once() is JobOutcome.ACKED
    assert done == [lease_a.fencing_token.value + 1]

    # --- worker A "resurrects" (it was only paused, e.g. a long GC / VM freeze): its writes bounce.
    with pytest.raises(StaleFencingToken):
        await c.ports.stm.save_checkpoint(checkpoint(99), fencing_token=lease_a.fencing_token.value)
    assert await c.ports.lease.release(lease_a) is False
    assert (await c.ports.stm.load_checkpoint("job-1")).step == 2  # type: ignore[union-attr]
    assert await c.ports.queue.dequeue(visibility_timeout_seconds=1) is None  # completed exactly once


CHILD = textwrap.dedent(
    """
    import asyncio, json, os, sys
    from genai_platform.adapters.outbound._redis import create_redis
    from genai_platform.adapters.outbound.leases.redis.lease import RedisLeaseStore
    from genai_platform.adapters.outbound.ratelimit.redis.limiter import RedisRateLimiter
    from genai_platform.domain.ports.lease import LeaseHeartbeat

    async def main():
        r = create_redis(os.environ["REDIS_URL"])
        leases, limiter = RedisLeaseStore(r), RedisRateLimiter(r)
        lease = await leases.acquire("chaos:job", "child", ttl_seconds=1.0)
        d = await limiter.reserve(tenant_id="chaos", limiter_key="m", estimated_tokens=777, rpm_limit=100,
                                  tpm_limit=10_000, reservation_ttl_seconds=1)
        print(json.dumps({"fence": lease.fencing_token.value, "reservation": d.reservation.model_dump(mode="json")}),
              flush=True)
        async with LeaseHeartbeat(leases, lease, interval_seconds=0.3, ttl_seconds=1.0):
            await asyncio.sleep(3600)

    asyncio.run(main())
    """
)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("REDIS_URL"), reason="needs a real Redis (REDIS_URL) shared across processes")
async def test_real_process_sigkill_against_redis() -> None:
    from genai_platform.adapters.outbound._redis import create_redis
    from genai_platform.adapters.outbound.leases.redis.lease import RedisLeaseStore
    from genai_platform.adapters.outbound.ratelimit.redis.limiter import RedisRateLimiter

    r = create_redis(os.environ["REDIS_URL"])
    await r.delete(*[k async for k in r.scan_iter("*chaos*")] or ["_"])
    proc = subprocess.Popen(  # noqa: ASYNC220 - need a raw pid to SIGKILL
        [sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True, env=os.environ.copy()
    )
    try:
        assert proc.stdout is not None
        info = json.loads(await asyncio.to_thread(proc.stdout.readline))
        leases, limiter = RedisLeaseStore(r), RedisRateLimiter(r)
        await asyncio.sleep(1.5)  # heartbeat is keeping it alive beyond one TTL
        assert await leases.acquire("chaos:job", "parent", ttl_seconds=1.0) is None
        assert await limiter.current_tokens("chaos", "m") == 777
        proc.kill()  # SIGKILL: no finally, no release
        proc.wait(timeout=5)
        await asyncio.sleep(1.2)
        new = await leases.acquire("chaos:job", "parent", ttl_seconds=1.0)
        assert new is not None and new.fencing_token.value == info["fence"] + 1
        assert await limiter.refund(Reservation.model_validate(info["reservation"])) == 777
        assert await limiter.current_tokens("chaos", "m") == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        await r.aclose()
