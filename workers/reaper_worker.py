"""Reaper: refunds TPM held by expired (orphaned) reservations and flags orphaned jobs.

Runs as a singleton via a leader lease, so N replicas never double-sweep. If the leader dies,
its lease expires and another replica takes over within one TTL.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os

import structlog

from genai_platform.bootstrap.container import Container
from genai_platform.domain.ports.lease import LeaseHeartbeat
from workers._runtime import periodic, run_until_signal

log = structlog.get_logger("reaper")
SWEEP_SECONDS = float(os.environ.get("REAPER_INTERVAL_SECONDS", "15"))


def _set_event(event: asyncio.Event, _exc: BaseException) -> None:
    event.set()


async def body(container: Container, stop: asyncio.Event) -> None:
    s = container.settings.leases
    owner = f"{container.settings.app.instance_id}:reaper:{os.getpid()}"
    while not stop.is_set():
        lease = await container.ports.lease.acquire("reaper:leader", owner, ttl_seconds=s.ttl_seconds)
        if lease is None:  # someone else leads; check again later
            await periodic_wait(stop, s.ttl_seconds / 2)
            continue
        lost = asyncio.Event()
        async with LeaseHeartbeat(
            container.ports.lease,
            lease,
            interval_seconds=s.heartbeat_seconds,
            ttl_seconds=s.ttl_seconds,
            on_lost=functools.partial(_set_event, lost),
        ) as hb:

            async def sweep() -> None:
                hb.ensure_held()
                report = await container.reaper.sweep()
                if report.expired:
                    log.info("reaper_sweep", **report.__dict__)

            sweeper = asyncio.create_task(periodic(stop, SWEEP_SECONDS, sweep))
            waiter = asyncio.create_task(lost.wait())
            await asyncio.wait({sweeper, waiter}, return_when=asyncio.FIRST_COMPLETED)
            sweeper.cancel()
            waiter.cancel()
        await container.ports.lease.release(hb.lease)


async def periodic_wait(stop: asyncio.Event, seconds: float) -> None:
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=seconds)


if __name__ == "__main__":
    asyncio.run(run_until_signal("reaper_worker", body))
