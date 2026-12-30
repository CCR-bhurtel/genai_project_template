"""Concurrency isolation.

* ``Bulkhead``: in-process semaphore with bounded wait. Protects the event loop and the
  upstream connection pool of *this* process.
* ``LeaseBackedBulkhead``: cluster-wide cap using N fenced lease slots (one Redis key each).
  Crashed holders lose their slot when the lease TTL lapses, so capacity cannot leak forever.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
from collections.abc import AsyncIterator

from genai_platform.domain.errors import BulkheadFull
from genai_platform.domain.models.leases import LeaseToken
from genai_platform.domain.ports.lease import LeaseHeartbeat, LeasePort


class Bulkhead:
    def __init__(self, name: str, *, max_concurrent: int, max_wait_seconds: float) -> None:
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self.name = name
        self.max_concurrent = max_concurrent
        self._max_wait = max_wait_seconds
        self._sem = asyncio.Semaphore(max_concurrent)
        self.in_flight = 0

    @contextlib.asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=self._max_wait)
        except TimeoutError as exc:
            raise BulkheadFull(f"bulkhead {self.name} saturated ({self.max_concurrent})") from exc
        self.in_flight += 1
        try:
            yield
        finally:
            self.in_flight -= 1
            self._sem.release()


class BulkheadRegistry:
    def __init__(self, *, max_concurrent: int, max_wait_seconds: float) -> None:
        self._max_concurrent = max_concurrent
        self._max_wait = max_wait_seconds
        self._items: dict[str, Bulkhead] = {}

    def get(self, key: str, *, max_concurrent: int | None = None) -> Bulkhead:
        bh = self._items.get(key)
        if bh is None:
            bh = Bulkhead(key, max_concurrent=max_concurrent or self._max_concurrent, max_wait_seconds=self._max_wait)
            self._items[key] = bh
        return bh


class LeaseBackedBulkhead:
    def __init__(
        self,
        port: LeasePort,
        key: str,
        *,
        slots: int,
        owner_id: str,
        ttl_seconds: float = 30.0,
        heartbeat_seconds: float = 10.0,
        max_wait_seconds: float = 2.0,
        poll_seconds: float = 0.05,
    ) -> None:
        self._port = port
        self._key = key
        self._slots = slots
        self._owner = owner_id
        self._ttl = ttl_seconds
        self._hb = heartbeat_seconds
        self._max_wait = max_wait_seconds
        self._poll = poll_seconds

    async def _try_acquire(self) -> LeaseToken | None:
        start = random.randrange(self._slots)  # spread contention across slots
        for i in range(self._slots):
            idx = (start + i) % self._slots
            lease = await self._port.acquire(f"bulkhead:{self._key}:{idx}", self._owner, ttl_seconds=self._ttl)
            if lease is not None:
                return lease
        return None

    @contextlib.asynccontextmanager
    async def slot(self) -> AsyncIterator[LeaseHeartbeat]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._max_wait
        lease = await self._try_acquire()
        while lease is None:
            if loop.time() >= deadline:
                raise BulkheadFull(f"distributed bulkhead {self._key} saturated ({self._slots})")
            await asyncio.sleep(self._poll)
            lease = await self._try_acquire()
        heartbeat = LeaseHeartbeat(self._port, lease, interval_seconds=self._hb, ttl_seconds=self._ttl)
        try:
            async with heartbeat:
                yield heartbeat
        finally:
            await self._port.release(heartbeat.lease)
