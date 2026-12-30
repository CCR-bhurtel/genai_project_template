"""Fenced distributed lease port plus a transport-agnostic heartbeat helper.

Protocol semantics (implemented atomically, e.g. via Lua in the Redis adapter):

* ``acquire`` succeeds only if the resource is free or its lease expired; it increments the
  per-resource fencing counter and returns the new token.
* ``renew`` and ``release`` are compare-and-set on ``lease_id``: a slow/resurrected worker can
  never extend or delete a lease that now belongs to someone else.
* ``validate_fence`` lets state stores reject writes from superseded owners.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Protocol, runtime_checkable

from genai_platform.domain.errors import LeaseLost
from genai_platform.domain.models.leases import LeaseToken


@runtime_checkable
class LeasePort(Protocol):
    async def acquire(self, resource_id: str, owner_id: str, *, ttl_seconds: float) -> LeaseToken | None: ...

    async def renew(self, lease: LeaseToken, *, ttl_seconds: float) -> LeaseToken:
        """Extend the lease. Raise ``LeaseLost`` if it is no longer owned by ``lease.lease_id``."""
        ...

    async def release(self, lease: LeaseToken) -> bool:
        """Compare-and-delete. Returns False if the lease was already lost (never raises)."""
        ...

    async def current_fence(self, resource_id: str) -> int: ...

    async def validate_fence(self, resource_id: str, fencing_token: int) -> bool:
        """True iff ``fencing_token`` is the latest issued epoch for the resource."""
        ...


class LeaseHeartbeat:
    """Background renewal loop. Use as an async context manager around the protected work.

    On renewal failure it sets ``lost`` and invokes ``on_lost`` (typically cancelling the
    worker's task) so no further fenced writes are attempted. ``interval`` must be well under
    the TTL (rule of thumb: TTL / 3) to tolerate one missed beat.
    """

    def __init__(
        self,
        port: LeasePort,
        lease: LeaseToken,
        *,
        interval_seconds: float,
        ttl_seconds: float,
        on_lost: Callable[[BaseException], Awaitable[None] | None] | None = None,
    ) -> None:
        if interval_seconds >= ttl_seconds:
            raise ValueError("heartbeat interval must be shorter than the lease TTL")
        self._port = port
        self.lease = lease
        self._interval = interval_seconds
        self._ttl = ttl_seconds
        self._on_lost = on_lost
        self._task: asyncio.Task[None] | None = None
        self.lost = asyncio.Event()
        self.beats = 0

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            try:
                # A renewal that takes longer than the remaining TTL is as good as lost.
                self.lease = await asyncio.wait_for(
                    self._port.renew(self.lease, ttl_seconds=self._ttl), timeout=self._interval
                )
                self.beats += 1
            except (LeaseLost, TimeoutError, ConnectionError, OSError) as exc:
                self.lost.set()
                if self._on_lost is not None:
                    result = self._on_lost(exc)
                    if result is not None:
                        await result
                return

    def ensure_held(self) -> None:
        if self.lost.is_set():
            raise LeaseLost(f"lease on {self.lease.resource_id} lost")

    async def __aenter__(self) -> LeaseHeartbeat:
        self._task = asyncio.create_task(self._run(), name=f"lease-heartbeat:{self.lease.resource_id}")
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
