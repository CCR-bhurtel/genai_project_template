"""In-memory fenced lease store (single process). Same semantics as the Redis Lua scripts."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from genai_platform.domain.errors import LeaseLost
from genai_platform.domain.models.leases import FencingToken, LeaseToken
from genai_platform.domain.ports.clock import Clock, SystemClock


@dataclass
class _Held:
    lease_id: str
    owner_id: str
    fence: int
    expires_at: datetime


class InMemoryLeaseStore:
    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._held: dict[str, _Held] = {}
        self._fences: dict[str, int] = {}

    def _live(self, resource_id: str) -> _Held | None:
        h = self._held.get(resource_id)
        if h is not None and h.expires_at <= self._clock.now():
            del self._held[resource_id]
            return None
        return h

    async def acquire(self, resource_id: str, owner_id: str, *, ttl_seconds: float) -> LeaseToken | None:
        if self._live(resource_id) is not None:
            return None
        fence = self._fences.get(resource_id, 0) + 1
        self._fences[resource_id] = fence
        held = _Held(uuid.uuid4().hex, owner_id, fence, self._clock.now() + timedelta(seconds=ttl_seconds))
        self._held[resource_id] = held
        return LeaseToken(
            resource_id=resource_id,
            lease_id=held.lease_id,
            owner_id=owner_id,
            fencing_token=FencingToken(resource_id=resource_id, value=fence),
            expires_at=held.expires_at,
            ttl_seconds=ttl_seconds,
        )

    async def renew(self, lease: LeaseToken, *, ttl_seconds: float) -> LeaseToken:
        h = self._live(lease.resource_id)
        if h is None or h.lease_id != lease.lease_id:
            raise LeaseLost(f"lease {lease.resource_id} no longer owned by {lease.owner_id}")
        h.expires_at = self._clock.now() + timedelta(seconds=ttl_seconds)
        return lease.model_copy(update={"expires_at": h.expires_at, "ttl_seconds": ttl_seconds})

    async def release(self, lease: LeaseToken) -> bool:
        h = self._live(lease.resource_id)
        if h is None or h.lease_id != lease.lease_id:
            return False
        del self._held[lease.resource_id]
        return True

    async def current_fence(self, resource_id: str) -> int:
        return self._fences.get(resource_id, 0)

    async def validate_fence(self, resource_id: str, fencing_token: int) -> bool:
        return fencing_token == self._fences.get(resource_id, 0)
