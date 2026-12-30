"""Redis fenced leases (single Redis primary).

Keys share a hash tag ``{resource}`` so scripts stay single-slot under Redis Cluster.
For multi-primary safety requirements beyond what fencing gives you, back fencing with the
durable store (Postgres) rather than adopting Redlock.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

from genai_platform.adapters.outbound._redis import RedisClient, load_lua
from genai_platform.domain.errors import LeaseLost
from genai_platform.domain.models.leases import FencingToken, LeaseToken
from genai_platform.domain.ports.clock import Clock, SystemClock


class RedisLeaseStore:
    def __init__(self, redis: RedisClient, *, prefix: str = "lease", clock: Clock | None = None) -> None:
        self._r = redis
        self._prefix = prefix
        self._clock = clock or SystemClock()
        self._acquire = redis.register_script(load_lua(__file__, "acquire_fence.lua"))
        self._renew = redis.register_script(load_lua(__file__, "renew.lua"))
        self._release = redis.register_script(load_lua(__file__, "release.lua"))

    def _keys(self, resource_id: str) -> tuple[str, str]:
        tag = f"{{{resource_id}}}"
        return f"{self._prefix}:{tag}:holder", f"{self._prefix}:{tag}:fence"

    async def acquire(self, resource_id: str, owner_id: str, *, ttl_seconds: float) -> LeaseToken | None:
        lease_id = uuid.uuid4().hex
        ok, fence = await self._acquire(
            keys=list(self._keys(resource_id)), args=[lease_id, owner_id, int(ttl_seconds * 1000)]
        )
        if int(ok) != 1:
            return None
        return LeaseToken(
            resource_id=resource_id,
            lease_id=lease_id,
            owner_id=owner_id,
            fencing_token=FencingToken(resource_id=resource_id, value=int(fence)),
            expires_at=self._clock.now() + timedelta(seconds=ttl_seconds),
            ttl_seconds=ttl_seconds,
        )

    async def renew(self, lease: LeaseToken, *, ttl_seconds: float) -> LeaseToken:
        holder, _ = self._keys(lease.resource_id)
        if int(await self._renew(keys=[holder], args=[lease.lease_id, int(ttl_seconds * 1000)])) != 1:
            raise LeaseLost(f"lease {lease.resource_id} no longer owned by {lease.owner_id}")
        return lease.model_copy(
            update={"expires_at": self._clock.now() + timedelta(seconds=ttl_seconds), "ttl_seconds": ttl_seconds}
        )

    async def release(self, lease: LeaseToken) -> bool:
        holder, _ = self._keys(lease.resource_id)
        return int(await self._release(keys=[holder], args=[lease.lease_id])) == 1

    async def current_fence(self, resource_id: str) -> int:
        _, fence = self._keys(resource_id)
        return int(await self._r.get(fence) or 0)

    async def validate_fence(self, resource_id: str, fencing_token: int) -> bool:
        return fencing_token == await self.current_fence(resource_id)
