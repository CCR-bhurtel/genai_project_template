"""Heartbeat renewal for Redis leases.

The renewal loop itself is transport-agnostic (``domain.ports.lease.LeaseHeartbeat``); this
module wires it to Redis and picks safe defaults: renew every TTL/3 so a single missed beat
(GC pause, Redis failover blip) does not lose the lease.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from genai_platform.adapters.outbound.leases.redis.lease import RedisLeaseStore
from genai_platform.domain.models.leases import LeaseToken
from genai_platform.domain.ports.lease import LeaseHeartbeat

__all__ = ["LeaseHeartbeat", "redis_heartbeat"]


def redis_heartbeat(
    store: RedisLeaseStore,
    lease: LeaseToken,
    *,
    on_lost: Callable[[BaseException], Awaitable[None] | None] | None = None,
) -> LeaseHeartbeat:
    return LeaseHeartbeat(
        store, lease, interval_seconds=lease.ttl_seconds / 3, ttl_seconds=lease.ttl_seconds, on_lost=on_lost
    )
