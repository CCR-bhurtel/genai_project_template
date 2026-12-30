"""Redis exact-match response cache; keys from ``domain.ports.cache.cache_key`` (ACL-salted)."""

from __future__ import annotations

from genai_platform.adapters.outbound._redis import RedisClient
from genai_platform.domain.ports.cache import CacheScope, cache_key, is_cacheable


class RedisExactCache:
    def __init__(self, redis: RedisClient, *, prefix: str = "cache") -> None:
        self._r = redis
        self._prefix = prefix

    async def get(self, scope: CacheScope, material: str) -> str | None:
        if not is_cacheable(scope):
            return None
        value = await self._r.get(f"{self._prefix}:{cache_key('exact', scope, material)}")
        return None if value is None else str(value)

    async def set(self, scope: CacheScope, material: str, value: str, *, ttl_seconds: int) -> None:
        if not is_cacheable(scope):
            return
        await self._r.set(f"{self._prefix}:{cache_key('exact', scope, material)}", value, ex=ttl_seconds)

    async def purge_tenant(self, tenant_id: str) -> int:
        n = 0
        async for key in self._r.scan_iter(match=f"{self._prefix}:exact:{tenant_id}:*", count=500):
            n += int(await self._r.delete(key))
        return n
