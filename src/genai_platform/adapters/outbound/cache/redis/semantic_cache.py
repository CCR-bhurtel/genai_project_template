"""Redis semantic cache partitioned by ``CacheScope.partition`` (tenant + ACL hash + model + temp).

Entries are a capped list per partition scanned client-side: correct and simple for modest
volumes. For large partitions switch to a RediSearch HNSW index with a TAG filter on the
partition (same scope semantics).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence

from genai_platform.adapters.outbound._redis import RedisClient
from genai_platform.adapters.outbound._text import cosine
from genai_platform.domain.ports.cache import CacheScope, is_cacheable


class RedisSemanticCache:
    def __init__(self, redis: RedisClient, *, prefix: str = "scache", max_entries: int = 500) -> None:
        self._r = redis
        self._prefix = prefix
        self._max = max_entries

    def _key(self, scope: CacheScope) -> str:
        return f"{self._prefix}:{{{scope.partition}}}"

    async def lookup(self, scope: CacheScope, embedding: Sequence[float], *, threshold: float) -> str | None:
        if not is_cacheable(scope):
            return None
        now = time.time()
        best: tuple[float, str] | None = None
        for raw in await self._r.lrange(self._key(scope), 0, self._max - 1):
            item = json.loads(raw)
            if item["exp"] <= now:
                continue
            sim = cosine(embedding, item["v"])
            if sim >= threshold and (best is None or sim > best[0]):
                best = (sim, item["val"])
        return best[1] if best else None

    async def store(self, scope: CacheScope, embedding: Sequence[float], value: str, *, ttl_seconds: int) -> None:
        if not is_cacheable(scope):
            return
        key = self._key(scope)
        item = json.dumps({"v": list(embedding), "val": value, "exp": time.time() + ttl_seconds})
        pipe = self._r.pipeline(transaction=True)
        pipe.lpush(key, item)
        pipe.ltrim(key, 0, self._max - 1)
        pipe.expire(key, ttl_seconds)
        await pipe.execute()

    async def purge_tenant(self, tenant_id: str) -> int:
        n = 0
        async for key in self._r.scan_iter(match=f"{self._prefix}:{{{tenant_id}:*", count=500):
            n += int(await self._r.llen(key))
            await self._r.delete(key)
        return n
