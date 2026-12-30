"""In-memory exact and semantic caches honoring ``CacheScope`` partitions and TTLs."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from genai_platform.adapters.outbound._text import cosine
from genai_platform.domain.ports.cache import CacheScope, cache_key, is_cacheable
from genai_platform.domain.ports.clock import Clock, SystemClock


class InMemoryExactCache:
    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._data: dict[str, tuple[str, datetime]] = {}

    async def get(self, scope: CacheScope, material: str) -> str | None:
        if not is_cacheable(scope):
            return None
        item = self._data.get(cache_key("exact", scope, material))
        if item is None or item[1] <= self._clock.now():
            return None
        return item[0]

    async def set(self, scope: CacheScope, material: str, value: str, *, ttl_seconds: int) -> None:
        if not is_cacheable(scope):
            return
        self._data[cache_key("exact", scope, material)] = (value, self._clock.now() + timedelta(seconds=ttl_seconds))

    async def purge_tenant(self, tenant_id: str) -> int:
        keys = [k for k in self._data if k.startswith(f"exact:{tenant_id}:")]
        for k in keys:
            del self._data[k]
        return len(keys)


class InMemorySemanticCache:
    def __init__(self, *, clock: Clock | None = None, max_entries_per_partition: int = 1000) -> None:
        self._clock = clock or SystemClock()
        self._max = max_entries_per_partition
        self._data: dict[str, list[tuple[tuple[float, ...], str, datetime]]] = {}

    async def lookup(self, scope: CacheScope, embedding: Sequence[float], *, threshold: float) -> str | None:
        if not is_cacheable(scope):
            return None
        now = self._clock.now()
        best: tuple[float, str] | None = None
        for vec, value, exp in self._data.get(scope.partition, []):
            if exp <= now:
                continue
            sim = cosine(embedding, vec)
            if sim >= threshold and (best is None or sim > best[0]):
                best = (sim, value)
        return best[1] if best else None

    async def store(self, scope: CacheScope, embedding: Sequence[float], value: str, *, ttl_seconds: int) -> None:
        if not is_cacheable(scope):
            return
        bucket = self._data.setdefault(scope.partition, [])
        bucket.append((tuple(embedding), value, self._clock.now() + timedelta(seconds=ttl_seconds)))
        del bucket[: max(0, len(bucket) - self._max)]

    async def purge_tenant(self, tenant_id: str) -> int:
        keys = [k for k in self._data if k.startswith(f"{tenant_id}:")]
        n = sum(len(self._data[k]) for k in keys)
        for k in keys:
            del self._data[k]
        return n
