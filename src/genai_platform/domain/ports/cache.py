"""Exact and semantic response caches.

Cache isolation is a security property: a key that omits the tenant or the caller's ACL hash
can serve one user's ACL-filtered answer to another. Therefore ports accept a ``CacheScope``
(not a pre-built string) and the key derivation lives here, in the domain, once.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict


class CacheScope(BaseModel):
    """Every dimension that can change a response's correctness or visibility."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    acl_hash: str
    model_version: str
    temperature_policy: str
    # Index/prompt state the response was derived from (RAG): index profile + generation, prompt
    # version. Any change produces a new partition, so stale answers are never served.
    index_version: str = "-"

    @property
    def partition(self) -> str:
        return ":".join(
            (self.tenant_id, self.acl_hash, self.model_version, self.temperature_policy, self.index_version)
        )


def temperature_policy(temperature: float, *, cacheable_max: float = 0.0) -> str:
    """Bucket the sampling temperature into a cache policy label.

    ``t0`` (deterministic) responses are cacheable. Anything above ``cacheable_max`` is
    labelled ``nocache`` and callers MUST skip caching for it.
    """
    if temperature <= 0.0:
        return "t0"
    if temperature <= cacheable_max:
        return f"t{round(temperature, 2)}"
    return "nocache"


def is_cacheable(scope: CacheScope) -> bool:
    return scope.temperature_policy != "nocache"


def cache_key(namespace: str, scope: CacheScope, material: str) -> str:
    """``namespace:tenant:acl_hash:model_version:temp_policy:index_version:sha256(material)``."""
    digest = hashlib.sha256(material.encode()).hexdigest()
    return f"{namespace}:{scope.partition}:{digest}"


@runtime_checkable
class ExactCachePort(Protocol):
    async def get(self, scope: CacheScope, material: str) -> str | None: ...

    async def set(self, scope: CacheScope, material: str, value: str, *, ttl_seconds: int) -> None: ...

    async def purge_tenant(self, tenant_id: str) -> int:
        """Drop every entry of a tenant (erasure / offboarding / emergency invalidation)."""
        ...


@runtime_checkable
class SemanticCachePort(Protocol):
    """Nearest-neighbour cache. Lookups only compare entries within the same ``scope.partition``."""

    async def lookup(self, scope: CacheScope, embedding: Sequence[float], *, threshold: float) -> str | None: ...

    async def store(self, scope: CacheScope, embedding: Sequence[float], value: str, *, ttl_seconds: int) -> None: ...

    async def purge_tenant(self, tenant_id: str) -> int: ...
