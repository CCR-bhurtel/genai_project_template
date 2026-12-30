"""Retrieval index ports.

Stores apply a *pre-filter* on ``tenant_id`` (cheap, index-level isolation). Document-level ACLs
are enforced again *after* retrieval by ``application.guards.acl_guard`` because filtered ANN
indexes are known to leak under approximate search, stale ACL denormalization, or misconfigured
filters. Defense in depth: never trust one layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from genai_platform.domain.models.rag import Chunk, RetrievalHit


@runtime_checkable
class VectorStorePort(Protocol):
    async def upsert(self, chunks: Sequence[Chunk]) -> int:
        """Idempotent upsert keyed by ``chunk_id``. Chunks MUST carry embeddings."""
        ...

    async def search(self, tenant_id: str, embedding: Sequence[float], *, top_k: int) -> list[RetrievalHit]: ...

    async def delete_document(self, tenant_id: str, document_id: str) -> int: ...


@runtime_checkable
class LexicalStorePort(Protocol):
    async def index(self, chunks: Sequence[Chunk]) -> int:
        """Idempotent indexing keyed by ``chunk_id``."""
        ...

    async def search(self, tenant_id: str, query: str, *, top_k: int) -> list[RetrievalHit]: ...

    async def delete_document(self, tenant_id: str, document_id: str) -> int: ...
