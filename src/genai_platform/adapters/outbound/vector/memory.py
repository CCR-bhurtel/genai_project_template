"""In-memory exact (brute-force cosine) vector store with tenant pre-filtering."""

from __future__ import annotations

from collections.abc import Sequence

from genai_platform.adapters.outbound._text import cosine
from genai_platform.domain.errors import ConfigurationError
from genai_platform.domain.models.rag import Chunk, RetrievalHit


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, Chunk]] = {}

    async def upsert(self, chunks: Sequence[Chunk]) -> int:
        for c in chunks:
            if c.embedding is None:
                raise ConfigurationError(f"chunk {c.chunk_id} has no embedding")
            self._data.setdefault(c.tenant_id, {})[c.chunk_id] = c
        return len(chunks)

    async def search(self, tenant_id: str, embedding: Sequence[float], *, top_k: int) -> list[RetrievalHit]:
        scored = [
            RetrievalHit(chunk=c, score=cosine(embedding, c.embedding or ()), source="dense")
            for c in self._data.get(tenant_id, {}).values()
        ]
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return scored[:top_k]

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        bucket = self._data.get(tenant_id, {})
        ids = [cid for cid, c in bucket.items() if c.document_id == document_id]
        for cid in ids:
            del bucket[cid]
        return len(ids)
