"""Qdrant dense store (``qdrant-client``, imported lazily). Tenant isolation via payload filter."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from genai_platform.domain.models.rag import Chunk, RetrievalHit


class QdrantVectorStore:
    def __init__(self, *, url: str = "http://localhost:6333", collection: str = "chunks") -> None:
        from qdrant_client import AsyncQdrantClient, models

        self._m = models
        self._client = AsyncQdrantClient(url=url)  # TODO(live-adapter): requires a running Qdrant
        self._collection = collection

    @staticmethod
    def _pid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    async def upsert(self, chunks: Sequence[Chunk]) -> int:
        points = [
            self._m.PointStruct(
                id=self._pid(c.chunk_id),
                vector=list(c.embedding or ()),
                payload=c.model_dump(mode="json", exclude={"embedding"}),
            )
            for c in chunks
        ]
        await self._client.upsert(self._collection, points=points)
        return len(points)

    async def search(self, tenant_id: str, embedding: Sequence[float], *, top_k: int) -> list[RetrievalHit]:
        flt = self._m.Filter(must=[self._m.FieldCondition(key="tenant_id", match=self._m.MatchValue(value=tenant_id))])
        res = await self._client.query_points(self._collection, query=list(embedding), query_filter=flt, limit=top_k)
        return [
            RetrievalHit(chunk=Chunk.model_validate(p.payload), score=float(p.score), source="dense")
            for p in res.points
        ]

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        flt = self._m.Filter(
            must=[
                self._m.FieldCondition(key="tenant_id", match=self._m.MatchValue(value=tenant_id)),
                self._m.FieldCondition(key="document_id", match=self._m.MatchValue(value=document_id)),
            ]
        )
        await self._client.delete(self._collection, points_selector=self._m.FilterSelector(filter=flt))
        return 0
