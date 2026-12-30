"""Pass-through reranker: keeps the fused order."""

from __future__ import annotations

from collections.abc import Sequence

from genai_platform.domain.models.rag import RetrievalHit


class NoopReranker:
    async def rerank(self, query: str, hits: Sequence[RetrievalHit], *, top_n: int) -> list[RetrievalHit]:
        return list(hits)[:top_n]
