"""Local cross-encoder reranker (sentence-transformers)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from genai_platform.domain.models.rag import RetrievalHit


class CrossEncoderReranker:
    def __init__(self, *, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model)  # TODO(live-adapter): downloads model weights

    async def rerank(self, query: str, hits: Sequence[RetrievalHit], *, top_n: int) -> list[RetrievalHit]:
        scores = await asyncio.to_thread(self._model.predict, [(query, h.chunk.text) for h in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda x: -float(x[1]))[:top_n]
        return [RetrievalHit(chunk=h.chunk, score=float(s), source="rerank") for h, s in ranked]
