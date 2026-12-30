"""Deterministic term-overlap reranker with optional latency injection (timeout-fallback tests)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from genai_platform.adapters.outbound._text import terms
from genai_platform.domain.models.rag import RetrievalHit


class OverlapReranker:
    def __init__(self, *, delay_seconds: float = 0.0) -> None:
        self._delay = delay_seconds

    async def rerank(self, query: str, hits: Sequence[RetrievalHit], *, top_n: int) -> list[RetrievalHit]:
        if self._delay:
            await asyncio.sleep(self._delay)
        q = set(terms(query))
        scored = []
        for h in hits:
            t = set(terms(h.chunk.text))
            score = len(q & t) / len(q) if q else 0.0
            scored.append(RetrievalHit(chunk=h.chunk, score=score + h.score * 1e-3, source="rerank"))
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return scored[:top_n]
