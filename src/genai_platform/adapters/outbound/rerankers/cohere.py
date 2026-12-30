"""Cohere Rerank (``cohere`` SDK, imported lazily). Timeouts are enforced by the use case."""

from __future__ import annotations

import os
from collections.abc import Sequence

from genai_platform.domain.models.rag import RetrievalHit


class CohereReranker:
    def __init__(self, *, model: str = "rerank-v3.5", api_key_env: str = "COHERE_API_KEY") -> None:
        import cohere

        self._client = cohere.AsyncClientV2(api_key=os.environ.get(api_key_env))  # TODO(live-adapter)
        self._model = model

    async def rerank(self, query: str, hits: Sequence[RetrievalHit], *, top_n: int) -> list[RetrievalHit]:
        resp = await self._client.rerank(
            model=self._model,
            query=query,  # TODO(live-adapter)
            documents=[h.chunk.text for h in hits],
            top_n=top_n,
        )
        return [
            RetrievalHit(chunk=hits[r.index].chunk, score=float(r.relevance_score), source="rerank")
            for r in resp.results
        ]
