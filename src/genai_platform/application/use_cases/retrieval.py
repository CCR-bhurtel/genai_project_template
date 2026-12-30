"""Configurable dense / lexical / hybrid retrieval with weighted Reciprocal Rank Fusion.

Fusion lives in the application layer (not in a store adapter) so any VectorStorePort can be
combined with any LexicalStorePort. In hybrid mode a failure of one side degrades to the other
instead of failing the request.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from genai_platform.domain.models.rag import RetrievalHit, RetrievalMode
from genai_platform.domain.ports.llm import EmbeddingPort
from genai_platform.domain.ports.telemetry import MetricsPort
from genai_platform.domain.ports.vector import LexicalStorePort, VectorStorePort


@dataclass(frozen=True)
class RetrievalConfig:
    mode: RetrievalMode = RetrievalMode.HYBRID
    candidate_k: int = 20
    dense_weight: float = 0.5
    lexical_weight: float = 0.5
    rrf_k: int = 60
    # Current index profile. Dense hits embedded under another profile (e.g. the old embedding
    # model, mid-reindex) are dropped: vectors from different models are not comparable.
    index_profile: str | None = None


def rrf_fuse(
    ranked: Sequence[tuple[Sequence[RetrievalHit], float]], *, k: int = 60, top_k: int = 10
) -> list[RetrievalHit]:
    """Weighted RRF: ``score(d) = sum_i w_i / (k + rank_i(d))`` with 1-based ranks."""
    scores: dict[str, float] = {}
    chunks: dict[str, RetrievalHit] = {}
    for hits, weight in ranked:
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
            chunks.setdefault(cid, hit)
    order = sorted(scores, key=lambda c: (-scores[c], c))[:top_k]
    return [RetrievalHit(chunk=chunks[c].chunk, score=scores[c], source="hybrid") for c in order]


class Retriever:
    def __init__(
        self,
        *,
        embedder: EmbeddingPort,
        vector: VectorStorePort,
        lexical: LexicalStorePort,
        config: RetrievalConfig,
        metrics: MetricsPort,
    ) -> None:
        self._embedder = embedder
        self._vector = vector
        self._lexical = lexical
        self.config = config
        self._metrics = metrics

    async def _dense(self, tenant_id: str, query: str, k: int) -> list[RetrievalHit]:
        [embedding] = await self._embedder.embed([query])
        hits = await self._vector.search(tenant_id, embedding, top_k=k)
        profile = self.config.index_profile
        if profile is None:
            return hits
        fresh = [h for h in hits if h.chunk.metadata.get("index_profile", profile) == profile]
        if len(fresh) < len(hits):
            self._metrics.increment("retrieval.stale_profile_dropped", float(len(hits) - len(fresh)))
        return fresh

    async def retrieve(self, tenant_id: str, query: str, *, top_k: int | None = None) -> list[RetrievalHit]:
        cfg = self.config
        k = top_k or cfg.candidate_k
        if cfg.mode is RetrievalMode.DENSE:
            return await self._dense(tenant_id, query, k)
        if cfg.mode is RetrievalMode.LEXICAL:
            return await self._lexical.search(tenant_id, query, top_k=k)
        dense, lexical = await asyncio.gather(
            self._dense(tenant_id, query, k),
            self._lexical.search(tenant_id, query, top_k=k),
            return_exceptions=True,
        )
        lists: list[tuple[Sequence[RetrievalHit], float]] = []
        for name, res, weight in (("dense", dense, cfg.dense_weight), ("lexical", lexical, cfg.lexical_weight)):
            if isinstance(res, BaseException):
                self._metrics.increment("retrieval.degraded", tags={"side": name})
                continue
            lists.append((res, weight))
        if not lists:
            assert isinstance(dense, BaseException)
            raise dense
        return rrf_fuse(lists, k=cfg.rrf_k, top_k=k)
