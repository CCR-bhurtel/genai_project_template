"""In-memory Okapi BM25 lexical index with tenant pre-filtering."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from genai_platform.adapters.outbound._text import terms
from genai_platform.domain.models.rag import Chunk, RetrievalHit


class InMemoryLexicalStore:
    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._docs: dict[str, dict[str, tuple[Chunk, Counter[str], int]]] = {}

    async def index(self, chunks: Sequence[Chunk]) -> int:
        for c in chunks:
            toks = terms(c.text)
            self._docs.setdefault(c.tenant_id, {})[c.chunk_id] = (c, Counter(toks), len(toks))
        return len(chunks)

    async def search(self, tenant_id: str, query: str, *, top_k: int) -> list[RetrievalHit]:
        docs = self._docs.get(tenant_id, {})
        if not docs:
            return []
        n = len(docs)
        avgdl = sum(d[2] for d in docs.values()) / n or 1.0
        q = terms(query)
        df = {t: sum(1 for d in docs.values() if t in d[1]) for t in set(q)}
        hits = []
        for chunk, tf, dl in docs.values():
            score = 0.0
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * f * (self._k1 + 1) / (f + self._k1 * (1 - self._b + self._b * dl / avgdl))
            if score > 0:
                hits.append(RetrievalHit(chunk=chunk, score=score, source="lexical"))
        hits.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return hits[:top_k]

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        bucket = self._docs.get(tenant_id, {})
        ids = [cid for cid, d in bucket.items() if d[0].document_id == document_id]
        for cid in ids:
            del bucket[cid]
        return len(ids)
