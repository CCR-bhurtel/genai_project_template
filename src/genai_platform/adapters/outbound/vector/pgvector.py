"""Postgres + pgvector dense store and Postgres full-text lexical store (same ``chunks`` table)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from genai_platform.adapters.outbound._postgres import PgPool
from genai_platform.domain.models.rag import Chunk, RetrievalHit


def _vec(v: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def _chunk(row: Any) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        tenant_id=row["tenant_id"],
        text=row["text"],
        ordinal=row["ordinal"],
        acl=frozenset(row["acl"] or ()),
        source=row["source"],
        metadata=json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"]),
    )


class PgVectorStore:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def upsert(self, chunks: Sequence[Chunk]) -> int:
        rows = [
            (
                c.chunk_id,
                c.tenant_id,
                c.document_id,
                c.ordinal,
                c.text,
                list(c.acl),
                c.source,
                json.dumps(c.metadata),
                _vec(c.embedding or ()),
            )
            for c in chunks
        ]
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            await conn.executemany(
                """INSERT INTO chunks
                     (chunk_id, tenant_id, document_id, ordinal, text, acl, source, metadata, embedding)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8::jsonb,$9::vector)
                   ON CONFLICT (chunk_id) DO UPDATE SET text=EXCLUDED.text, acl=EXCLUDED.acl,
                     metadata=EXCLUDED.metadata, embedding=EXCLUDED.embedding""",
                rows,
            )
        return len(rows)

    async def search(self, tenant_id: str, embedding: Sequence[float], *, top_k: int) -> list[RetrievalHit]:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            rows = await conn.fetch(
                """SELECT *, 1 - (embedding <=> $2::vector) AS score FROM chunks
                   WHERE tenant_id = $1 ORDER BY embedding <=> $2::vector LIMIT $3""",
                tenant_id,
                _vec(embedding),
                top_k,
            )
        return [RetrievalHit(chunk=_chunk(r), score=float(r["score"]), source="dense") for r in rows]

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            status = await conn.execute(
                "DELETE FROM chunks WHERE tenant_id=$1 AND document_id=$2", tenant_id, document_id
            )
        return int(status.split()[-1])


class PgFullTextStore:
    """Lexical side backed by the generated ``tsv`` column; ``index`` is a no-op upsert guard."""

    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def index(self, chunks: Sequence[Chunk]) -> int:
        return len(chunks)  # tsv is GENERATED from text on upsert by PgVectorStore

    async def search(self, tenant_id: str, query: str, *, top_k: int) -> list[RetrievalHit]:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            rows = await conn.fetch(
                """SELECT *, ts_rank_cd(tsv, q) AS score FROM chunks, websearch_to_tsquery('english', $2) q
                   WHERE tenant_id = $1 AND tsv @@ q ORDER BY score DESC LIMIT $3""",
                tenant_id,
                query,
                top_k,
            )
        return [RetrievalHit(chunk=_chunk(r), score=float(r["score"]), source="lexical") for r in rows]

    async def delete_document(self, tenant_id: str, document_id: str) -> int:
        return 0  # rows are owned (and deleted) by PgVectorStore
