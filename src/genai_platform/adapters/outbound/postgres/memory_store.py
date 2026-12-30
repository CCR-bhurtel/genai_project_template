"""Postgres long-term memory: filters by tenant/namespace/kind first, then ranks by pgvector
cosine (when the query has an embedding) or full-text rank. Schema: migration ``0003_memory``."""

from __future__ import annotations

import builtins
import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from genai_platform.adapters.outbound._postgres import PgPool
from genai_platform.adapters.outbound._text import terms
from genai_platform.domain.models.memory import MemoryItem, MemoryKind, MemoryQuery, MemorySource, ScoredMemory

_COLS = (
    "tenant_id, memory_id, namespace, kind, key, content, tags, importance, confidence, source, origin, "
    "embedding::text AS embedding, pinned, sensitivity, created_at, updated_at, last_accessed_at, access_count, "
    "expires_at, supersedes, metadata"
)


def _vec(v: Sequence[float] | None) -> str | None:
    return None if v is None else "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def _item(r: Any) -> MemoryItem:
    emb = r["embedding"]
    meta = r["metadata"]
    return MemoryItem(
        memory_id=r["memory_id"],
        tenant_id=r["tenant_id"],
        namespace=r["namespace"],
        kind=MemoryKind(r["kind"]),
        key=r["key"],
        content=r["content"],
        tags=tuple(r["tags"] or ()),
        importance=r["importance"],
        confidence=r["confidence"],
        source=MemorySource(r["source"]),
        origin=r["origin"],
        embedding=tuple(float(x) for x in emb.strip("[]").split(",")) if emb else None,
        pinned=r["pinned"],
        sensitivity=tuple(r["sensitivity"] or ()),
        created_at=r["created_at"],
        updated_at=r["updated_at"],
        last_accessed_at=r["last_accessed_at"],
        access_count=r["access_count"],
        expires_at=r["expires_at"],
        supersedes=r["supersedes"],
        metadata=json.loads(meta) if isinstance(meta, str) else (meta or {}),
    )


def _n(status: str) -> int:
    try:
        return int(status.split()[-1])
    except (ValueError, IndexError):
        return 0


class PostgresLongTermMemory:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def put(self, item: MemoryItem) -> MemoryItem:
        i = item
        async with self._pool.acquire() as c:
            await c.execute(
                """INSERT INTO memories (tenant_id, memory_id, namespace, kind, key, content, tags, importance,
                     confidence, source, origin, embedding, pinned, sensitivity, created_at, updated_at,
                     last_accessed_at, access_count, expires_at, supersedes, metadata)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12::vector,$13,$14,$15,$16,$17,$18,$19,$20,$21::jsonb)
                   ON CONFLICT (tenant_id, memory_id) DO UPDATE SET namespace=EXCLUDED.namespace,
                     kind=EXCLUDED.kind, key=EXCLUDED.key, content=EXCLUDED.content, tags=EXCLUDED.tags,
                     importance=EXCLUDED.importance, confidence=EXCLUDED.confidence, source=EXCLUDED.source,
                     origin=EXCLUDED.origin, embedding=EXCLUDED.embedding, pinned=EXCLUDED.pinned,
                     sensitivity=EXCLUDED.sensitivity, updated_at=EXCLUDED.updated_at,
                     last_accessed_at=EXCLUDED.last_accessed_at, access_count=EXCLUDED.access_count,
                     expires_at=EXCLUDED.expires_at, supersedes=EXCLUDED.supersedes, metadata=EXCLUDED.metadata""",
                i.tenant_id,
                i.memory_id,
                i.namespace,
                i.kind.value,
                i.key,
                i.content,
                list(i.tags),
                i.importance,
                i.confidence,
                i.source.value,
                i.origin,
                _vec(i.embedding),
                i.pinned,
                list(i.sensitivity),
                i.created_at,
                i.updated_at,
                i.last_accessed_at,
                i.access_count,
                i.expires_at,
                i.supersedes,
                json.dumps(i.metadata),
            )
        return item

    async def get(self, tenant_id: str, memory_id: str) -> MemoryItem | None:
        async with self._pool.acquire() as c:
            r = await c.fetchrow(
                f"SELECT {_COLS} FROM memories WHERE tenant_id=$1 AND memory_id=$2", tenant_id, memory_id
            )
        return _item(r) if r else None

    async def find_by_key(self, tenant_id: str, namespace: str, kind: MemoryKind, key: str) -> MemoryItem | None:
        async with self._pool.acquire() as c:
            r = await c.fetchrow(
                f"""SELECT {_COLS} FROM memories WHERE tenant_id=$1 AND namespace=$2 AND kind=$3 AND key=$4
                    ORDER BY updated_at DESC LIMIT 1""",
                tenant_id,
                namespace,
                kind.value,
                key,
            )
        return _item(r) if r else None

    async def search(self, query: MemoryQuery) -> list[ScoredMemory]:
        params: list[Any] = [query.tenant_id, list(query.namespaces)]
        where = ["tenant_id = $1", "namespace = ANY($2)"]

        def add(sql: str, value: Any) -> None:
            params.append(value)
            where.append(sql.replace("?", f"${len(params)}"))

        if query.kinds:
            add("kind = ANY(?)", [k.value for k in query.kinds])
        if query.key is not None:
            add("key = ?", query.key)
        if query.tags:
            add("tags @> ?", list(query.tags))
        if query.now is not None:
            add("(expires_at IS NULL OR expires_at > ?)", query.now)
        # Hybrid relevance: GREATEST(cosine, normalised full-text rank). Candidate sets are small
        # (one tenant + a few namespaces, via memories_ns_idx), so ranking them exactly is cheap.
        parts: list[str] = []
        if query.embedding is not None:
            params.append(_vec(query.embedding))
            parts.append(f"COALESCE(GREATEST(0, 1 - (embedding <=> ${len(params)}::vector)), 0)")
        words = terms(query.text) if query.text else []
        if words:
            params.append(" | ".join(words))  # [a-z0-9]+ tokens only: safe tsquery
            parts.append(f"ts_rank_cd(tsv, to_tsquery('english', ${len(params)}), 32) * 2")
        if parts:
            rel = parts[0] if len(parts) == 1 else f"LEAST(1, GREATEST({', '.join(parts)}))"
            order = f"{rel} DESC"
        else:
            rel, order = "1.0", "updated_at DESC"
        params.append(query.limit)
        sql = (
            f"SELECT {_COLS}, {rel} AS relevance FROM memories WHERE {' AND '.join(where)} "
            f"ORDER BY {order} LIMIT ${len(params)}"
        )
        async with self._pool.acquire() as c:
            rows = await c.fetch(sql, *params)
        out = [ScoredMemory(item=_item(r), score=float(r["relevance"]), relevance=float(r["relevance"])) for r in rows]
        return [s for s in out if s.score >= query.min_score]

    async def list(
        self, tenant_id: str, namespace: str, *, kinds: Sequence[MemoryKind] = (), limit: int = 100, offset: int = 0
    ) -> list[MemoryItem]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                f"""SELECT {_COLS} FROM memories WHERE tenant_id=$1 AND namespace=$2
                    AND (cardinality($3::text[]) = 0 OR kind = ANY($3)) ORDER BY created_at, memory_id
                    LIMIT $4 OFFSET $5""",
                tenant_id,
                namespace,
                [k.value for k in kinds],
                limit,
                offset,
            )
        return [_item(r) for r in rows]

    async def touch(self, tenant_id: str, memory_ids: Sequence[str], *, at: datetime) -> None:
        if not memory_ids:
            return
        async with self._pool.acquire() as c:
            await c.execute(
                """UPDATE memories SET access_count = access_count + 1, last_accessed_at = $3
                   WHERE tenant_id=$1 AND memory_id = ANY($2)""",
                tenant_id,
                list(memory_ids),
                at,
            )

    async def delete(self, tenant_id: str, memory_ids: Sequence[str]) -> int:
        async with self._pool.acquire() as c:
            return _n(
                await c.execute(
                    "DELETE FROM memories WHERE tenant_id=$1 AND memory_id = ANY($2)", tenant_id, list(memory_ids)
                )
            )

    async def delete_namespace(self, tenant_id: str, namespace: str) -> int:
        async with self._pool.acquire() as c:
            return _n(await c.execute("DELETE FROM memories WHERE tenant_id=$1 AND namespace=$2", tenant_id, namespace))

    async def namespaces(self, tenant_id: str | None = None) -> builtins.list[tuple[str, str]]:
        async with self._pool.acquire() as c:
            rows = await c.fetch(
                "SELECT DISTINCT tenant_id, namespace FROM memories WHERE ($1::text IS NULL OR tenant_id=$1) ORDER BY 1, 2",
                tenant_id,
            )
        return [(r["tenant_id"], r["namespace"]) for r in rows]

    async def purge_expired(self, now: datetime, *, tenant_id: str | None = None) -> int:
        async with self._pool.acquire() as c:
            return _n(
                await c.execute(
                    "DELETE FROM memories WHERE expires_at <= $1 AND ($2::text IS NULL OR tenant_id=$2)", now, tenant_id
                )
            )
