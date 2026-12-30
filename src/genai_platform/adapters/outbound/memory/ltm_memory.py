"""In-memory long-term memory store (dev/tests; same semantics as ``PostgresLongTermMemory``)."""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from datetime import datetime

from genai_platform.adapters.outbound._text import cosine, terms
from genai_platform.domain.models.memory import MemoryItem, MemoryKind, MemoryQuery, ScoredMemory


def keyword_relevance(query: str, content: str) -> float:
    q = set(terms(query))
    if not q:
        return 0.0
    return len(q & set(terms(content))) / len(q)


class InMemoryLongTermMemory:
    def __init__(self) -> None:
        self._items: dict[tuple[str, str], MemoryItem] = {}

    async def put(self, item: MemoryItem) -> MemoryItem:
        self._items[(item.tenant_id, item.memory_id)] = item
        return item

    async def get(self, tenant_id: str, memory_id: str) -> MemoryItem | None:
        return self._items.get((tenant_id, memory_id))

    async def find_by_key(self, tenant_id: str, namespace: str, kind: MemoryKind, key: str) -> MemoryItem | None:
        matches = [
            i
            for i in self._items.values()
            if i.tenant_id == tenant_id and i.namespace == namespace and i.kind is kind and i.key == key
        ]
        return max(matches, key=lambda i: i.updated_at) if matches else None

    async def search(self, query: MemoryQuery) -> list[ScoredMemory]:
        out: list[ScoredMemory] = []
        for i in self._items.values():
            if i.tenant_id != query.tenant_id or i.namespace not in query.namespaces:
                continue
            if query.kinds and i.kind not in query.kinds:
                continue
            if query.key is not None and i.key != query.key:
                continue
            if query.tags and not set(query.tags) <= set(i.tags):
                continue
            if query.now is not None and i.expires_at is not None and i.expires_at <= query.now:
                continue
            # Hybrid relevance: semantic similarity or exact-term overlap, whichever is stronger.
            rel = 0.0
            if query.embedding is not None and i.embedding is not None:
                rel = max(0.0, cosine(query.embedding, i.embedding))
            if query.text:
                rel = max(rel, keyword_relevance(query.text, f"{i.key or ''} {i.content} {' '.join(i.tags)}"))
            if query.embedding is None and not query.text:
                rel = 1.0
            if rel >= query.min_score:
                out.append(ScoredMemory(item=i, score=rel, relevance=rel))
        out.sort(key=lambda s: (-s.score, s.item.memory_id))
        return out[: query.limit]

    async def list(
        self, tenant_id: str, namespace: str, *, kinds: Sequence[MemoryKind] = (), limit: int = 100, offset: int = 0
    ) -> list[MemoryItem]:
        items = sorted(
            (
                i
                for i in self._items.values()
                if i.tenant_id == tenant_id and i.namespace == namespace and (not kinds or i.kind in kinds)
            ),
            key=lambda i: (i.created_at, i.memory_id),
        )
        return items[offset : offset + limit]

    async def touch(self, tenant_id: str, memory_ids: Sequence[str], *, at: datetime) -> None:
        for mid in memory_ids:
            item = self._items.get((tenant_id, mid))
            if item is not None:
                self._items[(tenant_id, mid)] = item.model_copy(
                    update={"access_count": item.access_count + 1, "last_accessed_at": at}
                )

    async def delete(self, tenant_id: str, memory_ids: Sequence[str]) -> int:
        n = 0
        for mid in memory_ids:
            n += self._items.pop((tenant_id, mid), None) is not None
        return n

    async def delete_namespace(self, tenant_id: str, namespace: str) -> int:
        doomed = [k for k, i in self._items.items() if i.tenant_id == tenant_id and i.namespace == namespace]
        for k in doomed:
            del self._items[k]
        return len(doomed)

    async def namespaces(self, tenant_id: str | None = None) -> builtins.list[tuple[str, str]]:
        return sorted({(i.tenant_id, i.namespace) for i in self._items.values() if tenant_id in (None, i.tenant_id)})

    async def purge_expired(self, now: datetime, *, tenant_id: str | None = None) -> int:
        doomed = [
            k
            for k, i in self._items.items()
            if i.expires_at is not None and i.expires_at <= now and tenant_id in (None, i.tenant_id)
        ]
        for k in doomed:
            del self._items[k]
        return len(doomed)
