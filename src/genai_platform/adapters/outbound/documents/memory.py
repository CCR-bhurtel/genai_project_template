"""In-memory document registry with per-tenant index generations."""

from __future__ import annotations

from datetime import datetime

from genai_platform.domain.models.documents import DocumentQuery, DocumentRecord, DocumentStatus


def matches(r: DocumentRecord, q: DocumentQuery) -> bool:
    return (
        (q.tenant_id is None or r.tenant_id == q.tenant_id)
        and (q.owner_id is None or r.owner_id == q.owner_id)
        and (q.status is None or r.status is q.status)
        and (q.profile_not is None or r.index_profile != q.profile_not)
        and (q.expires_before is None or (r.expires_at is not None and r.expires_at <= q.expires_before))
        and (q.updated_before is None or r.updated_at <= q.updated_before)
    )


class InMemoryDocumentRegistry:
    def __init__(self) -> None:
        self._docs: dict[tuple[str, str], DocumentRecord] = {}
        self._gen: dict[str, int] = {}

    def _bump(self, tenant_id: str) -> int:
        self._gen[tenant_id] = self._gen.get(tenant_id, 0) + 1
        return self._gen[tenant_id]

    async def get(self, tenant_id: str, document_id: str) -> DocumentRecord | None:
        return self._docs.get((tenant_id, document_id))

    async def save(self, record: DocumentRecord) -> int:
        self._docs[(record.tenant_id, record.document_id)] = record
        return self._bump(record.tenant_id)

    async def mark_deleted(self, tenant_id: str, document_id: str, *, at: datetime) -> int | None:
        rec = self._docs.get((tenant_id, document_id))
        if rec is None:
            return None
        self._docs[(tenant_id, document_id)] = rec.model_copy(
            update={"status": DocumentStatus.DELETED, "text": "", "updated_at": at, "chunk_count": 0}
        )
        return self._bump(tenant_id)

    async def purge(self, tenant_id: str, document_id: str) -> bool:
        return self._docs.pop((tenant_id, document_id), None) is not None

    async def find(self, query: DocumentQuery) -> list[DocumentRecord]:
        rows = sorted((r for r in self._docs.values() if matches(r, query)), key=lambda r: (r.tenant_id, r.document_id))
        return rows[query.offset : query.offset + query.limit]

    async def generation(self, tenant_id: str) -> int:
        return self._gen.get(tenant_id, 0)

    async def tenants(self) -> list[str]:
        return sorted({t for t, _ in self._docs})
