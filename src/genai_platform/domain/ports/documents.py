"""Document registry (what is indexed, at which version/profile) and document parsing ports."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from genai_platform.domain.models.documents import DocumentQuery, DocumentRecord, ParsedDocument, RawDocument


@runtime_checkable
class DocumentRegistryPort(Protocol):
    async def get(self, tenant_id: str, document_id: str) -> DocumentRecord | None: ...

    async def save(self, record: DocumentRecord) -> int:
        """Insert/replace the record and bump the tenant's index generation; return the new generation."""
        ...

    async def mark_deleted(self, tenant_id: str, document_id: str, *, at: datetime) -> int | None:
        """Tombstone (status=deleted, text wiped) + generation bump. None if unknown."""
        ...

    async def purge(self, tenant_id: str, document_id: str) -> bool:
        """Hard-delete the registry row (erasure / retention)."""
        ...

    async def find(self, query: DocumentQuery) -> list[DocumentRecord]: ...

    async def generation(self, tenant_id: str) -> int: ...

    async def tenants(self) -> list[str]: ...


@runtime_checkable
class DocumentParserPort(Protocol):
    @property
    def name(self) -> str:
        """``parser@version``; part of the index profile."""
        ...

    def supports(self, content_type: str | None, filename: str | None) -> bool: ...

    async def parse(self, raw: RawDocument) -> ParsedDocument: ...
