"""Ingestion-side document models: raw uploads, parsed structure, registry records, index profiles.

The **index profile** fingerprints everything that changes how a document becomes vectors
(parser, chunking strategy + parameters, embedding model). Chunks carry it; when it changes the
document is *stale* and the reindexer re-embeds it. The per-tenant **index generation** is a
monotonic counter bumped on every document add/change/delete/ACL change; anything cached
"before retrieval" (semantic cache) is scoped by it, so a document change invalidates it.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DocElementKind(StrEnum):
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    CAPTION = "caption"
    OTHER = "other"


class DocElement(BaseModel):
    """One structural block produced by a parser (heading, paragraph, table, ...)."""

    model_config = ConfigDict(frozen=True)

    kind: DocElementKind
    text: str
    level: int = 0  # heading depth (1 = top level)
    page: int | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class RawDocument(BaseModel):
    """Bytes as uploaded; parsed by a ``DocumentParserPort`` (docling, pdf, html, markdown...)."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    tenant_id: str
    content: bytes
    filename: str | None = None
    content_type: str | None = None
    acl: frozenset[str] = frozenset()
    source: str | None = None
    owner_id: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    tenant_id: str
    elements: tuple[DocElement, ...]
    title: str | None = None
    parser: str = "plain"  # name@version: part of the index profile
    acl: frozenset[str] = frozenset()
    source: str | None = None
    owner_id: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(e.text for e in self.elements if e.text.strip())

    @property
    def markdown(self) -> str:
        """Normalized, structure-preserving rendering (stored in the registry, used for reindexing)."""
        out: list[str] = []
        page: int | None = None
        for e in self.elements:
            if not e.text.strip():
                continue
            if e.page is not None and e.page != page:
                page = e.page
                out.append(f"<!-- page: {page} -->")
            if e.kind in (DocElementKind.TITLE, DocElementKind.HEADING):
                out.append("#" * max(1, min(e.level or 1, 6)) + " " + e.text.strip())
            elif e.kind is DocElementKind.LIST_ITEM:
                out.append("- " + e.text.strip())
            elif e.kind is DocElementKind.CODE:
                out.append("```\n" + e.text.rstrip() + "\n```")
            else:
                out.append(e.text.strip())
        return "\n\n".join(out)


class IndexProfile(BaseModel):
    """Reindexing works from the stored normalized markdown, so the parser is not part of it."""

    model_config = ConfigDict(frozen=True)

    embedding_model: str
    chunker: str  # strategy + parameters fingerprint

    @property
    def key(self) -> str:
        raw = f"{self.embedding_model}|{self.chunker}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


class DocumentStatus(StrEnum):
    ACTIVE = "active"
    QUARANTINED = "quarantined"  # flagged by ingest guardrails; not searchable
    DELETED = "deleted"


class DocumentRecord(BaseModel):
    """Source of truth for what is indexed. ``text`` is the normalized source used for reindexing."""

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    document_id: str
    version: int = 1
    content_hash: str
    index_profile: str
    chunk_count: int = 0
    acl: frozenset[str] = frozenset()
    source: str | None = None
    owner_id: str | None = None
    title: str | None = None
    status: DocumentStatus = DocumentStatus.ACTIVE
    sensitivity: tuple[str, ...] = ()  # e.g. ("pii:email", "injection_suspect")
    legal_hold: bool = False
    text: str = ""
    metadata: dict[str, str] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None


class DocumentQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str | None = None
    owner_id: str | None = None
    status: DocumentStatus | None = DocumentStatus.ACTIVE
    profile_not: str | None = None  # stale: indexed with a different profile
    expires_before: datetime | None = None
    updated_before: datetime | None = None
    limit: int = 500
    offset: int = 0


def content_hash(text: str, acl: frozenset[str], extra: str = "") -> str:
    """Hash of everything that changes what a reader may see: text and ACL."""
    material = text + "\x1e" + "|".join(sorted(acl)) + "\x1e" + extra
    return hashlib.sha256(material.encode()).hexdigest()
