"""Versioned, idempotent ingestion: parse -> guard -> chunk -> embed -> upsert -> register.

* **Idempotent**: chunk ids are content-addressed; re-delivering a job converges to the same
  state, and an unchanged document (same content hash + index profile) is skipped entirely
  (no embedding cost) unless ``force``.
* **Versioned**: the document registry keeps ``version`` (bumped when text/ACL change),
  ``content_hash``, ``index_profile`` and the normalized markdown used for reindexing; every
  change bumps the tenant's *index generation*, which invalidates pre-retrieval caches.
* **Fenced**: ``fence_check`` runs immediately before the first write.
* **Guarded**: the INGEST guardrail stage can quarantine documents carrying prompt-injection
  payloads and redact or flag PII before anything reaches the index.
* **Reindexable**: ``reindex`` rebuilds documents whose index profile (embedding model +
  chunking) differs from the current one, from the stored markdown, without the original file.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Literal

from genai_platform.application.ingestion.chunking import Chunker, FixedChunker, chunk_text
from genai_platform.application.security.guardrails import GuardrailService
from genai_platform.domain.errors import AccessDenied, ConfigurationError, RetryableError
from genai_platform.domain.models.documents import (
    DocumentQuery,
    DocumentRecord,
    DocumentStatus,
    IndexProfile,
    ParsedDocument,
    RawDocument,
    content_hash,
)
from genai_platform.domain.models.rag import Chunk, Document
from genai_platform.domain.models.security import GuardAction, GuardContext, GuardStage
from genai_platform.domain.policies.markdown import parse_markdown
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.documents import DocumentParserPort, DocumentRegistryPort
from genai_platform.domain.ports.lease import LeaseHeartbeat, LeasePort
from genai_platform.domain.ports.llm import EmbeddingPort
from genai_platform.domain.ports.queue import OutboxEvent, OutboxPort
from genai_platform.domain.ports.telemetry import MetricsPort
from genai_platform.domain.ports.vector import LexicalStorePort, VectorStorePort

__all__ = ["IngestConfig", "IngestPipeline", "IngestResult", "ReindexReport", "chunk_id", "chunk_text"]

FenceCheck = Callable[[], Awaitable[None]]


def chunk_id(tenant_id: str, document_id: str, ordinal: int, text: str) -> str:
    return hashlib.sha256(f"{tenant_id}\x1f{document_id}\x1f{ordinal}\x1f{text}".encode()).hexdigest()[:24]


@dataclass(frozen=True)
class IngestConfig:
    chunk_size: int = 800
    chunk_overlap: int = 100
    embed_batch_size: int = 64
    injection_action: Literal["allow", "flag", "quarantine"] = "quarantine"
    pii_action: Literal["allow", "flag", "redact", "block"] = "flag"
    document_ttl_days: int | None = None  # retention default for new documents
    max_document_chars: int = 5_000_000


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    chunks: int
    upserted: int
    version: int = 1
    skipped: bool = False
    status: DocumentStatus = DocumentStatus.ACTIVE
    generation: int | None = None
    sensitivity: tuple[str, ...] = ()


@dataclass
class ReindexReport:
    scanned: int = 0
    reindexed: int = 0
    failed: list[str] = field(default_factory=list)


class ParserRouter:
    """Picks the first parser (in configured priority order) that supports the content type."""

    def __init__(self, parsers: list[DocumentParserPort], *, max_bytes: int = 50_000_000) -> None:
        self._parsers = parsers
        self._max = max_bytes

    def names(self) -> list[str]:
        return [p.name for p in self._parsers]

    async def parse(self, raw: RawDocument) -> ParsedDocument:
        if len(raw.content) > self._max:
            raise ConfigurationError(f"document larger than {self._max} bytes")
        for p in self._parsers:
            if p.supports(raw.content_type, raw.filename):
                return await p.parse(raw)
        raise ConfigurationError(f"no parser for content type {raw.content_type!r} ({raw.filename!r})")


class IngestPipeline:
    def __init__(
        self,
        *,
        embedder: EmbeddingPort,
        vector: VectorStorePort,
        lexical: LexicalStorePort,
        outbox: OutboxPort,
        clock: Clock,
        config: IngestConfig,
        leases: LeasePort | None = None,
        registry: DocumentRegistryPort | None = None,
        chunker: Chunker | None = None,
        parsers: ParserRouter | None = None,
        guardrails: GuardrailService | None = None,
        metrics: MetricsPort | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector = vector
        self._lexical = lexical
        self._outbox = outbox
        self._clock = clock
        self.config = config
        self.registry = registry
        self._leases = leases
        self.chunker: Chunker = chunker or FixedChunker(config.chunk_size, config.chunk_overlap)
        self.parsers = parsers
        self._guardrails = guardrails
        self._metrics = metrics

    @property
    def index_profile(self) -> str:
        return IndexProfile(embedding_model=self._embedder.model_version, chunker=self.chunker.fingerprint).key

    # -- entry points ---------------------------------------------------------------------------

    async def ingest(
        self, doc: Document, *, fence_check: FenceCheck | None = None, force: bool = False
    ) -> IngestResult:
        parsed = ParsedDocument(
            document_id=doc.document_id,
            tenant_id=doc.tenant_id,
            elements=tuple(parse_markdown(doc.text)),
            title=doc.title,
            parser="text",
            acl=doc.acl,
            source=doc.source,
            owner_id=doc.owner_id,
            metadata=dict(doc.metadata),
        )
        return await self.ingest_parsed(parsed, fence_check=fence_check, force=force)

    async def ingest_raw(
        self, raw: RawDocument, *, fence_check: FenceCheck | None = None, force: bool = False
    ) -> IngestResult:
        if self.parsers is None:
            raise ConfigurationError("no document parsers configured")
        parsed = await self.parsers.parse(raw)
        return await self.ingest_parsed(parsed, fence_check=fence_check, force=force)

    @asynccontextmanager
    async def _writer(self, tenant: str, document: str, check: FenceCheck | None) -> AsyncIterator[FenceCheck | None]:
        """Serialize competing API and worker writes to the same tenant document."""
        leases = self._leases
        if leases is None:
            yield check
            return
        resource = "document:" + chunk_id(tenant, document, 0, "")
        lease = await leases.acquire(resource, uuid.uuid4().hex, ttl_seconds=60)
        if lease is None:
            raise RetryableError("document update in progress")
        try:
            async with LeaseHeartbeat(leases, lease, interval_seconds=15, ttl_seconds=60) as heartbeat:

                async def verify() -> None:
                    if check:
                        await check()
                    heartbeat.ensure_held()
                    if not await leases.validate_fence(resource, lease.fencing_token.value):
                        raise RetryableError("document lease superseded")

                yield verify
        finally:
            await leases.release(lease)

    async def ingest_parsed(
        self, parsed: ParsedDocument, *, fence_check: FenceCheck | None = None, force: bool = False
    ) -> IngestResult:
        async with self._writer(parsed.tenant_id, parsed.document_id, fence_check) as check:
            return await self._index(parsed, fence_check=check, force=force)

    async def _index(
        self, parsed: ParsedDocument, *, fence_check: FenceCheck | None = None, force: bool = False
    ) -> IngestResult:
        markdown = parsed.markdown
        if len(markdown) > self.config.max_document_chars:
            raise ConfigurationError(f"document exceeds {self.config.max_document_chars} characters")
        digest = content_hash(markdown, parsed.acl, extra=parsed.title or "")
        profile = self.index_profile
        existing = await self.registry.get(parsed.tenant_id, parsed.document_id) if self.registry else None
        if existing and parsed.owner_id != existing.owner_id:
            raise AccessDenied("document ownership changed before indexing")
        if (
            existing is not None
            and not force
            and existing.status is DocumentStatus.ACTIVE
            and existing.content_hash == digest
            and existing.index_profile == profile
        ):
            self._count("ingest.skipped_unchanged")
            return IngestResult(
                document_id=parsed.document_id,
                chunks=existing.chunk_count,
                upserted=0,
                version=existing.version,
                skipped=True,
            )

        status, sensitivity, parsed = await self._guard(parsed)
        version = 1 if existing is None else existing.version + (0 if existing.content_hash == digest else 1)
        chunks: list[Chunk] = []
        if status is DocumentStatus.ACTIVE:
            chunks = await self._embed(await self._chunks(parsed, profile, version))
        if fence_check is not None:
            await fence_check()
        await self._vector.delete_document(parsed.tenant_id, parsed.document_id)
        await self._lexical.delete_document(parsed.tenant_id, parsed.document_id)
        upserted = 0
        if chunks:
            upserted = await self._vector.upsert(chunks)
            await self._lexical.index(chunks)
        generation = await self._register(parsed, existing, digest, profile, version, len(chunks), status, sensitivity)
        await self._event(
            "document.indexed" if status is DocumentStatus.ACTIVE else "document.quarantined",
            parsed.tenant_id,
            {
                "document_id": parsed.document_id,
                "version": version,
                "chunks": len(chunks),
                "index_profile": profile,
                "generation": generation,
                "embedding_model": self._embedder.model_version,
            },
        )
        self._count("ingest.documents", tags={"status": status.value})
        return IngestResult(
            document_id=parsed.document_id,
            chunks=len(chunks),
            upserted=upserted,
            version=version,
            status=status,
            generation=generation,
            sensitivity=sensitivity,
        )

    async def delete(
        self, tenant_id: str, document_id: str, *, purge: bool = False, fence_check: FenceCheck | None = None
    ) -> bool:
        """Remove a document from every index. ``purge`` also drops the registry row (erasure)."""
        async with self._writer(tenant_id, document_id, fence_check) as check:
            if check:
                await check()
            return await self._remove(tenant_id, document_id, purge)

    async def _remove(self, tenant_id: str, document_id: str, purge: bool) -> bool:
        removed = await self._vector.delete_document(tenant_id, document_id)
        await self._lexical.delete_document(tenant_id, document_id)
        known = False
        if self.registry is not None:
            known = await self.registry.mark_deleted(tenant_id, document_id, at=self._clock.now()) is not None
            if purge:
                await self.registry.purge(tenant_id, document_id)
        await self._event("document.deleted", tenant_id, {"document_id": document_id, "purged": purge})
        return known or removed > 0

    async def reindex(
        self, *, tenant_id: str | None = None, all_documents: bool = False, limit: int = 500
    ) -> ReindexReport:
        """Rebuild stale documents (index profile changed) from the stored normalized markdown."""
        if self.registry is None:
            raise ConfigurationError("reindexing needs a document registry")
        profile = self.index_profile
        report = ReindexReport()
        seen: set[tuple[str, str]] = set()
        offset = 0
        while True:
            batch = await self.registry.find(
                DocumentQuery(
                    tenant_id=tenant_id,
                    status=DocumentStatus.ACTIVE,
                    profile_not=None if all_documents else profile,
                    limit=limit,
                    offset=offset,
                )
            )
            fresh = [r for r in batch if (r.tenant_id, r.document_id) not in seen]
            if not fresh:
                break
            for rec in fresh:
                seen.add((rec.tenant_id, rec.document_id))
                report.scanned += 1
                try:
                    await self.ingest_parsed(self._from_record(rec), force=True)
                    report.reindexed += 1
                except Exception as exc:  # keep going; failures stay stale and are retried next run
                    report.failed.append(f"{rec.tenant_id}/{rec.document_id}: {exc}")
            # Stale mode: rebuilt rows drop out of the result set, failed ones stay -> skip past them.
            offset = offset + limit if all_documents else len(report.failed)
            if len(batch) < limit:
                break
        self._count("ingest.reindexed", float(report.reindexed))
        return report

    # -- helpers --------------------------------------------------------------------------------

    @staticmethod
    def _from_record(rec: DocumentRecord) -> ParsedDocument:
        return ParsedDocument(
            document_id=rec.document_id,
            tenant_id=rec.tenant_id,
            elements=tuple(parse_markdown(rec.text)),
            title=rec.title,
            parser=rec.metadata.get("parser", "registry"),
            acl=rec.acl,
            source=rec.source,
            owner_id=rec.owner_id,
            metadata={k: v for k, v in rec.metadata.items() if k != "parser"},
        )

    async def _guard(self, parsed: ParsedDocument) -> tuple[DocumentStatus, tuple[str, ...], ParsedDocument]:
        if self._guardrails is None:
            return DocumentStatus.ACTIVE, (), parsed
        ctx = GuardContext(tenant_id=parsed.tenant_id, user_id=parsed.owner_id or "ingest", stage=GuardStage.INGEST)
        status = DocumentStatus.ACTIVE
        labels: set[str] = set()
        elements = []
        for el in parsed.elements:
            result = await self._guardrails.check(GuardStage.INGEST, el.text, ctx)
            labels.update(result.categories)
            injected = any(f.family == "injection" and f.severity.rank >= 2 for f in result.findings)
            if injected and self.config.injection_action == "quarantine":
                status = DocumentStatus.QUARANTINED
            pii = any(f.family == "pii" for f in result.findings)
            if pii and self.config.pii_action == "block":
                status = DocumentStatus.QUARANTINED
            if pii and self.config.pii_action == "redact" and result.action is GuardAction.REDACT:
                el = el.model_copy(update={"text": result.text})
            elements.append(el)
        if status is DocumentStatus.QUARANTINED:
            self._count("ingest.quarantined")
        return status, tuple(sorted(labels)), parsed.model_copy(update={"elements": tuple(elements)})

    async def _chunks(self, parsed: ParsedDocument, profile: str, version: int) -> list[Chunk]:
        drafts = await self.chunker.split(parsed)
        out = []
        for i, d in enumerate(drafts):
            if not d.text.strip():
                continue
            meta = {**parsed.metadata, **d.metadata, "index_profile": profile, "doc_version": str(version)}
            if parsed.title:
                meta.setdefault("title", parsed.title)
            out.append(
                Chunk(
                    chunk_id=chunk_id(parsed.tenant_id, parsed.document_id, i, d.text),
                    document_id=parsed.document_id,
                    tenant_id=parsed.tenant_id,
                    text=d.text,
                    ordinal=i,
                    acl=parsed.acl,
                    source=parsed.source,
                    metadata=meta,
                )
            )
        return out

    async def _embed(self, chunks: list[Chunk]) -> list[Chunk]:
        embedded: list[Chunk] = []
        bs = self.config.embed_batch_size
        for i in range(0, len(chunks), bs):
            batch = chunks[i : i + bs]
            vectors = await self._embedder.embed([c.text for c in batch])
            embedded.extend(c.model_copy(update={"embedding": tuple(v)}) for c, v in zip(batch, vectors, strict=True))
        return embedded

    async def _register(
        self,
        parsed: ParsedDocument,
        existing: DocumentRecord | None,
        digest: str,
        profile: str,
        version: int,
        chunk_count: int,
        status: DocumentStatus,
        sensitivity: tuple[str, ...],
    ) -> int | None:
        if self.registry is None:
            return None
        now = self._clock.now()
        ttl = self.config.document_ttl_days
        record = DocumentRecord(
            tenant_id=parsed.tenant_id,
            document_id=parsed.document_id,
            version=version,
            content_hash=digest,
            index_profile=profile,
            chunk_count=chunk_count,
            acl=parsed.acl,
            source=parsed.source,
            owner_id=parsed.owner_id,
            title=parsed.title,
            status=status,
            sensitivity=sensitivity,
            legal_hold=existing.legal_hold if existing else False,
            text=parsed.markdown,
            metadata={**parsed.metadata, "parser": parsed.parser},
            created_at=existing.created_at if existing else now,
            updated_at=now,
            expires_at=(existing.expires_at if existing else None) or (now + timedelta(days=ttl) if ttl else None),
        )
        return await self.registry.save(record)

    async def _event(self, topic: str, tenant_id: str, payload: dict[str, object]) -> None:
        await self._outbox.add(
            OutboxEvent(
                event_id=uuid.uuid4().hex,
                topic=topic,
                payload={"tenant_id": tenant_id, **payload},
                created_at=self._clock.now(),
            )
        )

    def _count(self, name: str, value: float = 1.0, *, tags: dict[str, str] | None = None) -> None:
        if self._metrics is not None:
            self._metrics.increment(name, value, tags=tags)
