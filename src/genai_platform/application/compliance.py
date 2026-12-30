"""Retention enforcement and data-subject rights (GDPR art. 15/17, CCPA): export, erasure,
tenant offboarding. Every action writes an audit record containing counts and ids, never data.

Legal hold (tenant-level ``TenantPolicy.legal_hold`` or per-document ``legal_hold``) suspends
both retention purges and erasure, as litigation-hold obligations require.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from genai_platform.application.memory.manager import MemoryManager
from genai_platform.application.tenancy import TenantDirectory
from genai_platform.application.use_cases.ingest_pipeline import IngestPipeline
from genai_platform.domain.errors import Conflict, NotFound
from genai_platform.domain.models.compliance import DataClass, ErasureReport, RetentionReport, SubjectExport
from genai_platform.domain.models.documents import DocumentQuery, DocumentStatus
from genai_platform.domain.models.tools import ApprovalStatus
from genai_platform.domain.ports.approvals import ApprovalStorePort
from genai_platform.domain.ports.cache import ExactCachePort, SemanticCachePort
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.documents import DocumentRegistryPort
from genai_platform.domain.ports.feedback import FeedbackStorePort
from genai_platform.domain.ports.memory import EpisodicMemoryPort
from genai_platform.domain.ports.telemetry import AuditLogPort, AuditStorePort, MetricsPort


@dataclass(frozen=True)
class RetentionPolicy:
    """Days to keep each data class; ``None`` = keep until explicitly deleted."""

    days: Mapping[DataClass, int | None] = field(default_factory=dict)
    tenant_overrides: Mapping[str, Mapping[DataClass, int | None]] = field(default_factory=dict)

    def for_tenant(self, tenant_id: str, data_class: DataClass) -> int | None:
        override = self.tenant_overrides.get(tenant_id, {})
        if data_class in override:
            return override[data_class]
        return self.days.get(data_class)


def subject_hash(tenant_id: str, subject_id: str) -> str:
    """Pseudonymous reference for audit records of erased subjects."""
    return hashlib.sha256(f"{tenant_id}\x1f{subject_id}".encode()).hexdigest()[:16]


class ComplianceService:
    def __init__(
        self,
        *,
        clock: Clock,
        tenants: TenantDirectory,
        policy: RetentionPolicy,
        documents: DocumentRegistryPort,
        ingest: IngestPipeline,
        feedback: FeedbackStorePort,
        approvals: ApprovalStorePort,
        episodic: EpisodicMemoryPort,
        exact_cache: ExactCachePort,
        semantic_cache: SemanticCachePort,
        audit: AuditLogPort,
        metrics: MetricsPort,
        memory: MemoryManager | None = None,
    ) -> None:
        self._memory = memory
        self._clock = clock
        self._tenants = tenants
        self.policy = policy
        self._documents = documents
        self._ingest = ingest
        self._feedback = feedback
        self._approvals = approvals
        self._episodic = episodic
        self._exact = exact_cache
        self._semantic = semantic_cache
        self._audit = audit
        self._metrics = metrics

    def _on_hold(self, tenant_id: str) -> bool:
        try:
            return self._tenants.get(tenant_id).legal_hold
        except Exception:
            return False

    # -- retention --------------------------------------------------------------------------------

    async def sweep(self) -> RetentionReport:
        now = self._clock.now()
        purged: dict[str, int] = {}
        held = 0
        tenant_ids = sorted(set(await self._documents.tenants()) | set(self._tenants.known()))
        for tenant in tenant_ids:
            if self._on_hold(tenant):
                held += 1
                continue

            def cutoff(dc: DataClass, t: str = tenant) -> Any:
                days = self.policy.for_tenant(t, dc)
                return None if days is None else now - timedelta(days=days)

            n = 0
            doc_cut = cutoff(DataClass.DOCUMENTS)
            queries = [DocumentQuery(tenant_id=tenant, status=None, expires_before=now)]
            if doc_cut is not None:
                queries.append(DocumentQuery(tenant_id=tenant, status=None, updated_before=doc_cut))
            for q in queries:
                for rec in await self._documents.find(q):
                    if rec.legal_hold:
                        held += 1
                        continue
                    await self._ingest.delete(tenant, rec.document_id, purge=True)
                    n += 1
            purged[DataClass.DOCUMENTS.value] = purged.get(DataClass.DOCUMENTS.value, 0) + n
            if (c := cutoff(DataClass.FEEDBACK)) is not None:
                counts = await self._feedback.purge_before(c, tenant_id=tenant)
                for k, v in counts.items():
                    purged[k] = purged.get(k, 0) + v
            if (c := cutoff(DataClass.APPROVALS)) is not None:
                purged["approvals"] = purged.get("approvals", 0) + await self._approvals.purge_before(
                    c, tenant_id=tenant
                )
            if (c := cutoff(DataClass.EPISODIC)) is not None:
                purged["episodic"] = purged.get("episodic", 0) + await self._episodic.purge_before(c, tenant_id=tenant)
            if (c := cutoff(DataClass.AUDIT)) is not None and isinstance(self._audit, AuditStorePort):
                purged["audit"] = purged.get("audit", 0) + await self._audit.purge_before(c, tenant_id=tenant)
        for k, v in purged.items():
            if v:
                self._metrics.increment("retention.purged", float(v), tags={"data_class": k})
        report = RetentionReport(run_at=now, purged=purged, skipped_legal_hold=held)
        await self._audit.write("retention.sweep", tenant_id="_platform", data=report.model_dump(mode="json"))
        return report

    # -- data subject rights ----------------------------------------------------------------------

    async def export_subject(self, tenant_id: str, subject_id: str, *, actor: str) -> SubjectExport:
        feedback = await self._feedback.list(tenant_id, user_id=subject_id, limit=10_000)
        approvals = [
            a for a in await self._approvals.list(tenant_id, status=None, limit=10_000) if a.requested_by == subject_id
        ]
        docs = await self._documents.find(
            DocumentQuery(tenant_id=tenant_id, owner_id=subject_id, status=None, limit=10_000)
        )
        episodes = await self._episodic.recall(tenant_id, subject_id, limit=10_000)
        audit: list[dict[str, Any]] = []
        if isinstance(self._audit, AuditStorePort):
            audit = await self._audit.query(tenant_id, actor=subject_id, limit=10_000)
        export = SubjectExport(
            tenant_id=tenant_id,
            subject_id=subject_id,
            generated_at=self._clock.now(),
            data={
                "feedback": [f.model_dump(mode="json") for f in feedback],
                "approval_requests": [a.model_dump(mode="json") for a in approvals],
                "documents": [d.model_dump(mode="json", exclude={"text"}) for d in docs],
                "episodic_memory": [e.model_dump(mode="json") for e in episodes],
                "memories": [
                    m.model_dump(mode="json")
                    for m in (await self._memory.export_user(tenant_id, subject_id) if self._memory else [])
                ],
                "audit_events": audit,
            },
        )
        await self._audit.write(
            "privacy.export",
            tenant_id=tenant_id,
            data={
                "subject": subject_hash(tenant_id, subject_id),
                "actor": actor,
                "records": sum(map(len, export.data.values())),
            },
        )
        return export

    async def erase_subject(self, tenant_id: str, subject_id: str, *, actor: str) -> ErasureReport:
        if self._on_hold(tenant_id):
            raise Conflict("tenant is under legal hold; erasure suspended")
        counts: dict[str, int] = {}
        counts["feedback_and_responses"] = await self._feedback.delete_user(tenant_id, subject_id)
        counts["approvals"] = await self._approvals.delete_user(tenant_id, subject_id)
        counts["episodic_memory"] = await self._episodic.forget_subject(tenant_id, subject_id)
        if self._memory is not None:
            counts["memories"] = await self._memory.forgetting.forget_user(tenant_id, subject_id, actor=actor)
        docs = await self._documents.find(
            DocumentQuery(tenant_id=tenant_id, owner_id=subject_id, status=None, limit=100_000)
        )
        held = [d for d in docs if d.legal_hold]
        for d in docs:
            if not d.legal_hold:
                await self._ingest.delete(tenant_id, d.document_id, purge=True)
        counts["documents"] = len(docs) - len(held)
        counts["documents_on_hold"] = len(held)
        # Cached answers may quote the subject's data: drop the tenant's caches entirely.
        counts["cache_entries"] = await self._exact.purge_tenant(tenant_id) + await self._semantic.purge_tenant(
            tenant_id
        )
        report = ErasureReport(
            request_id=uuid.uuid4().hex,
            tenant_id=tenant_id,
            subject_id=subject_hash(tenant_id, subject_id),
            counts=counts,
            completed_at=self._clock.now(),
        )
        await self._audit.write(
            "privacy.erasure", tenant_id=tenant_id, data={**report.model_dump(mode="json"), "actor": actor}
        )
        self._metrics.increment("privacy.erasures", tags={"tenant": tenant_id})
        return report

    async def offboard_tenant(self, tenant_id: str, *, actor: str) -> dict[str, int]:
        if self._on_hold(tenant_id):
            raise Conflict("tenant is under legal hold; offboarding suspended")
        counts = {"documents": 0, "documents_on_hold": 0}
        while True:
            # Held documents stay (and are skipped via the offset), everything else is purged.
            batch = await self._documents.find(
                DocumentQuery(tenant_id=tenant_id, status=None, limit=500, offset=counts["documents_on_hold"])
            )
            if not batch:
                break
            for d in batch:
                if d.legal_hold:
                    counts["documents_on_hold"] += 1
                    continue
                await self._ingest.delete(tenant_id, d.document_id, purge=True)
                counts["documents"] += 1
        far_future = self._clock.now() + timedelta(days=365 * 100)
        for k, v in (await self._feedback.purge_before(far_future, tenant_id=tenant_id)).items():
            counts[k] = v
        counts["approvals"] = await self._approvals.purge_before(far_future, tenant_id=tenant_id)
        counts["episodic"] = await self._episodic.purge_before(far_future, tenant_id=tenant_id)
        counts["cache_entries"] = await self._exact.purge_tenant(tenant_id) + await self._semantic.purge_tenant(
            tenant_id
        )
        await self._audit.write("tenant.offboarded", tenant_id=tenant_id, data={"actor": actor, "counts": counts})
        return counts

    # -- documents --------------------------------------------------------------------------------

    async def delete_document(self, tenant_id: str, document_id: str, *, actor: str, purge: bool = False) -> bool:
        """User/admin deletion that honours legal hold (tenant or document level)."""
        if self._on_hold(tenant_id):
            raise Conflict("tenant is under legal hold; deletion suspended")
        record = await self._documents.get(tenant_id, document_id)
        if record is not None and record.legal_hold:
            raise Conflict("document is under legal hold")
        removed = await self._ingest.delete(tenant_id, document_id, purge=purge)
        if removed:
            await self._audit.write(
                "document.deleted",
                tenant_id=tenant_id,
                data={"document_id": document_id, "actor": actor, "purge": purge},
            )
        return removed

    async def set_legal_hold(self, tenant_id: str, document_id: str, *, hold: bool, actor: str) -> None:
        record = await self._documents.get(tenant_id, document_id)
        if record is None:
            raise NotFound("document not found")
        await self._documents.save(record.model_copy(update={"legal_hold": hold, "updated_at": self._clock.now()}))
        await self._audit.write(
            "document.legal_hold", tenant_id=tenant_id, data={"document_id": document_id, "hold": hold, "actor": actor}
        )

    async def pending_approvals(self, tenant_id: str) -> int:
        return len(await self._approvals.list(tenant_id, status=ApprovalStatus.PENDING, limit=10_000))


__all__ = ["ComplianceService", "DocumentStatus", "RetentionPolicy", "subject_hash"]
