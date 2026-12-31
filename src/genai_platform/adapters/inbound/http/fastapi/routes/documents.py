"""Document lifecycle: upload (any parser-supported format), inspect, delete, legal hold."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from genai_platform.adapters.inbound.http.fastapi.dependencies import AdminDep, ContainerDep, PrincipalDep
from genai_platform.domain.errors import AccessDenied, NotFound
from genai_platform.domain.models.documents import DocumentQuery, DocumentRecord, DocumentStatus, RawDocument
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.queue import Job

router = APIRouter(prefix="/v1/documents", tags=["documents"])
_ID = re.compile(r"^[A-Za-z0-9._:\-]{1,256}$")


class DocumentView(BaseModel):
    """Registry metadata only: document text is never returned by the listing API."""

    document_id: str
    version: int
    status: DocumentStatus
    title: str | None
    source: str | None
    owner_id: str | None
    chunk_count: int
    index_profile: str
    sensitivity: list[str]
    legal_hold: bool
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None

    @classmethod
    def of(cls, r: DocumentRecord) -> DocumentView:
        return cls(
            document_id=r.document_id,
            version=r.version,
            status=r.status,
            title=r.title,
            source=r.source,
            owner_id=r.owner_id,
            chunk_count=r.chunk_count,
            index_profile=r.index_profile,
            sensitivity=list(r.sensitivity),
            legal_hold=r.legal_hold,
            created_at=r.created_at,
            updated_at=r.updated_at,
            expires_at=r.expires_at,
        )


def _can_manage(principal: Principal, record: DocumentRecord | None, admin_roles: list[str]) -> bool:
    return principal.has_role(*admin_roles) or (record is not None and record.owner_id == principal.user_id)


@router.post("", status_code=201)
async def upload(
    container: ContainerDep,
    principal: PrincipalDep,
    file: Annotated[UploadFile, File()],
    document_id: Annotated[str | None, Form()] = None,
    acl: Annotated[str, Form(description="comma-separated groups/users allowed to read")] = "",
    source: Annotated[str | None, Form()] = None,
    async_mode: Annotated[bool, Form()] = False,
) -> JSONResponse:
    content = await file.read()
    doc_id = document_id or uuid.uuid4().hex
    if not _ID.match(doc_id):
        raise AccessDenied("invalid document_id")
    existing = await container.ports.documents.get(principal.tenant_id, doc_id)
    if existing is not None and not _can_manage(principal, existing, container.settings.auth.admin_roles):
        raise AccessDenied("document belongs to another user")
    raw = RawDocument(
        document_id=doc_id,
        tenant_id=principal.tenant_id,
        content=content,
        filename=file.filename,
        content_type=file.content_type,
        acl=frozenset(a.strip() for a in acl.split(",") if a.strip()) or frozenset({f"user:{principal.user_id}"}),
        source=source or file.filename,
        owner_id=existing.owner_id if existing else principal.user_id,
    )
    if async_mode:
        payload = raw.model_dump(mode="json", exclude={"content"})
        payload["acl"] = sorted(raw.acl)
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode() + content).hexdigest()[:16]
        payload["content"] = base64.b64encode(content).decode("ascii")
        job = Job(
            job_id=uuid.uuid4().hex,
            kind="ingest.raw",
            tenant_id=principal.tenant_id,
            idempotency_key=f"ingest:{principal.tenant_id}:{doc_id}:{digest}",
            payload={"raw": payload, "encoding": "base64"},
        )
        accepted = await container.ports.queue.enqueue(job)
        return JSONResponse(status_code=202, content={"document_id": doc_id, "job_id": job.job_id, "queued": accepted})
    result = await container.ingest.ingest_raw(raw)
    return JSONResponse(
        status_code=201,
        content={
            "document_id": result.document_id,
            "version": result.version,
            "chunks": result.chunks,
            "status": result.status.value,
            "skipped": result.skipped,
            "sensitivity": list(result.sensitivity),
        },
    )


@router.get("")
async def list_documents(
    container: ContainerDep, principal: PrincipalDep, mine: bool = True, limit: int = 100, offset: int = 0
) -> list[DocumentView]:
    is_admin = principal.has_role(*container.settings.auth.admin_roles)
    if not mine and not is_admin:
        raise AccessDenied("admin role required to list all documents")
    records = await container.ports.documents.find(
        DocumentQuery(
            tenant_id=principal.tenant_id,
            owner_id=principal.user_id if mine else None,
            status=None,
            limit=min(limit, 500),
            offset=offset,
        )
    )
    return [DocumentView.of(r) for r in records if r.status is not DocumentStatus.DELETED]


@router.get("/{document_id}")
async def get_document(document_id: str, container: ContainerDep, principal: PrincipalDep) -> DocumentView:
    record = await container.ports.documents.get(principal.tenant_id, document_id)
    if record is None or not _can_manage(principal, record, container.settings.auth.admin_roles):
        raise NotFound("document not found")  # 404 (not 403): do not confirm existence
    return DocumentView.of(record)


@router.delete("/{document_id}")
async def delete_document(
    document_id: str, container: ContainerDep, principal: PrincipalDep, purge: bool = False
) -> dict[str, Any]:
    record = await container.ports.documents.get(principal.tenant_id, document_id)
    if record is None or not _can_manage(principal, record, container.settings.auth.admin_roles):
        raise NotFound("document not found")
    removed = await container.compliance.delete_document(
        principal.tenant_id, document_id, actor=principal.user_id, purge=purge
    )
    return {"document_id": document_id, "deleted": removed, "purged": purge}


class HoldBody(BaseModel):
    hold: bool


@router.put("/{document_id}/legal-hold")
async def legal_hold(document_id: str, body: HoldBody, container: ContainerDep, principal: AdminDep) -> dict[str, Any]:
    await container.compliance.set_legal_hold(principal.tenant_id, document_id, hold=body.hold, actor=principal.user_id)
    return {"document_id": document_id, "legal_hold": body.hold}
