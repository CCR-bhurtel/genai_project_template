"""Document ingestion: inline for small docs, queued for workers otherwise."""

from __future__ import annotations

import hashlib
import uuid

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, PrincipalDep
from genai_platform.domain.models.rag import Document
from genai_platform.domain.ports.queue import Job

router = APIRouter(prefix="/v1", tags=["ingest"])


class IngestBody(BaseModel):
    document_id: str = Field(min_length=1, max_length=256)
    text: str = Field(min_length=1)
    acl: list[str] = Field(default_factory=list)
    source: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    async_mode: bool = False


@router.post("/ingest")
async def ingest(body: IngestBody, container: ContainerDep, principal: PrincipalDep) -> JSONResponse:
    doc = Document(
        document_id=body.document_id,
        tenant_id=principal.tenant_id,
        text=body.text,
        acl=frozenset(body.acl),
        source=body.source,
        metadata=body.metadata,
    )
    if body.async_mode:
        job = Job(
            job_id=uuid.uuid4().hex,
            kind="ingest",
            tenant_id=principal.tenant_id,
            idempotency_key=f"ingest:{principal.tenant_id}:{body.document_id}:{hashlib.sha256(body.text.encode()).hexdigest()[:16]}",
            payload={"document": doc.model_dump(mode="json")},
        )
        accepted = await container.ports.queue.enqueue(job)
        return JSONResponse(status_code=202, content={"job_id": job.job_id, "queued": accepted})
    result = await container.ingest.ingest(doc)
    return JSONResponse(content={"document_id": result.document_id, "chunks": result.chunks})
