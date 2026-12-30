"""Operations API (admin role): prompts, reindexing, retention, audit, tools, tenants."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import AdminDep, ContainerDep
from genai_platform.domain.errors import AccessDenied
from genai_platform.domain.models.prompts import PRODUCTION, PromptDraft, PromptLabel, PromptTemplate

router = APIRouter(prefix="/v1/admin", tags=["admin"])


# --- prompts ---------------------------------------------------------------------------------


class PromptBody(BaseModel):
    template: str = Field(min_length=1, max_length=100_000)
    description: str = ""
    model_tier: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, gt=0)
    changelog: str = ""
    labels: list[str] = Field(default_factory=list)  # e.g. ["canary"]; omit to publish unlabelled
    tenant_scoped: bool = False  # true = override only for the caller's tenant


class LabelBody(BaseModel):
    version: int = Field(gt=0)
    label: str = PRODUCTION
    tenant_scoped: bool = False


class RenderBody(BaseModel):
    variables: dict[str, str] = Field(default_factory=dict)
    label: str = PRODUCTION


@router.get("/prompts")
async def prompt_names(container: ContainerDep, principal: AdminDep) -> dict[str, list[str]]:
    store = container.ports.prompt_store
    return {"global": await store.names(), "tenant": await store.names(tenant_id=principal.tenant_id)}


@router.get("/prompts/{name}")
async def prompt_versions(
    name: str, container: ContainerDep, principal: AdminDep, tenant_scoped: bool = False
) -> dict[str, Any]:
    tenant = principal.tenant_id if tenant_scoped else None
    store = container.ports.prompt_store
    return {
        "versions": [t.model_dump(mode="json") for t in await store.versions(name, tenant_id=tenant)],
        "labels": [lab.model_dump(mode="json") for lab in await store.labels(name, tenant_id=tenant)],
    }


@router.post("/prompts/{name}", status_code=201)
async def publish_prompt(name: str, body: PromptBody, container: ContainerDep, principal: AdminDep) -> PromptTemplate:
    draft = PromptDraft(
        name=name,
        template=body.template,
        description=body.description,
        tenant_id=principal.tenant_id if body.tenant_scoped else None,
        model_tier=body.model_tier,
        temperature=body.temperature,
        max_output_tokens=body.max_output_tokens,
        changelog=body.changelog,
        created_by=principal.user_id,
    )
    return await container.prompts.publish(draft, labels=body.labels)


@router.post("/prompts/{name}/promote")
async def promote_prompt(name: str, body: LabelBody, container: ContainerDep, principal: AdminDep) -> PromptLabel:
    return await container.prompts.promote(
        name,
        body.version,
        body.label,
        actor=principal.user_id,
        tenant_id=principal.tenant_id if body.tenant_scoped else None,
    )


@router.post("/prompts/{name}/rollback")
async def rollback_prompt(
    name: str, container: ContainerDep, principal: AdminDep, label: str = PRODUCTION, tenant_scoped: bool = False
) -> PromptLabel:
    return await container.prompts.rollback(
        name, label, actor=principal.user_id, tenant_id=principal.tenant_id if tenant_scoped else None
    )


@router.post("/prompts/{name}/render")
async def render_prompt(name: str, body: RenderBody, container: ContainerDep, principal: AdminDep) -> dict[str, str]:
    rendered = await container.prompts.render(name, body.variables, tenant_id=principal.tenant_id, label=body.label)
    return {"ref": rendered.ref, "text": rendered.text}


# --- indexing --------------------------------------------------------------------------------


@router.post("/reindex")
async def reindex(
    container: ContainerDep, principal: AdminDep, all_documents: bool = False, all_tenants: bool = False
) -> dict[str, Any]:
    """Rebuild documents indexed under an old profile (embedding model / chunking changed)."""
    if all_tenants and "platform_admin" not in principal.roles:
        raise AccessDenied("platform_admin role required for all tenants")
    report = await container.ingest.reindex(
        tenant_id=None if all_tenants else principal.tenant_id, all_documents=all_documents
    )
    return {
        "scanned": report.scanned,
        "reindexed": report.reindexed,
        "failed": report.failed,
        "index_profile": container.ingest.index_profile,
    }


@router.get("/index")
async def index_status(container: ContainerDep, principal: AdminDep) -> dict[str, Any]:
    from genai_platform.domain.models.documents import DocumentQuery

    profile = container.ingest.index_profile
    stale = await container.ports.documents.find(
        DocumentQuery(tenant_id=principal.tenant_id, profile_not=profile, limit=1000)
    )
    return {
        "index_profile": profile,
        "chunking": container.settings.rag.chunking.strategy,
        "parsers": container.parsers.names(),
        "generation": await container.ports.documents.generation(principal.tenant_id),
        "stale_documents": len(stale),
    }


# --- governance ------------------------------------------------------------------------------


@router.post("/retention/run")
async def run_retention(container: ContainerDep, principal: AdminDep) -> dict[str, Any]:
    if "platform_admin" not in principal.roles:
        raise AccessDenied("platform_admin role required")
    report = await container.compliance.sweep()
    return report.model_dump(mode="json")


@router.get("/audit")
async def audit_events(
    container: ContainerDep,
    principal: AdminDep,
    since: datetime | None = None,
    actor: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    store = container.ports.audit
    query = getattr(store, "query", None)
    if query is None:
        raise AccessDenied("audit adapter is not queryable (use adapters.audit=postgres|memory_store)")
    rows: list[dict[str, Any]] = await query(principal.tenant_id, since=since, actor=actor, limit=min(limit, 2000))
    return [{**r, "created_at": r["created_at"].isoformat()} for r in rows]


@router.get("/audit/verify")
async def audit_verify(container: ContainerDep, principal: AdminDep) -> dict[str, bool]:
    verify = getattr(container.ports.audit, "verify_chain", None)
    if verify is None:
        raise AccessDenied("audit adapter has no hash chain")
    return {"intact": bool(await verify(principal.tenant_id))}


@router.get("/tools")
async def tools(container: ContainerDep, principal: AdminDep) -> list[dict[str, Any]]:
    return [container.tools.policy(name).model_dump(mode="json") for name in container.tools.names()]


@router.get("/guardrails")
async def guardrails(container: ContainerDep, principal: AdminDep) -> dict[str, Any]:
    g = container.guardrails
    return {
        "enabled": g.config.enabled,
        "fail_closed": g.config.fail_closed,
        "stages": {
            stage.value: {"detectors": list(p.detectors), "actions": {k: v.value for k, v in p.actions.items()}}
            for stage, p in g.config.stages.items()
        },
    }


@router.delete("/tenants/{tenant_id}")
async def offboard(tenant_id: str, container: ContainerDep, principal: AdminDep, confirm: str = "") -> dict[str, int]:
    """Irreversible. Requires ``platform_admin`` and ``?confirm=<tenant_id>``."""
    if "platform_admin" not in principal.roles:
        raise AccessDenied("platform_admin role required")
    if confirm != tenant_id:
        raise AccessDenied("pass ?confirm=<tenant_id> to offboard")
    return await container.compliance.offboard_tenant(tenant_id, actor=principal.user_id)
