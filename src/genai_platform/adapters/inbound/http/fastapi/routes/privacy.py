"""Data-subject rights (GDPR art. 15/17 style): export and erasure. Privacy-officer only."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, PrincipalDep, PrivacyOfficerDep
from genai_platform.domain.models.compliance import ErasureReport, SubjectExport

router = APIRouter(prefix="/v1/privacy", tags=["privacy"])


@router.get("/subjects/{subject_id}/export")
async def export_subject(subject_id: str, container: ContainerDep, principal: PrivacyOfficerDep) -> SubjectExport:
    return await container.compliance.export_subject(principal.tenant_id, subject_id, actor=principal.user_id)


@router.delete("/subjects/{subject_id}")
async def erase_subject(subject_id: str, container: ContainerDep, principal: PrivacyOfficerDep) -> ErasureReport:
    return await container.compliance.erase_subject(principal.tenant_id, subject_id, actor=principal.user_id)


@router.get("/me/export")
async def export_me(container: ContainerDep, principal: PrincipalDep) -> SubjectExport:
    """Self-service access request."""
    return await container.compliance.export_subject(principal.tenant_id, principal.user_id, actor=principal.user_id)


@router.get("/retention")
async def retention_policy(container: ContainerDep, principal: PrincipalDep) -> dict[str, Any]:
    policy = container.compliance.policy
    return {dc.value: policy.for_tenant(principal.tenant_id, dc) for dc in policy.days}
