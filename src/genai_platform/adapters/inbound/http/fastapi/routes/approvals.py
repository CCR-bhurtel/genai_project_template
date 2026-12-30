"""Human-in-the-loop approvals for gated tool calls."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, PrincipalDep
from genai_platform.domain.errors import NotFound
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.models.tools import ApprovalRequest

router = APIRouter(prefix="/v1/approvals", tags=["approvals"])


class Decision(BaseModel):
    approve: bool
    reason: str = Field(default="", max_length=2_000)


@router.get("")
async def list_pending(container: ContainerDep, principal: PrincipalDep, limit: int = 100) -> list[ApprovalRequest]:
    """Requests the caller may decide, plus their own requests."""
    pending = await container.approvals.list_pending(principal, limit=min(limit, 500))
    return [a for a in pending if _visible(container, principal, a)]


@router.get("/{approval_id}")
async def get(approval_id: str, container: ContainerDep, principal: PrincipalDep) -> ApprovalRequest:
    req = await container.approvals.get(principal, approval_id)
    if not _visible(container, principal, req):
        raise NotFound("approval not found")
    return req


def _visible(container: Any, principal: Principal, req: ApprovalRequest) -> bool:
    if req.requested_by == principal.user_id:
        return True
    return bool(container.tools.policy(req.tool).may_approve(principal, req.requested_by))


@router.post("/{approval_id}/decision")
async def decide(approval_id: str, body: Decision, container: ContainerDep, principal: PrincipalDep) -> ApprovalRequest:
    """Role + four-eyes checks are enforced by the tool's policy (``tools.policies``)."""
    return await container.approvals.decide(principal, approval_id, approve=body.approve, reason=body.reason)
