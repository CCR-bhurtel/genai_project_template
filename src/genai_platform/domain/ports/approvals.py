"""Human-in-the-loop approval requests for gated tool calls."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from genai_platform.domain.models.tools import ApprovalRequest, ApprovalStatus


@runtime_checkable
class ApprovalStorePort(Protocol):
    async def create(self, request: ApprovalRequest) -> ApprovalRequest:
        """Idempotent on ``approval_id``: returns the existing request if already created."""
        ...

    async def get(self, tenant_id: str, approval_id: str) -> ApprovalRequest | None: ...

    async def decide(
        self, tenant_id: str, approval_id: str, *, status: ApprovalStatus, actor: str, reason: str, at: datetime
    ) -> ApprovalRequest | None:
        """Compare-and-set PENDING -> status. None if missing or no longer pending."""
        ...

    async def list(
        self, tenant_id: str, *, status: ApprovalStatus | None = ApprovalStatus.PENDING, limit: int = 100
    ) -> list[ApprovalRequest]: ...

    async def expire(self, now: datetime) -> int:
        """PENDING requests past ``expires_at`` -> EXPIRED."""
        ...

    async def delete_user(self, tenant_id: str, user_id: str) -> int: ...

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int: ...
