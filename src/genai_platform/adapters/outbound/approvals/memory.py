"""In-memory approval store (compare-and-set decisions)."""

from __future__ import annotations

from datetime import datetime

from genai_platform.domain.models.tools import ApprovalRequest, ApprovalStatus


class InMemoryApprovalStore:
    def __init__(self) -> None:
        self._items: dict[tuple[str, str], ApprovalRequest] = {}

    async def create(self, request: ApprovalRequest) -> ApprovalRequest:
        key = (request.tenant_id, request.approval_id)
        return self._items.setdefault(key, request)

    async def get(self, tenant_id: str, approval_id: str) -> ApprovalRequest | None:
        return self._items.get((tenant_id, approval_id))

    async def decide(
        self, tenant_id: str, approval_id: str, *, status: ApprovalStatus, actor: str, reason: str, at: datetime
    ) -> ApprovalRequest | None:
        cur = self._items.get((tenant_id, approval_id))
        if cur is None or cur.status is not ApprovalStatus.PENDING:
            return None
        new = cur.model_copy(update={"status": status, "decided_by": actor, "decided_at": at, "reason": reason})
        self._items[(tenant_id, approval_id)] = new
        return new

    async def list(
        self, tenant_id: str, *, status: ApprovalStatus | None = ApprovalStatus.PENDING, limit: int = 100
    ) -> list[ApprovalRequest]:
        rows = [r for (t, _), r in self._items.items() if t == tenant_id and (status is None or r.status is status)]
        return sorted(rows, key=lambda r: r.created_at)[:limit]

    async def expire(self, now: datetime) -> int:
        n = 0
        for key, r in list(self._items.items()):
            if r.status is ApprovalStatus.PENDING and r.expires_at <= now:
                self._items[key] = r.model_copy(update={"status": ApprovalStatus.EXPIRED, "decided_at": now})
                n += 1
        return n

    async def delete_user(self, tenant_id: str, user_id: str) -> int:
        keys = [k for k, r in self._items.items() if r.tenant_id == tenant_id and r.requested_by == user_id]
        for k in keys:
            del self._items[k]
        return len(keys)

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int:
        keys = [
            k
            for k, r in self._items.items()
            if r.created_at < cutoff
            and r.status is not ApprovalStatus.PENDING
            and (tenant_id is None or r.tenant_id == tenant_id)
        ]
        for k in keys:
            del self._items[k]
        return len(keys)
