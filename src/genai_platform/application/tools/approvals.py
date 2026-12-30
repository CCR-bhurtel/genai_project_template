"""Human-in-the-loop approvals for gated tool calls.

Lifecycle: agent proposes a gated call -> ``ensure_request`` (idempotent, deterministic id from
run + tool_call id) -> run parks as ``AWAITING_APPROVAL`` with a checkpoint -> an approver with the
policy's ``approver_roles`` decides (four-eyes: not the requester) -> ``approval.decided`` outbox
event, and for queued runs a resume job -> the resumed run executes the *exact* approved
arguments (hash-checked) or reports the rejection to the model.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import timedelta
from typing import Any

from genai_platform.domain.errors import AccessDenied, Conflict, NotFound
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.models.tools import (
    ApprovalRequest,
    ApprovalStatus,
    ToolPolicy,
    approval_id_for,
    arguments_hash,
)
from genai_platform.domain.ports.approvals import ApprovalStorePort
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.queue import Job, OutboxEvent, OutboxPort, QueuePort
from genai_platform.domain.ports.telemetry import AuditLogPort, MetricsPort


class ApprovalService:
    def __init__(
        self,
        *,
        store: ApprovalStorePort,
        policies: Callable[[str], ToolPolicy],
        clock: Clock,
        outbox: OutboxPort,
        queue: QueuePort,
        audit: AuditLogPort,
        metrics: MetricsPort,
    ) -> None:
        self._store = store
        self._policies = policies
        self._clock = clock
        self._outbox = outbox
        self._queue = queue
        self._audit = audit
        self._metrics = metrics

    async def ensure_request(
        self,
        principal: Principal,
        *,
        run_id: str,
        tool_call_id: str,
        tool: str,
        arguments: dict[str, Any],
        display_arguments: dict[str, Any],
        context: dict[str, Any],
    ) -> ApprovalRequest:
        policy = self._policies(tool)
        now = self._clock.now()
        request = ApprovalRequest(
            approval_id=approval_id_for(run_id, tool_call_id),
            tenant_id=principal.tenant_id,
            run_id=run_id,
            tool_call_id=tool_call_id,
            tool=tool,
            arguments=display_arguments,
            arguments_hash=arguments_hash(arguments),
            risk=policy.risk,
            requested_by=principal.user_id,
            created_at=now,
            expires_at=now + timedelta(seconds=policy.approval_ttl_seconds),
            context=context,
        )
        stored = await self._store.create(request)
        if stored.created_at == now and stored.status is ApprovalStatus.PENDING:
            self._metrics.increment("approvals.requested", tags={"tool": tool, "tenant": principal.tenant_id})
            await self._outbox.add(
                OutboxEvent(
                    event_id=uuid.uuid4().hex,
                    topic="approval.requested",
                    payload={
                        "approval_id": stored.approval_id,
                        "tenant_id": stored.tenant_id,
                        "tool": tool,
                        "risk": stored.risk.value,
                        "requested_by": stored.requested_by,
                    },
                    created_at=now,
                )
            )
        return stored

    async def status_for(
        self, tenant_id: str, run_id: str, tool_call_id: str, arguments: dict[str, Any]
    ) -> ApprovalRequest | None:
        req = await self._store.get(tenant_id, approval_id_for(run_id, tool_call_id))
        if req is None:
            return None
        if req.arguments_hash != arguments_hash(arguments):
            raise Conflict(f"approval {req.approval_id}: arguments changed after the request was made")
        if req.status is ApprovalStatus.PENDING and req.expires_at <= self._clock.now():
            await self._store.expire(self._clock.now())
            return await self._store.get(tenant_id, req.approval_id)
        return req

    async def get(self, principal: Principal, approval_id: str) -> ApprovalRequest:
        req = await self._store.get(principal.tenant_id, approval_id)
        if req is None:
            raise NotFound("approval not found")
        return req

    async def list_pending(self, principal: Principal, *, limit: int = 100) -> list[ApprovalRequest]:
        return await self._store.list(principal.tenant_id, status=ApprovalStatus.PENDING, limit=limit)

    async def decide(
        self, approver: Principal, approval_id: str, *, approve: bool, reason: str = ""
    ) -> ApprovalRequest:
        req = await self.get(approver, approval_id)
        policy = self._policies(req.tool)
        if not policy.may_approve(approver, req.requested_by):
            raise AccessDenied("not allowed to decide this approval (role or four-eyes rule)")
        now = self._clock.now()
        if req.status is ApprovalStatus.PENDING and req.expires_at <= now:
            await self._store.expire(now)
            raise Conflict("approval expired")
        status = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
        decided = await self._store.decide(
            approver.tenant_id, approval_id, status=status, actor=approver.user_id, reason=reason, at=now
        )
        if decided is None:
            raise Conflict(f"approval already {req.status.value}")
        self._metrics.increment("approvals.decided", tags={"status": status.value, "tool": req.tool})
        await self._audit.write(
            "approval.decided",
            tenant_id=approver.tenant_id,
            data={
                "approval_id": approval_id,
                "tool": req.tool,
                "status": status.value,
                "actor": approver.user_id,
                "requested_by": req.requested_by,
                "reason": reason,
            },
        )
        await self._outbox.add(
            OutboxEvent(
                event_id=uuid.uuid4().hex,
                topic="approval.decided",
                payload={"approval_id": approval_id, "run_id": req.run_id, "status": status.value},
                created_at=now,
            )
        )
        if decided.context.get("async_mode"):
            await self._queue.enqueue(
                Job(
                    job_id=req.run_id,
                    kind="agent.run",
                    tenant_id=req.tenant_id,
                    idempotency_key=f"resume:{req.run_id}:{approval_id}",
                    payload={**decided.context.get("job_payload", {}), "resume": True},
                )
            )
        return decided

    async def expire_stale(self) -> int:
        n = await self._store.expire(self._clock.now())
        if n:
            self._metrics.increment("approvals.expired", float(n))
        return n
