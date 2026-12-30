"""Per-tool permission policy and human-in-the-loop approval records."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from genai_platform.domain.models.tenancy import Principal


class ToolRisk(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["low", "medium", "high", "critical"].index(self.value)


class ToolPolicy(BaseModel):
    """Who may call a tool and whether a human must approve each call.

    Empty ``allowed_roles``/``allowed_groups``/``allowed_tenants`` mean "no restriction" on that
    axis; non-empty means the caller must match at least one entry.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    enabled: bool = True
    description: str = ""
    risk: ToolRisk = ToolRisk.LOW
    side_effects: bool = False
    allowed_roles: frozenset[str] = frozenset()
    allowed_groups: frozenset[str] = frozenset()
    allowed_tenants: frozenset[str] = frozenset()
    requires_approval: bool = False
    approval_min_risk: ToolRisk | None = None  # e.g. "high": approve when risk >= high
    approver_roles: frozenset[str] = frozenset({"approver"})
    four_eyes: bool = True  # the requester may not approve their own call
    approval_ttl_seconds: int = Field(default=3600, gt=0)
    max_calls_per_run: int | None = Field(default=None, gt=0)
    timeout_seconds: float | None = Field(default=None, gt=0)
    pii_in_args: Literal["allow", "redact", "block"] = "redact"

    def permits(self, principal: Principal) -> bool:
        if not self.enabled:
            return False
        if self.allowed_tenants and principal.tenant_id not in self.allowed_tenants:
            return False
        if self.allowed_roles and self.allowed_roles.isdisjoint(principal.roles):
            return False
        return not (self.allowed_groups and self.allowed_groups.isdisjoint(principal.groups))

    def needs_approval(self) -> bool:
        if self.requires_approval:
            return True
        return self.approval_min_risk is not None and self.risk.rank >= self.approval_min_risk.rank

    def may_approve(self, approver: Principal, requested_by: str) -> bool:
        if self.four_eyes and approver.user_id == requested_by:
            return False
        return not self.approver_roles.isdisjoint(approver.roles)


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


def exact_json(value: Any) -> str:
    """Key-order-independent JSON that keeps every value byte-for-byte (no case/whitespace folding).

    ``canonical_json`` folds case and whitespace on purpose (loop detection, cache keys). An approval
    must bind to the exact arguments that will run: ``cus_8F2a`` and ``cus_8f2a`` are different customers.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def arguments_hash(arguments: dict[str, Any]) -> str:
    return hashlib.sha256(exact_json(arguments).encode()).hexdigest()


def approval_id_for(run_id: str, tool_call_id: str) -> str:
    return hashlib.sha256(f"{run_id}\x1f{tool_call_id}".encode()).hexdigest()[:24]


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    tenant_id: str
    run_id: str
    tool_call_id: str
    tool: str
    arguments: dict[str, Any]  # as shown to the approver (PII-redacted)
    arguments_hash: str  # of the *exact* arguments that will run
    risk: ToolRisk
    requested_by: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    reason: str = ""
    decided_by: str | None = None
    decided_at: datetime | None = None
    created_at: datetime
    expires_at: datetime
    context: dict[str, Any] = Field(default_factory=dict)  # how to resume (entry agent, async, budget)
