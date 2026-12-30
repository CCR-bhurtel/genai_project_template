"""Caller identity and tenant policy."""

from __future__ import annotations

import hashlib

from pydantic import BaseModel, ConfigDict, Field


class Principal(BaseModel):
    """The authenticated caller. ``acl_hash`` scopes caches so ACL-filtered output never leaks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    user_id: str = "anonymous"
    groups: frozenset[str] = frozenset()
    tier: str = "standard"
    roles: frozenset[str] = frozenset()  # platform RBAC (admin, operator, approver, ...)
    email: str | None = None

    def has_role(self, *roles: str) -> bool:
        return not self.roles.isdisjoint(roles)

    @property
    def acl_principals(self) -> frozenset[str]:
        """Every ACL entry this caller satisfies (user, groups, and the tenant-wide entry)."""
        return self.groups | {f"user:{self.user_id}", f"tenant:{self.tenant_id}"}

    @property
    def acl_hash(self) -> str:
        material = "|".join(sorted(self.acl_principals))
        return hashlib.sha256(material.encode()).hexdigest()[:16]


class TenantPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tenant_id: str
    tier: str = "standard"
    rpm: int = Field(default=120, gt=0)
    tpm: int = Field(default=120_000, gt=0)
    max_concurrency: int = Field(default=8, gt=0)
    budget_usd: float = Field(default=100.0, ge=0)
    # Compliance: which model providers may process this tenant's data (None = any), where its
    # data must live, and whether deletion is suspended (litigation hold).
    allowed_providers: tuple[str, ...] | None = None
    data_region: str | None = None
    legal_hold: bool = False
