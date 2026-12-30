"""Tenant policy lookup (RPM/TPM, concurrency, budget, tier)."""

from __future__ import annotations

from collections.abc import Mapping

from genai_platform.domain.errors import AccessDenied
from genai_platform.domain.models.tenancy import TenantPolicy


class TenantDirectory:
    def __init__(self, policies: Mapping[str, TenantPolicy], *, default_tenant: str | None = None) -> None:
        self._policies = dict(policies)
        self._default = default_tenant

    def get(self, tenant_id: str) -> TenantPolicy:
        policy = self._policies.get(tenant_id)
        if policy is not None:
            return policy
        if self._default is not None and self._default in self._policies:
            base = self._policies[self._default]
            return base.model_copy(update={"tenant_id": tenant_id})
        raise AccessDenied(f"unknown tenant {tenant_id!r}")

    def known(self) -> list[str]:
        return sorted(self._policies)
