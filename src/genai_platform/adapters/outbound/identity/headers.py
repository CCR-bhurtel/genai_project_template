"""Trusted-gateway identity: ``X-Tenant-ID`` / ``X-User-ID`` / ``X-Groups`` / ``X-Roles``.

ONLY safe when an authenticating gateway (Envoy ext_authz, OAuth2-proxy, API gateway) strips
client-supplied copies of these headers and sets them itself. Refused in production unless
``auth.allow_header_auth_in_production`` is set explicitly (validated in settings).
"""

from __future__ import annotations

from genai_platform.domain.errors import Unauthenticated
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.identity import Credentials


def _csv(value: str | None) -> frozenset[str]:
    return frozenset(v.strip() for v in (value or "").split(",") if v.strip())


class HeaderIdentity:
    def __init__(self, *, default_tenant: str | None = None) -> None:
        self._default = default_tenant

    async def authenticate(self, credentials: Credentials) -> Principal:
        h = credentials.headers
        tenant = h.get("x-tenant-id") or self._default
        if not tenant:
            raise Unauthenticated("missing X-Tenant-ID")
        return Principal(
            tenant_id=tenant,
            user_id=h.get("x-user-id") or "anonymous",
            groups=_csv(h.get("x-groups")),
            roles=_csv(h.get("x-roles")),
            email=h.get("x-user-email"),
        )
