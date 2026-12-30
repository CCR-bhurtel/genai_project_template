"""Request-scoped dependencies: container lookup, authentication and role checks."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Annotated

from fastapi import Depends, Request

from genai_platform.bootstrap.container import Container
from genai_platform.bootstrap.lifespan import DrainState
from genai_platform.domain.errors import AccessDenied, Unauthenticated
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.identity import Credentials

# Identity headers a client must never be able to inject when the platform verifies tokens
# itself (a misconfigured gateway would otherwise let them through).
_IDENTITY_HEADERS = ("x-tenant-id", "x-user-id", "x-groups", "x-roles", "x-user-email")


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def get_drain(request: Request) -> DrainState:
    drain: DrainState = request.app.state.drain
    return drain


async def get_principal(request: Request, container: Annotated[Container, Depends(get_container)]) -> Principal:
    """Authenticate through the configured ``IdentityPort`` (JWT/OIDC or trusted gateway headers).

    The tenant's tier always comes from server-side tenant config, never from the token.
    """
    headers = {k.lower(): v for k, v in request.headers.items()}
    token = None
    auth = headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        token = auth[7:].strip() or None
    if container.settings.auth.mode == "jwt":
        headers = {k: v for k, v in headers.items() if k not in _IDENTITY_HEADERS}
    principal = await container.ports.identity.authenticate(Credentials(bearer_token=token, headers=headers))
    policy = container.tenants.get(principal.tenant_id)
    principal = principal.model_copy(update={"tier": policy.tier})
    request.state.principal = principal
    return principal


def require_roles(roles: Callable[[Container], Iterable[str]] | Iterable[str]) -> Callable[..., Principal]:
    """Dependency factory: caller must hold at least one of ``roles`` (static or from settings)."""

    def dependency(
        principal: Annotated[Principal, Depends(get_principal)], container: Annotated[Container, Depends(get_container)]
    ) -> Principal:
        wanted = tuple(roles(container) if callable(roles) else roles)
        if not principal.has_role(*wanted):
            raise AccessDenied(f"requires one of roles {sorted(wanted)}")
        return principal

    return dependency


ContainerDep = Annotated[Container, Depends(get_container)]
PrincipalDep = Annotated[Principal, Depends(get_principal)]
DrainDep = Annotated[DrainState, Depends(get_drain)]
AdminDep = Annotated[Principal, Depends(require_roles(lambda c: c.settings.auth.admin_roles))]
PrivacyOfficerDep = Annotated[Principal, Depends(require_roles(lambda c: c.settings.auth.privacy_officer_roles))]
EvalOperatorDep = Annotated[Principal, Depends(require_roles(lambda c: c.settings.auth.eval_roles))]

__all__ = [
    "AdminDep",
    "ContainerDep",
    "DrainDep",
    "EvalOperatorDep",
    "PrincipalDep",
    "PrivacyOfficerDep",
    "Unauthenticated",
    "get_principal",
    "require_roles",
]
