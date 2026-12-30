"""JWT / OIDC bearer-token identity (Auth0, Okta, Entra ID, Keycloak, Cognito, Google...).

Verification: signature against the issuer's JWKS (fetched once, cached, refreshed on an unknown
``kid`` so key rotation needs no restart), pinned algorithms (``none``/HS* rejected unless an HS
secret is configured explicitly for local dev), ``iss``, ``aud``, ``exp``/``nbf``/``iat`` with
leeway, and required claims. Claims map to the ``Principal`` via configurable claim paths
(dotted paths for nested claims, e.g. ``realm_access.roles`` on Keycloak).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Sequence
from typing import Any

from genai_platform.domain.errors import ConfigurationError, Unauthenticated
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.identity import Credentials

ASYMMETRIC = frozenset({"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"})


def claim(claims: dict[str, Any], path: str) -> Any:
    cur: Any = claims
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def as_set(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset(v for v in value.replace(",", " ").split() if v)
    if isinstance(value, list | tuple | set | frozenset):
        return frozenset(str(v) for v in value)
    return frozenset({str(value)})


class JwtIdentity:
    def __init__(
        self,
        *,
        issuer: str,
        audience: str | Sequence[str],
        jwks_url: str | None = None,
        jwks: dict[str, Any] | None = None,
        algorithms: Sequence[str] = ("RS256", "ES256"),
        hs256_secret_env: str | None = None,
        leeway_seconds: int = 30,
        required_claims: Sequence[str] = ("exp", "iat", "sub"),
        tenant_claim: str = "tenant_id",
        user_claim: str = "sub",
        groups_claim: str = "groups",
        roles_claim: str = "roles",
        email_claim: str = "email",
        default_tenant: str | None = None,
        jwks_cache_seconds: int = 300,
        http_timeout_seconds: float = 5.0,
    ) -> None:
        import jwt

        self._jwt = jwt
        algs = list(algorithms)
        secret = os.environ.get(hs256_secret_env) if hs256_secret_env else None
        if any(a not in ASYMMETRIC for a in algs) and not secret:
            raise ConfigurationError("symmetric JWT algorithms need auth.jwt.hs256_secret_env (dev only)")
        if "none" in {a.lower() for a in algs}:
            raise ConfigurationError("alg=none is never allowed")
        if not (jwks_url or jwks or secret):
            raise ConfigurationError("jwt auth needs auth.jwt.jwks_url (or inline jwks / dev secret)")
        self._secret = secret
        self._issuer = issuer
        self._audience = list(audience) if not isinstance(audience, str) else audience
        self._algs = algs
        self._leeway = leeway_seconds
        self._required = list(required_claims)
        self._tenant_claim = tenant_claim
        self._user_claim = user_claim
        self._groups_claim = groups_claim
        self._roles_claim = roles_claim
        self._email_claim = email_claim
        self._default_tenant = default_tenant
        self._jwks_url = jwks_url
        self._jwks: dict[str, Any] | None = jwks
        self._jwks_at = time.monotonic() if jwks else 0.0
        self._ttl = jwks_cache_seconds
        self._timeout = http_timeout_seconds
        self._lock = asyncio.Lock()

    async def _fetch_jwks(self) -> dict[str, Any]:
        import httpx

        assert self._jwks_url is not None
        async with httpx.AsyncClient(timeout=self._timeout) as client:  # TODO(live-adapter): IdP JWKS endpoint
            resp = await client.get(self._jwks_url)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data

    async def _key_for(self, kid: str | None, alg: str) -> Any:
        if self._secret is not None and not alg.startswith(("RS", "PS", "ES", "Ed")):
            return self._secret
        for attempt in range(2):
            stale = time.monotonic() - self._jwks_at > self._ttl
            if self._jwks is None or (stale and self._jwks_url) or (attempt == 1 and self._jwks_url):
                async with self._lock:
                    try:
                        self._jwks = await self._fetch_jwks()
                        self._jwks_at = time.monotonic()
                    except Exception as exc:
                        if self._jwks is None:
                            raise Unauthenticated("identity provider keys unavailable") from exc
            keys = (self._jwks or {}).get("keys", [])
            for k in keys:
                if kid is None or k.get("kid") == kid:
                    return self._jwt.PyJWK.from_dict(k).key
            if not self._jwks_url:
                break  # static JWKS: nothing to refresh
        raise Unauthenticated("token signed with an unknown key")

    async def authenticate(self, credentials: Credentials) -> Principal:
        token = credentials.bearer_token
        if not token:
            raise Unauthenticated("missing bearer token")
        jwt = self._jwt
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise Unauthenticated("malformed token") from exc
        alg = str(header.get("alg", ""))
        if alg not in self._algs:
            raise Unauthenticated(f"token algorithm {alg!r} not allowed")
        key = await self._key_for(header.get("kid"), alg)
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                key=key,
                algorithms=self._algs,
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway,
                options={"require": self._required},
            )
        except jwt.ExpiredSignatureError as exc:
            raise Unauthenticated("token expired") from exc
        except jwt.PyJWTError as exc:
            raise Unauthenticated(f"invalid token: {type(exc).__name__}") from exc
        tenant = claim(claims, self._tenant_claim) or self._default_tenant
        if not tenant:
            raise Unauthenticated(f"token has no {self._tenant_claim!r} claim")
        user = claim(claims, self._user_claim)
        if not user:
            raise Unauthenticated(f"token has no {self._user_claim!r} claim")
        email = claim(claims, self._email_claim)
        return Principal(
            tenant_id=str(tenant),
            user_id=str(user),
            groups=as_set(claim(claims, self._groups_claim)),
            roles=as_set(claim(claims, self._roles_claim)),
            email=str(email) if email else None,
        )


def load_inline_jwks(value: str | None) -> dict[str, Any] | None:
    if not value:
        return None
    data: dict[str, Any] = json.loads(value)
    return data
