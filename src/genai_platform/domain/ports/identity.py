"""Caller authentication. Inbound adapters hand over raw credentials; the identity adapter
(JWT/OIDC, trusted gateway headers, mTLS, API keys...) turns them into a ``Principal``."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from genai_platform.domain.models.tenancy import Principal


class Credentials(BaseModel):
    model_config = ConfigDict(frozen=True)

    bearer_token: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)  # lower-cased names


@runtime_checkable
class IdentityPort(Protocol):
    async def authenticate(self, credentials: Credentials) -> Principal:
        """Return the verified principal or raise ``Unauthenticated``."""
        ...
