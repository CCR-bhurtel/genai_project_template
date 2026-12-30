"""Versioned prompt templates. Versions are immutable; labels (production, staging, canary...)
are movable pointers, so promotion and rollback are a label move with an audit trail."""

from __future__ import annotations

import hashlib
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

PRODUCTION = "production"


class PromptDraft(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=200, pattern=r"^[a-z0-9_.\-]+$")
    template: str = Field(min_length=1)
    description: str = ""
    tenant_id: str | None = None  # None = platform-wide; a tenant version overrides it
    model_tier: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    changelog: str = ""
    created_by: str = "system"

    @property
    def content_hash(self) -> str:
        raw = "\x1f".join((self.template, str(self.model_tier), str(self.temperature), str(self.max_output_tokens)))
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


class PromptTemplate(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    version: int
    template: str
    variables: tuple[str, ...] = ()
    description: str = ""
    tenant_id: str | None = None
    model_tier: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    content_hash: str
    changelog: str = ""
    created_by: str = "system"
    created_at: datetime

    @property
    def ref(self) -> str:
        scope = f"{self.tenant_id}/" if self.tenant_id else ""
        return f"{scope}{self.name}@v{self.version}"


class PromptLabel(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    label: str
    version: int
    tenant_id: str | None = None
    updated_by: str = "system"
    updated_at: datetime
