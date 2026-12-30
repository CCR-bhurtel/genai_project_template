"""Versioned prompt store."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from genai_platform.domain.models.prompts import PromptDraft, PromptLabel, PromptTemplate


@runtime_checkable
class PromptStorePort(Protocol):
    async def create_version(self, draft: PromptDraft, *, variables: tuple[str, ...]) -> PromptTemplate:
        """Append an immutable version. Idempotent: identical content returns the latest version."""
        ...

    async def get(self, name: str, version: int, *, tenant_id: str | None = None) -> PromptTemplate | None: ...

    async def versions(self, name: str, *, tenant_id: str | None = None) -> list[PromptTemplate]: ...

    async def set_label(
        self, name: str, label: str, version: int, *, tenant_id: str | None = None, actor: str = "system"
    ) -> PromptLabel: ...

    async def labels(self, name: str, *, tenant_id: str | None = None) -> list[PromptLabel]: ...

    async def names(self, *, tenant_id: str | None = None) -> list[str]: ...
