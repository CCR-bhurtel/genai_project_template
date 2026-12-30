"""In-memory prompt store."""

from __future__ import annotations

from genai_platform.domain.models.prompts import PromptDraft, PromptLabel, PromptTemplate
from genai_platform.domain.ports.clock import Clock, SystemClock


class InMemoryPromptStore:
    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._versions: dict[tuple[str | None, str], list[PromptTemplate]] = {}
        self._labels: dict[tuple[str | None, str, str], PromptLabel] = {}

    async def create_version(self, draft: PromptDraft, *, variables: tuple[str, ...]) -> PromptTemplate:
        key = (draft.tenant_id, draft.name)
        versions = self._versions.setdefault(key, [])
        if versions and versions[-1].content_hash == draft.content_hash:
            return versions[-1]
        t = PromptTemplate(
            name=draft.name,
            version=len(versions) + 1,
            template=draft.template,
            variables=variables,
            description=draft.description,
            tenant_id=draft.tenant_id,
            model_tier=draft.model_tier,
            temperature=draft.temperature,
            max_output_tokens=draft.max_output_tokens,
            content_hash=draft.content_hash,
            changelog=draft.changelog,
            created_by=draft.created_by,
            created_at=self._clock.now(),
        )
        versions.append(t)
        return t

    async def get(self, name: str, version: int, *, tenant_id: str | None = None) -> PromptTemplate | None:
        versions = self._versions.get((tenant_id, name), [])
        return versions[version - 1] if 0 < version <= len(versions) else None

    async def versions(self, name: str, *, tenant_id: str | None = None) -> list[PromptTemplate]:
        return list(self._versions.get((tenant_id, name), []))

    async def set_label(
        self, name: str, label: str, version: int, *, tenant_id: str | None = None, actor: str = "system"
    ) -> PromptLabel:
        lab = PromptLabel(
            name=name, label=label, version=version, tenant_id=tenant_id, updated_by=actor, updated_at=self._clock.now()
        )
        self._labels[(tenant_id, name, label)] = lab
        return lab

    async def labels(self, name: str, *, tenant_id: str | None = None) -> list[PromptLabel]:
        return sorted(
            (v for (t, n, _), v in self._labels.items() if t == tenant_id and n == name), key=lambda x: x.label
        )

    async def names(self, *, tenant_id: str | None = None) -> list[str]:
        return sorted({n for (t, n) in self._versions if t == tenant_id})
