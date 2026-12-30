"""Prompt registry: immutable versions, movable labels, tenant overrides, canary routing, rollback.

Resolution order for ``resolve(name, tenant_id=t, label=L)``:

1. canary: if ``canary_percent`` > 0 and ``L == production`` and the stable hash of the routing
   key falls in the canary bucket and a ``canary`` label exists -> canary version;
2. the tenant's own label ``L`` for ``name``;
3. the platform-wide label ``L``;
4. ``ConfigurationError`` (no silent fallback to an unreviewed version).

Every rendered prompt carries ``ref`` (``name@vN``), which flows into trace attributes, cache
partitions, response records and feedback, so any answer can be traced back to the exact prompt.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from genai_platform.domain.errors import ConfigurationError, NotFound
from genai_platform.domain.models.prompts import PRODUCTION, PromptDraft, PromptLabel, PromptTemplate
from genai_platform.domain.policies.routing import stable_bucket
from genai_platform.domain.policies.templating import render_template, template_variables
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.prompts import PromptStorePort
from genai_platform.domain.ports.telemetry import AuditLogPort

CANARY = "canary"


@dataclass(frozen=True)
class PromptDefinition:
    """Prompt as declared in ``configs/prompts.yaml`` (GitOps seed)."""

    name: str
    template: str
    description: str = ""
    model_tier: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    labels: tuple[str, ...] = (PRODUCTION,)


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    template: PromptTemplate
    label: str

    @property
    def ref(self) -> str:
        return self.template.ref


class PromptRegistry:
    def __init__(
        self,
        store: PromptStorePort,
        *,
        clock: Clock,
        audit: AuditLogPort | None = None,
        canary_percent: int = 0,
        cache_ttl_seconds: float = 30.0,
    ) -> None:
        self._store = store
        self._clock = clock
        self._audit = audit
        self.canary_percent = canary_percent
        self._ttl = timedelta(seconds=cache_ttl_seconds)
        self._cache: dict[tuple[str, str | None, str], tuple[PromptTemplate | None, datetime]] = {}

    # -- authoring --------------------------------------------------------------------------------

    async def publish(self, draft: PromptDraft, *, labels: Iterable[str] = ()) -> PromptTemplate:
        template = await self._store.create_version(draft, variables=template_variables(draft.template))
        for label in labels:
            await self.promote(
                template.name, template.version, label, actor=draft.created_by, tenant_id=draft.tenant_id
            )
        await self._audit_event(
            "prompt.published",
            draft.tenant_id,
            {"ref": template.ref, "actor": draft.created_by, "changelog": draft.changelog},
        )
        return template

    async def promote(
        self, name: str, version: int, label: str, *, actor: str, tenant_id: str | None = None
    ) -> PromptLabel:
        if await self._store.get(name, version, tenant_id=tenant_id) is None:
            raise NotFound(f"prompt {name}@v{version} not found")
        previous = await self.label_version(name, label, tenant_id=tenant_id)
        result = await self._store.set_label(name, label, version, tenant_id=tenant_id, actor=actor)
        self.invalidate()
        await self._audit_event(
            "prompt.label_moved",
            tenant_id,
            {"name": name, "label": label, "from": previous, "to": version, "actor": actor},
        )
        return result

    async def rollback(
        self, name: str, label: str = PRODUCTION, *, actor: str, tenant_id: str | None = None
    ) -> PromptLabel:
        """Move ``label`` to the newest version older than the one it points to."""
        current = await self.label_version(name, label, tenant_id=tenant_id)
        if current is None:
            raise NotFound(f"label {label!r} not set for {name}")
        older = [t.version for t in await self._store.versions(name, tenant_id=tenant_id) if t.version < current]
        if not older:
            raise ConfigurationError(f"{name}: no version older than v{current} to roll back to")
        return await self.promote(name, max(older), label, actor=actor, tenant_id=tenant_id)

    async def seed(
        self, definitions: Iterable[PromptDefinition], *, promote_changes: bool = True
    ) -> list[PromptTemplate]:
        """Idempotently load prompts declared in config. Unchanged content creates no new version.

        With ``promote_changes`` the declared labels follow the config (GitOps); otherwise a
        changed definition becomes a new version that someone has to promote explicitly.
        """
        out = []
        for d in definitions:
            draft = PromptDraft(
                name=d.name,
                template=d.template,
                description=d.description,
                model_tier=d.model_tier,
                temperature=d.temperature,
                max_output_tokens=d.max_output_tokens,
                created_by="config-seed",
                changelog="seeded from configs/prompts.yaml",
            )
            template = await self._store.create_version(draft, variables=template_variables(d.template))
            for label in d.labels:
                current = await self.label_version(d.name, label)
                if current is None or (promote_changes and current != template.version):
                    await self._store.set_label(d.name, label, template.version, actor="config-seed")
            out.append(template)
        self.invalidate()
        return out

    # -- runtime --------------------------------------------------------------------------------

    async def label_version(self, name: str, label: str, *, tenant_id: str | None = None) -> int | None:
        for lab in await self._store.labels(name, tenant_id=tenant_id):
            if lab.label == label:
                return lab.version
        return None

    async def _lookup(self, name: str, tenant_id: str | None, label: str) -> PromptTemplate | None:
        key = (name, tenant_id, label)
        now = self._clock.now()
        hit = self._cache.get(key)
        if hit is not None and hit[1] > now:
            return hit[0]
        version = await self.label_version(name, label, tenant_id=tenant_id)
        template = None if version is None else await self._store.get(name, version, tenant_id=tenant_id)
        self._cache[key] = (template, now + self._ttl)
        return template

    async def resolve(
        self, name: str, *, tenant_id: str | None = None, label: str = PRODUCTION, routing_key: str | None = None
    ) -> tuple[PromptTemplate, str]:
        if (
            label == PRODUCTION
            and self.canary_percent > 0
            and routing_key is not None
            and stable_bucket(f"{name}:{routing_key}") < self.canary_percent
        ):
            for scope in (tenant_id, None) if tenant_id else (None,):
                canary = await self._lookup(name, scope, CANARY)
                if canary is not None:
                    return canary, CANARY
        for scope in (tenant_id, None) if tenant_id else (None,):
            template = await self._lookup(name, scope, label)
            if template is not None:
                return template, label
        raise ConfigurationError(f"prompt {name!r} has no {label!r} version (tenant={tenant_id})")

    async def render(
        self,
        name: str,
        variables: Mapping[str, object] | None = None,
        *,
        tenant_id: str | None = None,
        label: str = PRODUCTION,
        routing_key: str | None = None,
    ) -> RenderedPrompt:
        template, used = await self.resolve(name, tenant_id=tenant_id, label=label, routing_key=routing_key)
        return RenderedPrompt(text=render_template(template.template, variables or {}), template=template, label=used)

    def invalidate(self) -> None:
        self._cache.clear()

    async def _audit_event(self, event: str, tenant_id: str | None, data: dict[str, object]) -> None:
        if self._audit is not None:
            await self._audit.write(event, tenant_id=tenant_id or "_platform", data=data)
