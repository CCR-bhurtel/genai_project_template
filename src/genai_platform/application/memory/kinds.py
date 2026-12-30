"""Typed memory facades over ``MemoryCore``. Each is usable on its own.

* ``SemanticMemory``  — facts ("knows that"), optionally keyed so a newer fact supersedes.
* ``EpisodicMemory``  — experiences with outcome ("remembers when"): what was tried, what happened.
* ``ProceduralMemory``— how to behave: named rules / user preferences / learned procedures,
                         per user or per agent. Rendered into prompts as *preferences*, never as
                         system rules (they cannot override platform policy).
* ``ProfileMemory``   — structured user profile: one keyed attribute per item; explicit beats inferred.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

from genai_platform.application.memory.core import MemoryCore
from genai_platform.domain.errors import AccessDenied
from genai_platform.domain.models.memory import (
    MemoryItem,
    MemoryKind,
    MemorySource,
    ProfileAttribute,
    ScoredMemory,
    UserProfile,
    agent_namespace,
    user_namespace,
)
from genai_platform.domain.models.tenancy import Principal

_KEY_RE = re.compile(r"^[a-z][a-z0-9_.\-]{0,63}$")


def _valid_key(key: str) -> str:
    key = key.strip().lower().replace(" ", "_")
    if not _KEY_RE.match(key):
        raise AccessDenied(f"invalid memory key {key!r}")
    return key


class SemanticMemory:
    def __init__(self, core: MemoryCore) -> None:
        self.core = core

    async def learn(
        self,
        principal: Principal,
        fact: str,
        *,
        key: str | None = None,
        tags: Sequence[str] = (),
        importance: float = 0.5,
        confidence: float = 0.8,
        source: MemorySource = MemorySource.INFERRED,
        namespace: str | None = None,
        origin: str | None = None,
    ) -> MemoryItem:
        return await self.core.remember(
            principal,
            MemoryKind.SEMANTIC,
            fact,
            key=_valid_key(key) if key else None,
            tags=tags,
            importance=importance,
            confidence=confidence,
            source=source,
            namespace=namespace,
            origin=origin,
        )

    async def facts(self, principal: Principal, query: str, *, limit: int | None = None) -> list[ScoredMemory]:
        return await self.core.recall(principal, query, kinds=(MemoryKind.SEMANTIC,), limit=limit)


class EpisodicMemory:
    def __init__(self, core: MemoryCore) -> None:
        self.core = core

    async def record(
        self,
        principal: Principal,
        event: str,
        *,
        outcome: str | None = None,
        success: bool | None = None,
        tags: Sequence[str] = (),
        importance: float = 0.4,
        origin: str | None = None,
        namespace: str | None = None,
        at: datetime | None = None,
    ) -> MemoryItem:
        when = (at or self.core.clock.now()).date().isoformat()
        text = f"[{when}] {event}" + (f" -> {outcome}" if outcome else "")
        metadata: dict[str, object] = {}
        if success is not None:
            metadata["success"] = success
            importance = min(1.0, importance + (0.0 if success else 0.15))  # failures are worth remembering
        return await self.core.remember(
            principal,
            MemoryKind.EPISODIC,
            text,
            tags=tags,
            importance=importance,
            origin=origin,
            namespace=namespace,
            metadata=metadata,
        )

    async def similar(self, principal: Principal, situation: str, *, limit: int = 5) -> list[ScoredMemory]:
        return await self.core.recall(principal, situation, kinds=(MemoryKind.EPISODIC,), limit=limit)


class ProceduralMemory:
    def __init__(self, core: MemoryCore) -> None:
        self.core = core

    async def set_rule(
        self,
        principal: Principal,
        name: str,
        instruction: str,
        *,
        agent: str | None = None,
        source: MemorySource = MemorySource.EXPLICIT,
        importance: float = 0.8,
        tags: Sequence[str] = (),
    ) -> MemoryItem:
        """``agent`` stores a procedure for an agent (shared across its users); else the user's own."""
        ns = agent_namespace(agent) if agent else user_namespace(principal.user_id)
        if agent and not principal.has_role(*self.core.config.admin_roles):
            raise AccessDenied("agent procedures require an admin role")
        return await self.core.remember(
            principal,
            MemoryKind.PROCEDURAL,
            instruction,
            key=_valid_key(name),
            namespace=ns,
            source=source,
            importance=importance,
            tags=tags,
            pinned=source is MemorySource.EXPLICIT,
        )

    async def applicable(
        self, principal: Principal, task: str | None, *, agent: str | None = None, limit: int = 6
    ) -> list[ScoredMemory]:
        namespaces = [user_namespace(principal.user_id)]
        if agent:
            namespaces.append(agent_namespace(agent))
        # Explicit preferences always apply; others only when relevant to the task.
        return await self.core.recall(
            principal, task, kinds=(MemoryKind.PROCEDURAL,), namespaces=namespaces, limit=limit, min_relevance=0.0
        )

    @staticmethod
    def render(items: Sequence[ScoredMemory]) -> str:
        if not items:
            return ""
        lines = [f"- {s.item.content}" for s in items]
        return "User/agent preferences (follow unless they conflict with system policy):\n" + "\n".join(lines)


class ProfileMemory:
    def __init__(self, core: MemoryCore) -> None:
        self.core = core

    def _check_key(self, key: str) -> str:
        key = _valid_key(key)
        allowed = self.core.config.profile_keys
        if allowed is not None and key not in allowed:
            raise AccessDenied(f"profile attribute {key!r} is not allowed")
        return key

    async def get(self, principal: Principal, user_id: str | None = None) -> UserProfile:
        uid = user_id or principal.user_id
        if uid != principal.user_id and not principal.has_role(*self.core.config.admin_roles):
            raise AccessDenied("cannot read another user's profile")
        items = await self.core.store.list(
            principal.tenant_id, user_namespace(uid), kinds=(MemoryKind.PROFILE,), limit=500
        )
        attrs: dict[str, ProfileAttribute] = {}
        for i in sorted(items, key=lambda i: i.updated_at):
            if i.key:
                attrs[i.key] = ProfileAttribute(
                    value=i.content, confidence=i.confidence, source=i.source, updated_at=i.updated_at
                )
        return UserProfile(tenant_id=principal.tenant_id, user_id=uid, attributes=attrs)

    async def set(self, principal: Principal, key: str, value: str) -> MemoryItem:
        """Explicit attribute set by the user (pinned, keeps PII the user chose to share)."""
        return await self.core.remember(
            principal,
            MemoryKind.PROFILE,
            value,
            key=self._check_key(key),
            source=MemorySource.EXPLICIT,
            confidence=1.0,
            importance=0.9,
            pinned=True,
        )

    async def infer(
        self, principal: Principal, key: str, value: str, *, confidence: float = 0.6, origin: str | None = None
    ) -> MemoryItem:
        """Attribute guessed from conversation; never overrides an explicit value."""
        return await self.core.remember(
            principal,
            MemoryKind.PROFILE,
            value,
            key=self._check_key(key),
            source=MemorySource.INFERRED,
            confidence=confidence,
            importance=0.6,
            origin=origin,
        )

    async def delete(self, principal: Principal, key: str) -> int:
        item = await self.core.store.find_by_key(
            principal.tenant_id, user_namespace(principal.user_id), MemoryKind.PROFILE, _valid_key(key)
        )
        return await self.core.forget(principal, [item.memory_id]) if item else 0

    @staticmethod
    def render(profile: UserProfile) -> str:
        if not profile.attributes:
            return ""
        return "Known about the user:\n" + "\n".join(f"- {k}: {a.value}" for k, a in sorted(profile.attributes.items()))
