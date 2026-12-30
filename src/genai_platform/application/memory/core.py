"""Memory core: the write path (screen -> dedupe/reinforce -> supersede -> store) and the
read path (authorised namespaces -> hybrid relevance x retention strength -> rehearsal).

Every memory type in this package is a thin facade over ``MemoryCore``; use the core directly
for anything custom.

Safety rules enforced here (memory is a persistence vector for attacks and personal data):

* Secrets are never stored. Text that trips prompt-injection detection is never stored
  (memory poisoning: an instruction saved today is replayed into every future prompt).
* PII in inferred memories follows ``pii_policy`` (default redact); explicit profile
  attributes the user set themselves are kept and tagged in ``sensitivity``.
* A caller reads only its own ``user:`` namespace, sessions it names, agent namespaces and the
  configured shared namespaces; it writes shared namespaces only with an admin role.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from genai_platform.application.memory.config import MemoryConfig
from genai_platform.application.security.guardrails import GuardrailService, apply_redactions
from genai_platform.domain.errors import AccessDenied
from genai_platform.domain.models.memory import (
    MemoryItem,
    MemoryKind,
    MemoryQuery,
    MemorySource,
    ScoredMemory,
    retention_strength,
    user_namespace,
)
from genai_platform.domain.models.security import GuardContext, GuardStage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.llm import EmbeddingPort
from genai_platform.domain.ports.memory import GraphEdge, GraphMemoryPort, LongTermMemoryPort
from genai_platform.domain.ports.telemetry import MetricsPort

_NS_RE = re.compile(r"^(tenant|(user|agent|session):[A-Za-z0-9._@\-]{1,128})$")


class MemoryRejected(Exception):
    """Content was refused by the memory safety screen (reason in ``args[0]``)."""


class MemoryCore:
    def __init__(
        self,
        *,
        store: LongTermMemoryPort,
        clock: Clock,
        metrics: MetricsPort,
        config: MemoryConfig,
        embedder: EmbeddingPort | None = None,
        guardrails: GuardrailService | None = None,
        graph: GraphMemoryPort | None = None,
    ) -> None:
        self.store = store
        self.clock = clock
        self.metrics = metrics
        self.config = config
        self._embedder = embedder
        self._guardrails = guardrails
        self.graph = graph

    # -- authorisation -----------------------------------------------------------------------

    def readable(self, principal: Principal, extra: Sequence[str] = ()) -> tuple[str, ...]:
        own = user_namespace(principal.user_id)
        allowed = [own, *self.config.shared_namespaces]
        for ns in extra:
            if ns.startswith(("session:", "agent:")) or ns == own or ns in self.config.shared_namespaces:
                allowed.append(ns)
            elif principal.has_role(*self.config.admin_roles) and _NS_RE.match(ns):
                allowed.append(ns)  # admins may inspect other users' memories (audited by callers)
        return tuple(dict.fromkeys(allowed))

    def check_write(self, principal: Principal, namespace: str) -> None:
        if not _NS_RE.match(namespace):
            raise AccessDenied(f"invalid memory namespace {namespace!r}")
        if namespace == user_namespace(principal.user_id) or namespace.startswith(("session:", "agent:")):
            return
        if not principal.has_role(*self.config.admin_roles):
            raise AccessDenied(f"writing {namespace!r} requires an admin role")

    # -- write path --------------------------------------------------------------------------

    async def _screen(self, principal: Principal, content: str, *, keep_pii: bool) -> tuple[str, tuple[str, ...]]:
        if self._guardrails is None:
            return content, ()
        ctx = GuardContext(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            stage=GuardStage.INPUT,
            metadata={"purpose": "memory"},
        )
        result = await self._guardrails.check(GuardStage.INPUT, content, ctx)
        families = {f.family for f in result.findings}
        if "secret" in families:
            raise MemoryRejected("secret")
        if "injection" in families:
            raise MemoryRejected("prompt_injection")
        pii = [f for f in result.findings if f.family == "pii"]
        sensitivity = tuple(sorted({f.category for f in pii}))
        if pii and not keep_pii:
            if self.config.pii_policy == "block":
                raise MemoryRejected("pii")
            if self.config.pii_policy == "redact":
                spans = [f for f in pii if f.start is not None]
                content = apply_redactions(content, spans) if spans else content
        return content, sensitivity

    async def _embed(self, text: str) -> tuple[float, ...] | None:
        if self._embedder is None:
            return None
        [vec] = await self._embedder.embed([text])
        return tuple(vec)

    async def remember(
        self,
        principal: Principal,
        kind: MemoryKind,
        content: str,
        *,
        namespace: str | None = None,
        key: str | None = None,
        tags: Sequence[str] = (),
        importance: float = 0.5,
        confidence: float = 0.8,
        source: MemorySource = MemorySource.INFERRED,
        origin: str | None = None,
        pinned: bool = False,
        ttl_days: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem:
        """Store (or reinforce / supersede) a memory. Raises ``MemoryRejected`` on unsafe content."""
        ns = namespace or user_namespace(principal.user_id)
        self.check_write(principal, ns)
        content = " ".join(content.split())[: self.config.max_content_chars]
        if not content:
            raise MemoryRejected("empty")
        keep_pii = source is MemorySource.EXPLICIT and kind is MemoryKind.PROFILE
        try:
            content, sensitivity = await self._screen(principal, content, keep_pii=keep_pii)
        except MemoryRejected as exc:
            self.metrics.increment("memory.rejected", tags={"reason": str(exc), "kind": kind.value})
            raise
        now = self.clock.now()
        ttl = ttl_days if ttl_days is not None else self.config.ttl_days.get(kind)
        tags = tuple(sorted({t.strip().lower() for t in tags if t.strip()}))[:20]
        embedding = await self._embed(content)
        draft = MemoryItem(
            memory_id=uuid.uuid4().hex,
            tenant_id=principal.tenant_id,
            namespace=ns,
            kind=kind,
            content=content,
            key=key,
            tags=tags,
            importance=importance,
            confidence=confidence,
            source=source,
            origin=origin,
            embedding=embedding,
            pinned=pinned,
            sensitivity=sensitivity,
            created_at=now,
            updated_at=now,
            expires_at=now + timedelta(days=ttl) if ttl else None,
            metadata=metadata or {},
        )
        existing = await self._match(draft)
        if existing is not None:
            stored = await self._merge(existing, draft)
        else:
            stored = await self.store.put(draft)
            self.metrics.increment("memory.written", tags={"kind": kind.value, "source": source.value})
        await self._associate(stored)
        return stored

    async def _match(self, draft: MemoryItem) -> MemoryItem | None:
        if draft.key is not None:
            return await self.store.find_by_key(draft.tenant_id, draft.namespace, draft.kind, draft.key)
        # Near-duplicate (same namespace + kind): cosine when embeddings exist, else exact text.
        if draft.embedding is not None:
            hits = await self.store.search(
                MemoryQuery(
                    tenant_id=draft.tenant_id,
                    namespaces=(draft.namespace,),
                    kinds=(draft.kind,),
                    embedding=draft.embedding,
                    limit=1,
                    min_score=self.config.dedupe_threshold,
                )
            )
            if hits:
                return hits[0].item
        hits = await self.store.search(
            MemoryQuery(
                tenant_id=draft.tenant_id,
                namespaces=(draft.namespace,),
                kinds=(draft.kind,),
                text=draft.content,
                limit=5,
            )
        )
        return next((h.item for h in hits if h.item.fingerprint == draft.fingerprint), None)

    async def _merge(self, existing: MemoryItem, draft: MemoryItem) -> MemoryItem:
        same = existing.fingerprint == draft.fingerprint or draft.key is None
        if same:
            # Reinforcement: seeing a memory again makes it stronger and more certain.
            merged = existing.model_copy(
                update={
                    "importance": min(1.0, max(existing.importance, draft.importance) + 0.05),
                    "confidence": max(existing.confidence, draft.confidence),
                    "updated_at": draft.updated_at,
                    "tags": tuple(sorted(set(existing.tags) | set(draft.tags))),
                    "pinned": existing.pinned or draft.pinned,
                    "source": MemorySource.EXPLICIT
                    if MemorySource.EXPLICIT in (existing.source, draft.source)
                    else existing.source,
                    "expires_at": draft.expires_at,
                }
            )
            self.metrics.increment("memory.reinforced", tags={"kind": existing.kind.value})
            return await self.store.put(merged)
        # Contradiction on the same key: an inferred guess never overrides what the user said.
        if existing.source is MemorySource.EXPLICIT and draft.source is MemorySource.INFERRED:
            self.metrics.increment("memory.conflict_kept_explicit", tags={"kind": existing.kind.value})
            return existing
        replacement = draft.model_copy(update={"supersedes": existing.memory_id, "created_at": existing.created_at})
        await self.store.put(replacement)
        await self.store.delete(existing.tenant_id, [existing.memory_id])
        if self.graph is not None:
            await self.graph.delete_node(existing.tenant_id, memory_node(existing.memory_id))
        self.metrics.increment("memory.superseded", tags={"kind": existing.kind.value})
        return replacement

    async def _associate(self, item: MemoryItem) -> None:
        if self.graph is None or not self.config.associative or not item.tags:
            return
        node = memory_node(item.memory_id)
        await self.graph.upsert_edges(
            [
                GraphEdge(
                    tenant_id=item.tenant_id, source=node, relation="about", target=entity_node(item.namespace, t)
                )
                for t in item.tags
            ]
            + [
                GraphEdge(
                    tenant_id=item.tenant_id,
                    source=entity_node(item.namespace, t),
                    relation="mentioned_in",
                    target=node,
                )
                for t in item.tags
            ]
        )

    # -- read path ---------------------------------------------------------------------------

    async def recall(
        self,
        principal: Principal,
        text: str | None = None,
        *,
        kinds: Sequence[MemoryKind] = (),
        namespaces: Sequence[str] = (),
        tags: Sequence[str] = (),
        key: str | None = None,
        limit: int | None = None,
        min_relevance: float | None = None,
        touch: bool = True,
    ) -> list[ScoredMemory]:
        n = limit or self.config.recall_limit
        now = self.clock.now()
        allowed = self.readable(principal, namespaces) if namespaces else self.readable(principal)
        if namespaces:
            allowed = tuple(ns for ns in allowed if ns in namespaces)
        embedding = await self._embed(text) if text else None
        query = MemoryQuery(
            tenant_id=principal.tenant_id,
            namespaces=allowed,
            kinds=tuple(kinds),
            text=text,
            embedding=embedding,
            tags=tuple(tags),
            key=key,
            limit=min(n * 3, 500),
            now=now,
        )
        floor = self.config.min_relevance if min_relevance is None else min_relevance
        w = self.config.relevance_weight
        ranked: list[ScoredMemory] = []
        for hit in await self.store.search(query):
            if text and hit.relevance < floor:
                continue
            strength = retention_strength(hit.item, now, half_life_days=self.config.half_life(hit.item.kind))
            score = (w * hit.relevance + (1 - w) * strength) if text else strength
            ranked.append(ScoredMemory(item=hit.item, score=round(score, 6), relevance=hit.relevance))
        ranked.sort(key=lambda s: (-s.score, s.item.memory_id))
        top = ranked[:n]
        if touch and top:
            await self.store.touch(principal.tenant_id, [s.item.memory_id for s in top], at=now)
        self.metrics.observe("memory.recall_hits", float(len(top)))
        return top

    async def forget(self, principal: Principal, memory_ids: Sequence[str]) -> int:
        """Explicit deletion (user request). Only items in namespaces the caller may write."""
        doomed = []
        for mid in memory_ids:
            item = await self.store.get(principal.tenant_id, mid)
            if item is None:
                continue
            self.check_write(principal, item.namespace)
            doomed.append(mid)
        n = await self.store.delete(principal.tenant_id, doomed)
        if self.graph is not None:
            for mid in doomed:
                await self.graph.delete_node(principal.tenant_id, memory_node(mid))
        self.metrics.increment("memory.forgotten", float(n), tags={"reason": "explicit"})
        return n


def memory_node(memory_id: str) -> str:
    return f"mem:{memory_id}"


def entity_node(namespace: str, entity: str) -> str:
    # Entities are namespaced: two users' "project x" are different nodes (no cross-user links).
    return f"ent:{namespace}:{entity.lower()}"
