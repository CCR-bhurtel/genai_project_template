"""Forgetting: decay, expiry, capacity and erasure.

Forgetting is a feature, not data loss: stale or weak memories make recall noisy and keep
personal data longer than needed. Four mechanisms:

1. **Expiry**   — per-kind TTL (``ttl_days``), e.g. episodes 1 year, summaries 90 days.
2. **Decay**    — retention strength ``importance * 0.5^(age/half_life) + rehearsal`` below
                  ``forget_threshold`` removes the item (recall refreshes it; pinned never decays).
3. **Capacity** — beyond ``max_items_per_namespace`` the weakest unpinned items are evicted.
4. **Erasure**  — ``forget_user`` drops a user's whole namespace and graph nodes (right to erasure);
                  ``forget_about`` deletes everything matching a topic ("forget what I said about X").
"""

from __future__ import annotations

from dataclasses import dataclass, field

from genai_platform.application.memory.core import MemoryCore, memory_node
from genai_platform.domain.models.memory import MemoryItem, retention_strength, user_namespace
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.telemetry import AuditLogPort


@dataclass
class ForgettingReport:
    expired: int = 0
    decayed: int = 0
    evicted: int = 0
    namespaces: int = 0
    by_namespace: dict[str, int] = field(default_factory=dict)


class ForgettingService:
    def __init__(self, core: MemoryCore, *, audit: AuditLogPort | None = None, page_size: int = 500) -> None:
        self.core = core
        self._audit = audit
        self._page = page_size

    async def _all(self, tenant_id: str, namespace: str) -> list[MemoryItem]:
        out: list[MemoryItem] = []
        offset = 0
        while True:
            page = await self.core.store.list(tenant_id, namespace, limit=self._page, offset=offset)
            out.extend(page)
            if len(page) < self._page:
                return out
            offset += self._page

    async def _delete(self, tenant_id: str, ids: list[str]) -> int:
        if not ids:
            return 0
        n = await self.core.store.delete(tenant_id, ids)
        if self.core.graph is not None:
            for mid in ids:
                await self.core.graph.delete_node(tenant_id, memory_node(mid))
        return n

    async def sweep(self, *, tenant_id: str | None = None) -> ForgettingReport:
        cfg = self.core.config
        now = self.core.clock.now()
        report = ForgettingReport(expired=await self.core.store.purge_expired(now, tenant_id=tenant_id))
        for tenant, ns in await self.core.store.namespaces(tenant_id):
            report.namespaces += 1
            items = await self._all(tenant, ns)
            scored = [(retention_strength(i, now, half_life_days=cfg.half_life(i.kind)), i) for i in items]
            weak = [i.memory_id for s, i in scored if not i.pinned and s < cfg.forget_threshold]
            decayed = await self._delete(tenant, weak)
            weak_ids = set(weak)
            survivors = sorted(((s, i) for s, i in scored if i.memory_id not in weak_ids), key=lambda t: t[0])
            overflow = len(survivors) - cfg.max_items_per_namespace
            evict = [i.memory_id for _, i in survivors if not i.pinned][: max(0, overflow)]
            evicted = await self._delete(tenant, evict)
            report.decayed += decayed
            report.evicted += evicted
            if decayed or evicted:
                report.by_namespace[f"{tenant}/{ns}"] = decayed + evicted
        m = self.core.metrics
        m.increment("memory.forgotten", float(report.expired), tags={"reason": "expired"})
        m.increment("memory.forgotten", float(report.decayed), tags={"reason": "decay"})
        m.increment("memory.forgotten", float(report.evicted), tags={"reason": "capacity"})
        return report

    async def forget_user(self, tenant_id: str, user_id: str, *, actor: str) -> int:
        ns = user_namespace(user_id)
        items = await self._all(tenant_id, ns)
        if self.core.graph is not None:
            for i in items:
                await self.core.graph.delete_node(tenant_id, memory_node(i.memory_id))
                for t in i.tags:
                    await self.core.graph.delete_node(tenant_id, f"ent:{ns}:{t}")
        n = await self.core.store.delete_namespace(tenant_id, ns)
        if self._audit is not None:
            await self._audit.write("memory.user_forgotten", tenant_id=tenant_id, data={"actor": actor, "items": n})
        return n

    async def forget_about(self, principal: Principal, topic: str, *, min_relevance: float = 0.5) -> int:
        """User-facing "forget what you know about X" within the caller's own namespace."""
        hits = await self.core.recall(
            principal,
            topic,
            namespaces=[user_namespace(principal.user_id)],
            limit=100,
            min_relevance=min_relevance,
            touch=False,
        )
        return await self.core.forget(principal, [h.item.memory_id for h in hits])
