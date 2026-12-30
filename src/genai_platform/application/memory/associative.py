"""Associative memory: a namespaced link graph between memories and entities, with spreading
activation so recalling "Redis" also surfaces memories linked through "leases" or "fencing".

Nodes: ``mem:<id>`` (a stored memory) and ``ent:<namespace>:<name>`` (an entity/topic). The
core links every tagged memory to its tags automatically; ``link`` adds explicit relations.
"""

from __future__ import annotations

from collections.abc import Sequence

from genai_platform.application.memory.core import MemoryCore, entity_node, memory_node
from genai_platform.domain.models.memory import ScoredMemory, user_namespace
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.memory import GraphEdge, GraphMemoryPort


class AssociativeMemory:
    def __init__(self, core: MemoryCore, graph: GraphMemoryPort) -> None:
        self.core = core
        self.graph = graph

    async def link(self, principal: Principal, a: str, relation: str, b: str, *, namespace: str | None = None) -> None:
        ns = namespace or user_namespace(principal.user_id)
        self.core.check_write(principal, ns)
        rel = relation.strip().lower().replace(" ", "_")[:64]
        na, nb = entity_node(ns, a), entity_node(ns, b)
        await self.graph.upsert_edges(
            [
                GraphEdge(tenant_id=principal.tenant_id, source=na, relation=rel, target=nb),
                GraphEdge(tenant_id=principal.tenant_id, source=nb, relation=f"inverse_{rel}", target=na),
            ]
        )

    async def related(self, principal: Principal, entity: str, *, depth: int = 1) -> list[tuple[str, str, str]]:
        ns = user_namespace(principal.user_id)
        prefix = entity_node(ns, "")
        edges = await self.graph.neighbors(principal.tenant_id, entity_node(ns, entity), depth=depth)
        return [
            (e.source.removeprefix(prefix), e.relation, e.target.removeprefix(prefix))
            for e in edges
            if e.source.startswith(prefix) and e.target.startswith(prefix)
        ]

    async def spread(
        self, principal: Principal, seeds: Sequence[ScoredMemory], *, depth: int = 2, decay: float = 0.5, limit: int = 5
    ) -> list[ScoredMemory]:
        """Memories reachable from ``seeds`` via shared entities, scored ``seed * decay^hops``."""
        readable = set(self.core.readable(principal))
        seen = {s.item.memory_id for s in seeds}
        activation: dict[str, float] = {}
        for seed in seeds:
            frontier = {memory_node(seed.item.memory_id): seed.score}
            for _ in range(depth):
                nxt: dict[str, float] = {}
                for node, act in frontier.items():
                    for e in await self.graph.neighbors(principal.tenant_id, node, depth=1):
                        a = act * decay
                        if a > nxt.get(e.target, 0.0):
                            nxt[e.target] = a
                frontier = nxt
                for node, act in nxt.items():
                    if node.startswith("mem:"):
                        mid = node[4:]
                        if mid not in seen:
                            activation[mid] = max(activation.get(mid, 0.0), act)
        out: list[ScoredMemory] = []
        for mid, act in sorted(activation.items(), key=lambda kv: -kv[1]):
            item = await self.core.store.get(principal.tenant_id, mid)
            if item is not None and item.namespace in readable:
                out.append(ScoredMemory(item=item, score=round(act, 6), relevance=0.0))
            if len(out) >= limit:
                break
        return out
