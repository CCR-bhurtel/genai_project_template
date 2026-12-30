"""Neo4j graph memory (``neo4j`` driver, imported lazily). All nodes are tenant-scoped."""

from __future__ import annotations

import os
from collections.abc import Sequence

from genai_platform.domain.ports.memory import GraphEdge


class Neo4jGraphMemory:
    def __init__(
        self, *, uri: str = "bolt://localhost:7687", user_env: str = "NEO4J_USER", password_env: str = "NEO4J_PASSWORD"
    ) -> None:
        from neo4j import AsyncGraphDatabase

        # TODO(live-adapter): requires a running Neo4j and credentials.
        self._driver = AsyncGraphDatabase.driver(
            uri, auth=(os.environ.get(user_env, "neo4j"), os.environ.get(password_env, ""))
        )

    async def upsert_edges(self, edges: Sequence[GraphEdge]) -> int:
        async with self._driver.session() as session:
            for e in edges:
                await session.run(
                    "MERGE (a:Entity {tenant: $t, name: $s}) MERGE (b:Entity {tenant: $t, name: $d}) "
                    "MERGE (a)-[:REL {type: $r}]->(b)",
                    t=e.tenant_id,
                    s=e.source,
                    d=e.target,
                    r=e.relation,
                )
        return len(edges)

    async def neighbors(self, tenant_id: str, node: str, *, depth: int = 1) -> list[GraphEdge]:
        query = (
            f"MATCH p=(a:Entity {{tenant: $t, name: $n}})-[:REL*1..{int(depth)}]->(:Entity) "
            "UNWIND relationships(p) AS r RETURN DISTINCT startNode(r).name AS s, r.type AS rel, endNode(r).name AS d"
        )
        async with self._driver.session() as session:
            result = await session.run(query, t=tenant_id, n=node)
            return [
                GraphEdge(tenant_id=tenant_id, source=r["s"], relation=r["rel"], target=r["d"]) async for r in result
            ]

    async def delete_node(self, tenant_id: str, node: str) -> int:
        async with self._driver.session() as session:
            result = await session.run(
                "MATCH (a:Entity {tenant: $t, name: $n}) OPTIONAL MATCH (a)-[r]-() "
                "WITH a, count(r) AS n DETACH DELETE a RETURN n",
                t=tenant_id,
                n=node,
            )
            record = await result.single()
            return int(record["n"]) if record else 0
