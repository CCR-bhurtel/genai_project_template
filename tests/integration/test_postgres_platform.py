"""Whole platform on real Postgres (pgvector) + Redis, plus the Alembic migration roundtrip.

``PG_DSN=postgresql://genai:local-only@localhost:5432/genai REDIS_URL=redis://localhost:6379/0``.
Each test gets its own throwaway database, so it never touches application data.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from genai_platform.bootstrap.container import Container
from genai_platform.domain.models.memory import user_namespace
from genai_platform.domain.models.tenancy import Principal
from tests.conftest import SAMPLE_DOCS

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not (os.environ.get("PG_DSN") and os.environ.get("REDIS_URL")), reason="PG_DSN/REDIS_URL not set"
    ),
]

PG_ADAPTERS = {
    "vector": "pgvector",
    "lexical": "postgres",
    "episodic": "postgres",
    "outbox": "postgres",
    "ledger": "postgres",
    "reconciliation": "postgres",
    "audit": "postgres",
    "documents": "postgres",
    "prompts": "postgres",
    "feedback": "postgres",
    "approvals": "postgres",
    "eval_store": "postgres",
    "long_term_memory": "postgres",
}
REDIS_ADAPTERS = {k: "redis" for k in ("stm", "exact_cache", "rate_limiter", "lease", "queue", "dlq")}


def _with_db(dsn: str, db: str) -> str:
    parts = urlsplit(dsn)
    return urlunsplit(parts._replace(path=f"/{db}"))


@pytest.fixture
async def database() -> AsyncIterator[str]:
    asyncpg = pytest.importorskip("asyncpg")
    name = f"it_{uuid.uuid4().hex[:10]}"
    admin = await asyncpg.connect(os.environ["PG_DSN"])
    await admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield _with_db(os.environ["PG_DSN"], name)
    finally:
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


async def _tables(dsn: str) -> set[str]:
    import asyncpg

    conn = await asyncpg.connect(dsn)
    try:
        rows = await conn.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        return {r["tablename"] for r in rows}
    finally:
        await conn.close()


async def test_alembic_upgrade_downgrade_roundtrip(database: str, settings_factory: Callable[..., Any]) -> None:
    from genai_platform.bootstrap import migrate

    s = settings_factory(adapters=PG_ADAPTERS, postgres={"dsn": database, "schema_management": "alembic"})
    assert "0003_memory" in await migrate.upgrade(s)
    tables = await _tables(database)
    assert {"memories", "documents", "prompt_versions", "audit_log", "alembic_version"} <= tables
    await migrate.downgrade(s, "0002_platform")
    assert "memories" not in await _tables(database)
    await migrate.downgrade(s, "base")
    assert await _tables(database) <= {"alembic_version"}
    await migrate.upgrade(s)  # idempotent re-apply after a full downgrade
    assert "memories" in await _tables(database)


@pytest.fixture
async def pg_container(
    database: str, settings_factory: Callable[..., Any], make_container: Callable[..., Any]
) -> AsyncIterator[Container]:
    redis_url = os.environ["REDIS_URL"]
    s = settings_factory(
        adapters={**PG_ADAPTERS, **REDIS_ADAPTERS},
        postgres={"dsn": database, "schema_management": "auto"},
        redis={"url": redis_url},
    )
    import redis.asyncio as aioredis

    r = aioredis.from_url(redis_url)
    await r.flushdb()
    await r.aclose()
    c = await make_container(settings=s)
    try:
        yield c
    finally:
        await c.aclose()


ALICE = Principal(tenant_id="default", user_id="alice", groups=frozenset({"eng"}))


async def test_ingest_rag_and_index_generation_on_postgres(pg_container: Container) -> None:
    c = pg_container
    g0 = await c.ports.documents.generation("default")
    for d in SAMPLE_DOCS:
        await c.ingest.ingest(d)
    assert await c.ports.documents.generation("default") > g0
    ans = await c.rag.answer(ALICE, "How do redis leases block stale writers?")
    assert ans.grounded and ans.citations


async def test_memory_store_on_postgres(pg_container: Container) -> None:
    mem = pg_container.memory
    await mem.semantic.learn(ALICE, "Alice's team runs Redis 7 in production", tags=["redis"])
    await mem.profiles.set(ALICE, "timezone", "Europe/Berlin")
    hits = await mem.semantic.facts(ALICE, "which redis version does the team run")
    assert hits and "Redis 7" in hits[0].item.content
    assert (await mem.profiles.get(ALICE)).get("timezone") == "Europe/Berlin"
    report = await pg_container.compliance.erase_subject("default", "alice", actor="test")
    assert report.counts["memories"] >= 2
    assert await mem.core.store.list("default", user_namespace("alice")) == []


async def test_prompts_audit_feedback_and_evals_on_postgres(pg_container: Container) -> None:
    c = pg_container
    assert "rag.answer" in await c.ports.prompt_store.names()
    await c.ports.audit.write("test.event", tenant_id="default", data={"n": 1})
    await c.ports.audit.write("test.event", tenant_id="default", data={"n": 2})
    assert await c.ports.audit.verify_chain("default")

    v1 = await c.evals.import_rows(
        "smoke", [{"id": "a", "question": "q", "expected_doc_ids": ["d1"]}], kind="generic", actor="ci"
    )
    v2 = await c.evals.import_rows(
        "smoke", [{"id": "b", "question": "q2", "expected_doc_ids": ["d2"]}], kind="generic", actor="ci"
    )
    assert (v1.version, v2.version) == (1, 2)
    assert await c.evals.rollback("smoke", actor="ci") == 1
    assert (await c.evals.rows("smoke"))[0] == 1
