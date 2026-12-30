"""Postgres/pgvector adapters against a real database: ``PG_DSN=postgresql://genai:local-only@localhost:5432/genai``.

Uses a throwaway schema so it never touches application tables.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest

from tests.contract.suites import UsageLedgerContract, VectorStoreContract

pytestmark = [pytest.mark.integration, pytest.mark.skipif(not os.environ.get("PG_DSN"), reason="PG_DSN not set")]


@pytest.fixture
async def pool() -> AsyncIterator[Any]:
    asyncpg = pytest.importorskip("asyncpg")
    from genai_platform.adapters.outbound._postgres import apply_schema

    schema = f"t_{uuid.uuid4().hex[:8]}"
    admin = await asyncpg.connect(os.environ["PG_DSN"])
    await admin.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await admin.execute(f"CREATE SCHEMA {schema}")
    p = await asyncpg.create_pool(os.environ["PG_DSN"], server_settings={"search_path": f"{schema},public"})
    await apply_schema(p, embedding_dims=2)
    yield p
    await p.close()
    await admin.execute(f"DROP SCHEMA {schema} CASCADE")
    await admin.close()


class TestPostgresLedger(UsageLedgerContract):
    @pytest.fixture
    def port(self, pool: Any) -> Any:
        from genai_platform.adapters.outbound.ledger.postgres_ledger import PostgresUsageLedger

        return PostgresUsageLedger(pool)


class TestPgVector(VectorStoreContract):
    @pytest.fixture
    def port(self, pool: Any) -> Any:
        from genai_platform.adapters.outbound.vector.pgvector import PgVectorStore

        return PgVectorStore(pool)
