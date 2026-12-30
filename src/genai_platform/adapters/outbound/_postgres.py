"""Postgres helpers (asyncpg, imported lazily). Schema: ``postgres/schema.py`` (applied by Alembic)."""

from __future__ import annotations

from typing import Any

PgPool = Any  # asyncpg.Pool; kept as Any so asyncpg stays an optional dependency

from genai_platform.adapters.outbound.postgres.schema import MIGRATIONS  # noqa: E402

SCHEMA_SQL = "\n".join(m.upgrade for m in MIGRATIONS)


async def create_pool(dsn: str, *, min_size: int = 1, max_size: int = 10) -> PgPool:
    import asyncpg

    # TODO(live-adapter): requires a reachable Postgres (docker compose up postgres).
    return await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size)


async def apply_schema(pool: PgPool, *, embedding_dims: int) -> None:
    """Apply every migration directly (tests / throwaway schemas). Production uses Alembic."""
    async with pool.acquire() as conn:
        for m in MIGRATIONS:
            await conn.execute(m.upgrade % {"dims": embedding_dims})
