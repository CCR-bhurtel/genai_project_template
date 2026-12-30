"""Schema migrations for whichever durable backend is configured.

Only Postgres needs migrations today (Alembic). Other backends (SQLite eval store, Redis,
in-memory) create what they need themselves, so ``migrate`` is a no-op for them. A new SQL
backend plugs in here without touching the application layer.
"""

from __future__ import annotations

from genai_platform.bootstrap.settings import Settings, needs_real_postgres


def _migrator(settings: Settings) -> object | None:
    if not needs_real_postgres(settings):
        return None
    from genai_platform.adapters.outbound.postgres.migrator import AlembicMigrator

    pg = settings.postgres
    return AlembicMigrator(pg.dsn.get_secret_value(), embedding_dims=pg.embedding_dimensions)


async def upgrade(settings: Settings, revision: str = "head") -> str:
    m = _migrator(settings)
    if m is None:
        return "no SQL backend selected: nothing to migrate"
    await m.upgrade(revision)  # type: ignore[attr-defined]
    return f"upgraded to {await m.current()}"  # type: ignore[attr-defined]


async def downgrade(settings: Settings, revision: str) -> str:
    m = _migrator(settings)
    if m is None:
        return "no SQL backend selected"
    await m.downgrade(revision)  # type: ignore[attr-defined]
    return f"downgraded to {await m.current()}"  # type: ignore[attr-defined]


async def current(settings: Settings) -> str:
    m = _migrator(settings)
    if m is None:
        return "no SQL backend selected"
    return str(await m.current())  # type: ignore[attr-defined]
