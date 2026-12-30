"""Programmatic Alembic runner (CLI ``genai-platform migrate``, the k8s migration Job, tests)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any


def _config(dsn: str, *, dims: int, schema: str | None = None) -> Any:
    from alembic.config import Config

    ini = Path(__file__).resolve().parents[5] / "alembic.ini"
    cfg = Config(str(ini)) if ini.exists() else Config()
    cfg.set_main_option("script_location", "genai_platform.adapters.outbound.postgres:migrations")
    cfg.attributes["url"] = dsn
    cfg.attributes["dims"] = dims
    if schema:
        cfg.attributes["schema"] = schema
    return cfg


class AlembicMigrator:
    def __init__(self, dsn: str, *, embedding_dims: int, schema: str | None = None) -> None:
        self._dsn = dsn
        self._dims = embedding_dims
        self._schema = schema

    async def upgrade(self, revision: str = "head") -> None:
        from alembic import command

        await asyncio.to_thread(command.upgrade, _config(self._dsn, dims=self._dims, schema=self._schema), revision)

    async def downgrade(self, revision: str) -> None:
        from alembic import command

        await asyncio.to_thread(command.downgrade, _config(self._dsn, dims=self._dims, schema=self._schema), revision)

    async def current(self) -> str | None:
        from alembic.runtime.migration import MigrationContext
        from sqlalchemy import create_engine, text

        from genai_platform.adapters.outbound.postgres.migrations.env_url import sqlalchemy_url

        def read() -> str | None:
            engine = create_engine(sqlalchemy_url(self._dsn))
            with engine.connect() as conn:
                if self._schema:
                    conn.execute(text(f'SET search_path TO "{self._schema}", public'))
                rev = MigrationContext.configure(
                    conn, opts={"version_table_schema": self._schema}
                ).get_current_revision()
            engine.dispose()
            return rev

        return await asyncio.to_thread(read)
