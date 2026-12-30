"""Alembic environment. Connection URL resolution (first wins):

1. ``config.attributes["url"]`` (set by ``genai_platform...postgres.migrator``),
2. ``-x url=...`` on the alembic command line,
3. ``GENAI__POSTGRES__DSN`` / settings ``postgres.dsn``.

``-x schema=<name>`` (or ``config.attributes["schema"]``) targets a non-default schema, which the
integration tests use for throwaway schemas. Embedding dimension: ``attributes["dims"]`` /
``-x dims=`` / ``postgres.embedding_dimensions``.
"""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine, text

from genai_platform.adapters.outbound.postgres.migrations.env_url import sqlalchemy_url

config = context.config
xargs = context.get_x_argument(as_dictionary=True)


def _settings_value(attr: str) -> str:
    from genai_platform.bootstrap.settings import load_settings

    pg = load_settings().postgres
    return str(pg.dsn.get_secret_value() if attr == "dsn" else pg.embedding_dimensions)


url = sqlalchemy_url(config.attributes.get("url") or xargs.get("url") or _settings_value("dsn"))
schema = config.attributes.get("schema") or xargs.get("schema")
dims = int(config.attributes.get("dims") or xargs.get("dims") or _settings_value("dims"))
config.attributes["dims"] = dims


def run_migrations_offline() -> None:
    context.configure(url=url, literal_binds=True, version_table_schema=schema)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(url, future=True)
    with engine.connect() as connection:
        if schema:
            connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
            connection.execute(text(f'SET search_path TO "{schema}", public'))
            connection.commit()
        context.configure(connection=connection, version_table_schema=schema, transaction_per_migration=True)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
