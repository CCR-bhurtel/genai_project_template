"""DSN -> SQLAlchemy URL (psycopg 3 driver). Kept importable without running ``env.py``."""

from __future__ import annotations


def sqlalchemy_url(dsn: str) -> str:
    for prefix in ("postgresql://", "postgres://"):
        if dsn.startswith(prefix):
            return "postgresql+psycopg://" + dsn[len(prefix) :]
    return dsn
