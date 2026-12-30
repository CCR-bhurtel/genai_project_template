"""Shared Redis helpers. ``redis`` is imported lazily so the package works without it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# redis-py's asyncio typing returns ``Awaitable[T] | T`` unions that do not compose under
# mypy --strict; adapters treat the client as ``Any`` at this single, documented boundary.
RedisClient = Any


def load_lua(package_file: str, name: str) -> str:
    return (Path(package_file).parent / "scripts" / name).read_text()


def create_redis(url: str) -> RedisClient:
    import redis.asyncio as redis_asyncio

    return redis_asyncio.from_url(url, decode_responses=True, health_check_interval=15)


def s(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)
