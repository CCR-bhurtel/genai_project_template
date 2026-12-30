"""Contract fixtures: a fresh fakeredis per test, and clock helpers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import fakeredis
import pytest

from genai_platform.testing import ManualClock


@pytest.fixture
async def redis() -> AsyncIterator[Any]:
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    yield client
    await client.flushall()
    await client.aclose()


@pytest.fixture
def clock_advance(clock: ManualClock) -> Callable[[float], Awaitable[None]]:
    async def advance(seconds: float) -> None:
        clock.advance(seconds)

    return advance


@pytest.fixture
def sleep_advance() -> Callable[[float], Awaitable[None]]:
    async def advance(seconds: float) -> None:
        await asyncio.sleep(seconds)

    return advance
