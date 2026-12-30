"""Run the same contract suites against a real Redis: ``REDIS_URL=redis://localhost:6379/15``."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import pytest

from genai_platform.adapters.outbound._redis import create_redis
from genai_platform.adapters.outbound.cache.redis.exact_cache import RedisExactCache
from genai_platform.adapters.outbound.leases.redis.lease import RedisLeaseStore
from genai_platform.adapters.outbound.memory.redis_stm import RedisShortTermMemory
from genai_platform.adapters.outbound.queue.redis_queue import RedisQueue
from genai_platform.adapters.outbound.ratelimit.redis.limiter import RedisRateLimiter
from genai_platform.testing import ManualClock
from tests.contract.suites import (
    ExactCacheContract,
    HeartbeatContract,
    LeaseContract,
    QueueContract,
    RateLimiterContract,
    ShortTermMemoryContract,
)

pytestmark = [pytest.mark.integration, pytest.mark.skipif(not os.environ.get("REDIS_URL"), reason="REDIS_URL not set")]


@pytest.fixture
async def live() -> AsyncIterator[Any]:
    r = create_redis(os.environ["REDIS_URL"])
    await r.flushdb()
    yield r
    await r.flushdb()
    await r.aclose()


class TestLiveLease(LeaseContract):
    @pytest.fixture
    def port(self, live: Any) -> Any:
        return RedisLeaseStore(live)

    @pytest.fixture
    def advance(self, sleep_advance: Any) -> Any:
        return sleep_advance


class TestLiveHeartbeat(HeartbeatContract):
    @pytest.fixture
    def port(self, live: Any) -> Any:
        return RedisLeaseStore(live)


class TestLiveLimiter(RateLimiterContract):
    @pytest.fixture
    def port(self, live: Any, clock: ManualClock) -> Any:
        return RedisRateLimiter(live, clock=clock)


class TestLiveQueue(QueueContract):
    @pytest.fixture
    def port(self, live: Any, clock: ManualClock) -> Any:
        return RedisQueue(live, clock=clock)

    @pytest.fixture
    def advance(self, clock_advance: Any) -> Any:
        return clock_advance


class TestLiveCache(ExactCacheContract):
    @pytest.fixture
    def port(self, live: Any) -> Any:
        return RedisExactCache(live)


class TestLiveSTM(ShortTermMemoryContract):
    @pytest.fixture
    def port(self, live: Any) -> Any:
        return RedisShortTermMemory(live)
