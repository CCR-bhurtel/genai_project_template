"""Leases, rate limiting, queues, DLQ: in-memory and Redis (Lua via fakeredis) held to one contract."""

from __future__ import annotations

from typing import Any

import pytest

from genai_platform.adapters.outbound.leases.memory import InMemoryLeaseStore
from genai_platform.adapters.outbound.leases.redis.lease import RedisLeaseStore
from genai_platform.adapters.outbound.queue.memory import InMemoryDeadLetter, InMemoryQueue
from genai_platform.adapters.outbound.queue.redis_queue import RedisDeadLetter, RedisQueue
from genai_platform.adapters.outbound.ratelimit.memory import InMemoryRateLimiter
from genai_platform.adapters.outbound.ratelimit.redis.limiter import RedisRateLimiter
from genai_platform.domain.ports.clock import SystemClock
from genai_platform.testing import ManualClock
from tests.contract.suites import (
    DeadLetterContract,
    HeartbeatContract,
    LeaseContract,
    QueueContract,
    RateLimiterContract,
)


class TestInMemoryLease(LeaseContract):
    @pytest.fixture
    def port(self, clock: ManualClock) -> Any:
        return InMemoryLeaseStore(clock=clock)

    @pytest.fixture
    def advance(self, clock_advance: Any) -> Any:
        return clock_advance


class TestInMemoryLeaseHeartbeat(HeartbeatContract):
    @pytest.fixture
    def port(self) -> Any:
        return InMemoryLeaseStore(clock=SystemClock())


class TestRedisLease(LeaseContract):
    @pytest.fixture
    def port(self, redis: Any) -> Any:
        return RedisLeaseStore(redis)

    @pytest.fixture
    def advance(self, sleep_advance: Any) -> Any:
        return sleep_advance


class TestRedisLeaseHeartbeat(HeartbeatContract):
    @pytest.fixture
    def port(self, redis: Any) -> Any:
        return RedisLeaseStore(redis)


class TestInMemoryRateLimiter(RateLimiterContract):
    @pytest.fixture
    def port(self, clock: ManualClock) -> Any:
        return InMemoryRateLimiter(clock=clock)


class TestRedisRateLimiter(RateLimiterContract):
    @pytest.fixture
    def port(self, redis: Any, clock: ManualClock) -> Any:
        return RedisRateLimiter(redis, clock=clock)


class TestInMemoryQueue(QueueContract):
    @pytest.fixture
    def port(self, clock: ManualClock) -> Any:
        return InMemoryQueue(clock=clock)

    @pytest.fixture
    def advance(self, clock_advance: Any) -> Any:
        return clock_advance


class TestRedisQueue(QueueContract):
    @pytest.fixture
    def port(self, redis: Any, clock: ManualClock) -> Any:
        return RedisQueue(redis, clock=clock)

    @pytest.fixture
    def advance(self, clock_advance: Any) -> Any:
        return clock_advance


class TestInMemoryDLQ(DeadLetterContract):
    @pytest.fixture
    def port(self, clock: ManualClock) -> Any:
        return InMemoryDeadLetter(clock=clock)


class TestRedisDLQ(DeadLetterContract):
    @pytest.fixture
    def port(self, redis: Any, clock: ManualClock) -> Any:
        return RedisDeadLetter(redis, clock=clock)
