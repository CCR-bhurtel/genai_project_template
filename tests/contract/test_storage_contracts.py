"""Caches, vector/lexical stores, short-term memory, usage ledger."""

from __future__ import annotations

from typing import Any

import pytest

from genai_platform.adapters.outbound.cache.memory import InMemoryExactCache, InMemorySemanticCache
from genai_platform.adapters.outbound.cache.redis.exact_cache import RedisExactCache
from genai_platform.adapters.outbound.cache.redis.semantic_cache import RedisSemanticCache
from genai_platform.adapters.outbound.ledger.memory import InMemoryUsageLedger
from genai_platform.adapters.outbound.memory.in_memory import InMemoryShortTermMemory
from genai_platform.adapters.outbound.memory.redis_stm import RedisShortTermMemory
from genai_platform.adapters.outbound.vector.bm25_memory import InMemoryLexicalStore
from genai_platform.adapters.outbound.vector.memory import InMemoryVectorStore
from genai_platform.testing import ManualClock
from tests.contract.suites import (
    ExactCacheContract,
    LexicalStoreContract,
    SemanticCacheContract,
    ShortTermMemoryContract,
    UsageLedgerContract,
    VectorStoreContract,
)


class TestInMemoryExactCache(ExactCacheContract):
    @pytest.fixture
    def port(self, clock: ManualClock) -> Any:
        return InMemoryExactCache(clock=clock)

    async def test_ttl_expiry(self, port: Any, clock: ManualClock) -> None:
        from tests.contract.suites import SCOPE

        await port.set(SCOPE, "k", "v", ttl_seconds=10)
        clock.advance(11)
        assert await port.get(SCOPE, "k") is None


class TestRedisExactCache(ExactCacheContract):
    @pytest.fixture
    def port(self, redis: Any) -> Any:
        return RedisExactCache(redis)


class TestInMemorySemanticCache(SemanticCacheContract):
    @pytest.fixture
    def port(self, clock: ManualClock) -> Any:
        return InMemorySemanticCache(clock=clock)


class TestRedisSemanticCache(SemanticCacheContract):
    @pytest.fixture
    def port(self, redis: Any) -> Any:
        return RedisSemanticCache(redis)


class TestInMemoryVectorStore(VectorStoreContract):
    @pytest.fixture
    def port(self) -> Any:
        return InMemoryVectorStore()


class TestInMemoryLexicalStore(LexicalStoreContract):
    @pytest.fixture
    def port(self) -> Any:
        return InMemoryLexicalStore()


class TestInMemorySTM(ShortTermMemoryContract):
    @pytest.fixture
    def port(self) -> Any:
        return InMemoryShortTermMemory()


class TestRedisSTM(ShortTermMemoryContract):
    @pytest.fixture
    def port(self, redis: Any) -> Any:
        return RedisShortTermMemory(redis)


class TestInMemoryLedger(UsageLedgerContract):
    @pytest.fixture
    def port(self) -> Any:
        return InMemoryUsageLedger()
