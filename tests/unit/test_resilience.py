"""Retry/jitter, Retry-After parsing, circuit breaker, bulkheads."""

from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from genai_platform.adapters.outbound.leases.memory import InMemoryLeaseStore
from genai_platform.application.guards.deadline import Deadline
from genai_platform.application.resilience.bulkhead import Bulkhead, LeaseBackedBulkhead
from genai_platform.application.resilience.circuit_breaker import (
    BreakerConfig,
    BreakerState,
    CircuitBreaker,
    CircuitBreakerRegistry,
)
from genai_platform.application.resilience.retry_jitter import (
    Retrier,
    RetryPolicy,
    decorrelated_jitter,
    full_jitter,
    parse_retry_after,
)
from genai_platform.domain.errors import (
    BulkheadFull,
    CircuitOpen,
    ProviderError,
    ProviderRateLimited,
    ProviderRejected,
)
from genai_platform.testing import ManualClock


class TestRetryAfter:
    def test_seconds(self) -> None:
        assert parse_retry_after("7") == 7.0
        assert parse_retry_after(" 1.5 ") == 1.5
        assert parse_retry_after("-3") == 0.0

    def test_http_date(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        header = format_datetime(now + timedelta(seconds=30), usegmt=True)
        assert parse_retry_after(header, now=now) == pytest.approx(30.0)

    def test_garbage(self) -> None:
        assert parse_retry_after(None) is None
        assert parse_retry_after("soon") is None
        assert parse_retry_after("") is None


class TestJitter:
    def test_full_jitter_bounds(self) -> None:
        rng = random.Random(1)
        for attempt in range(8):
            d = full_jitter(attempt, base=0.1, cap=2.0, rng=rng)
            assert 0.0 <= d <= min(2.0, 0.1 * 2**attempt)

    def test_decorrelated_bounds(self) -> None:
        rng = random.Random(2)
        prev = 0.1
        for _ in range(50):
            prev = decorrelated_jitter(prev, base=0.1, cap=3.0, rng=rng)
            assert 0.1 <= prev <= 3.0


class TestRetrier:
    async def test_retries_retryable_then_succeeds(self) -> None:
        sleeps: list[float] = []

        async def sleep(d: float) -> None:
            sleeps.append(d)

        calls = 0

        async def fn() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise ProviderError("503")
            return "ok"

        r = Retrier(RetryPolicy(max_attempts=3, base_delay_seconds=0.01), sleep=sleep, rng=random.Random(0))
        assert await r.call(fn) == "ok"
        assert calls == 3 and len(sleeps) == 2

    async def test_honors_retry_after_over_jitter(self) -> None:
        sleeps: list[float] = []

        async def sleep(d: float) -> None:
            sleeps.append(d)

        attempts = iter([ProviderRateLimited("429", retry_after_seconds=4.0)])

        async def fn() -> str:
            exc = next(attempts, None)
            if exc:
                raise exc
            return "ok"

        r = Retrier(RetryPolicy(base_delay_seconds=0.01, max_delay_seconds=0.05), sleep=sleep)
        await r.call(fn)
        assert sleeps == [4.0]

    async def test_retry_after_is_capped(self) -> None:
        r = Retrier(RetryPolicy(max_retry_after_seconds=10))
        assert r.compute_delay(ProviderRateLimited("x", retry_after_seconds=3600), 0, 0) == 10

    async def test_terminal_and_circuit_open_not_retried(self) -> None:
        r = Retrier(RetryPolicy(max_attempts=5))
        assert not r.should_retry(ProviderRejected("400"), 0)
        assert not r.should_retry(CircuitOpen("k", 1.0), 0)

    async def test_never_sleeps_past_deadline(self) -> None:
        clock = ManualClock()
        r = Retrier(RetryPolicy(max_attempts=5), sleep=lambda d: asyncio.sleep(0))

        async def fn() -> str:
            raise ProviderRateLimited("429", retry_after_seconds=20)

        with pytest.raises(ProviderRateLimited):
            await r.call(fn, deadline=Deadline(5, clock=clock))


class TestCircuitBreaker:
    def make(self, clock: ManualClock) -> CircuitBreaker:
        return CircuitBreaker("std/fake/m", BreakerConfig(failure_threshold=3, recovery_seconds=10), clock=clock)

    def test_opens_after_threshold_then_half_open_then_closes(self) -> None:
        clock = ManualClock()
        cb = self.make(clock)
        for _ in range(3):
            cb.before_call()
            cb.on_failure(ProviderError("503"))
        assert cb.state is BreakerState.OPEN
        with pytest.raises(CircuitOpen) as ei:
            cb.before_call()
        assert ei.value.retry_after_seconds == pytest.approx(10)
        clock.advance(10)
        assert cb.state is BreakerState.HALF_OPEN
        cb.before_call()  # the single probe
        with pytest.raises(CircuitOpen):
            cb.before_call()  # concurrent probes rejected
        cb.on_success()
        assert cb.state is BreakerState.CLOSED

    def test_half_open_failure_reopens(self) -> None:
        clock = ManualClock()
        cb = self.make(clock)
        for _ in range(3):
            cb.on_failure(ProviderError("x"))
        clock.advance(10)
        cb.before_call()
        cb.on_failure(ProviderError("still down"))
        assert cb.state is BreakerState.OPEN

    def test_client_errors_do_not_trip(self) -> None:
        cb = self.make(ManualClock())
        for _ in range(10):
            cb.on_failure(ProviderRejected("400 bad request"))
        assert cb.state is BreakerState.CLOSED

    def test_success_resets_consecutive_failures(self) -> None:
        cb = self.make(ManualClock())
        cb.on_failure(ProviderError("x"))
        cb.on_failure(ProviderError("x"))
        cb.on_success()
        cb.on_failure(ProviderError("x"))
        assert cb.state is BreakerState.CLOSED

    def test_cancel_releases_half_open_probe(self) -> None:
        clock = ManualClock()
        cb = self.make(clock)
        for _ in range(3):
            cb.on_failure(ProviderError("x"))
        clock.advance(10)
        cb.before_call()
        cb.on_cancel()
        cb.before_call()  # probe slot available again

    def test_registry_isolates_tenant_tiers(self) -> None:
        reg = CircuitBreakerRegistry(BreakerConfig(failure_threshold=1), clock=ManualClock())
        reg.get("free", "openai", "gpt").on_failure(ProviderError("x"))
        assert reg.get("free", "openai", "gpt").state is BreakerState.OPEN
        assert reg.get("enterprise", "openai", "gpt").state is BreakerState.CLOSED
        assert reg.snapshot()["free/openai/gpt"] == "open"


class TestBulkhead:
    async def test_caps_concurrency_and_rejects_after_wait(self) -> None:
        bh = Bulkhead("b", max_concurrent=2, max_wait_seconds=0.05)
        release = asyncio.Event()
        peak = 0

        async def work() -> None:
            nonlocal peak
            async with bh.slot():
                peak = max(peak, bh.in_flight)
                await release.wait()

        tasks = [asyncio.create_task(work()) for _ in range(2)]
        await asyncio.sleep(0.01)
        with pytest.raises(BulkheadFull):
            async with bh.slot():
                pass
        release.set()
        await asyncio.gather(*tasks)
        assert peak == 2 and bh.in_flight == 0

    async def test_lease_backed_bulkhead_is_cluster_wide(self) -> None:
        store = InMemoryLeaseStore()
        a = LeaseBackedBulkhead(
            store, "llm", slots=1, owner_id="pod-a", ttl_seconds=5, heartbeat_seconds=1, max_wait_seconds=0.05
        )
        b = LeaseBackedBulkhead(
            store, "llm", slots=1, owner_id="pod-b", ttl_seconds=5, heartbeat_seconds=1, max_wait_seconds=0.05
        )
        async with a.slot():
            with pytest.raises(BulkheadFull):
                async with b.slot():
                    pass
        async with b.slot():  # released on exit
            pass
