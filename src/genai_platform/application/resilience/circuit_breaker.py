"""Per-``(tenant_tier, provider, model)`` circuit breakers.

Keying by tenant tier isolates noisy free-tier traffic from paid tiers sharing a provider, and
keying by model lets one degraded model fail over while siblings stay healthy.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from genai_platform.domain.errors import CircuitOpen, DomainError, ProviderRejected
from genai_platform.domain.ports.clock import Clock, SystemClock

T = TypeVar("T")


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class BreakerConfig:
    failure_threshold: int = 5
    recovery_seconds: float = 30.0
    half_open_max_calls: int = 1
    success_threshold: int = 1


def counts_as_failure(exc: BaseException) -> bool:
    """Only upstream health problems trip the breaker; caller mistakes (4xx) do not."""
    if isinstance(exc, ProviderRejected):
        return False
    if isinstance(exc, DomainError):
        return exc.retryable
    return isinstance(exc, TimeoutError | ConnectionError)


class CircuitBreaker:
    def __init__(self, key: str, config: BreakerConfig, *, clock: Clock | None = None) -> None:
        self.key = key
        self.config = config
        self._clock = clock or SystemClock()
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._successes = 0
        self._opened_at = 0.0
        self._half_open_inflight = 0

    @property
    def state(self) -> BreakerState:
        if self._state is BreakerState.OPEN and self._elapsed() >= self.config.recovery_seconds:
            self._state = BreakerState.HALF_OPEN
            self._half_open_inflight = 0
            self._successes = 0
        return self._state

    def _elapsed(self) -> float:
        return self._clock.monotonic() - self._opened_at

    def before_call(self) -> None:
        state = self.state
        if state is BreakerState.OPEN:
            raise CircuitOpen(self.key, max(0.0, self.config.recovery_seconds - self._elapsed()))
        if state is BreakerState.HALF_OPEN:
            if self._half_open_inflight >= self.config.half_open_max_calls:
                raise CircuitOpen(self.key, self.config.recovery_seconds)
            self._half_open_inflight += 1

    def on_success(self) -> None:
        if self._state is BreakerState.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)
            self._successes += 1
            if self._successes >= self.config.success_threshold:
                self._close()
        else:
            self._failures = 0

    def on_failure(self, exc: BaseException) -> None:
        if self._state is BreakerState.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)
            if counts_as_failure(exc):
                self._open()
            return
        if not counts_as_failure(exc):
            return
        self._failures += 1
        if self._failures >= self.config.failure_threshold:
            self._open()

    def on_cancel(self) -> None:
        """The call was abandoned (client disconnect): release a half-open probe slot."""
        if self._state is BreakerState.HALF_OPEN:
            self._half_open_inflight = max(0, self._half_open_inflight - 1)

    def _open(self) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock.monotonic()
        self._failures = 0

    def _close(self) -> None:
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._successes = 0

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        self.before_call()
        try:
            result = await fn()
        except BaseException as exc:
            if isinstance(exc, Exception):
                self.on_failure(exc)
            else:
                self.on_cancel()
            raise
        self.on_success()
        return result


class CircuitBreakerRegistry:
    def __init__(self, config: BreakerConfig, *, clock: Clock | None = None) -> None:
        self._config = config
        self._clock = clock
        self._breakers: dict[tuple[str, str, str], CircuitBreaker] = {}

    def get(self, tenant_tier: str, provider: str, model: str) -> CircuitBreaker:
        key = (tenant_tier, provider, model)
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker("/".join(key), self._config, clock=self._clock)
            self._breakers[key] = breaker
        return breaker

    def snapshot(self) -> dict[str, str]:
        return {b.key: b.state.value for b in self._breakers.values()}
