"""Retries with full / decorrelated jitter that honor ``Retry-After`` and the request deadline.

References: AWS Architecture Blog, "Exponential Backoff And Jitter" (full & decorrelated).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal, TypeVar

from genai_platform.application.guards.deadline import Deadline
from genai_platform.domain.errors import CircuitOpen, DomainError, ProviderError, QuotaExceeded

T = TypeVar("T")
Sleep = Callable[[float], Awaitable[None]]


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse ``Retry-After`` as delta-seconds or an HTTP-date. Returns seconds (>= 0) or None."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    current = now or datetime.now(UTC)
    return max(0.0, (when - current).total_seconds())


def full_jitter(attempt: int, *, base: float, cap: float, rng: random.Random) -> float:
    """``uniform(0, min(cap, base * 2**attempt))``."""
    return rng.uniform(0.0, min(cap, base * (2**attempt)))


def decorrelated_jitter(previous: float, *, base: float, cap: float, rng: random.Random) -> float:
    """``min(cap, uniform(base, previous * 3))``."""
    return min(cap, rng.uniform(base, max(base, previous * 3)))


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_seconds: float = 0.1
    max_delay_seconds: float = 5.0
    strategy: Literal["full", "decorrelated"] = "full"
    max_retry_after_seconds: float = 30.0


def retry_after_of(exc: BaseException) -> float | None:
    if isinstance(exc, ProviderError | QuotaExceeded):
        return exc.retry_after_seconds
    return None


class Retrier:
    def __init__(
        self,
        policy: RetryPolicy,
        *,
        sleep: Sleep = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.policy = policy
        self._sleep = sleep
        self._rng = rng or random.Random()

    def should_retry(self, exc: BaseException, attempt: int) -> bool:
        """``attempt`` is zero-based: the number of attempts already failed minus one."""
        if attempt + 1 >= self.policy.max_attempts:
            return False
        if isinstance(exc, CircuitOpen):
            return False  # fail fast; the router falls back to another model instead
        return isinstance(exc, DomainError) and exc.retryable

    def compute_delay(self, exc: BaseException, attempt: int, previous: float) -> float:
        p = self.policy
        if p.strategy == "decorrelated":
            delay = decorrelated_jitter(
                previous or p.base_delay_seconds, base=p.base_delay_seconds, cap=p.max_delay_seconds, rng=self._rng
            )
        else:
            delay = full_jitter(attempt, base=p.base_delay_seconds, cap=p.max_delay_seconds, rng=self._rng)
        hinted = retry_after_of(exc)
        if hinted is not None:
            # The server knows its own recovery time better than our backoff curve does.
            delay = max(delay, min(hinted, p.max_retry_after_seconds))
        return delay

    async def call(self, fn: Callable[[], Awaitable[T]], *, deadline: Deadline | None = None) -> T:
        attempt = 0
        previous = 0.0
        while True:
            try:
                return await fn()
            except DomainError as exc:
                if not self.should_retry(exc, attempt):
                    raise
                delay = self.compute_delay(exc, attempt, previous)
                if deadline is not None and delay >= deadline.remaining():
                    raise  # sleeping would blow the deadline: surface the real error now
                await self._sleep(delay)
                previous = delay
                attempt += 1
