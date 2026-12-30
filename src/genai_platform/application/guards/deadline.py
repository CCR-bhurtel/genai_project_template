"""Request deadlines with separate connect / time-to-first-token / inter-chunk read / total budgets.

* connect: enforced by the transport adapter (e.g. ``httpx.Timeout(connect=...)``).
* ttft: max wait for the *first* streamed chunk (cold models, queueing at the provider).
* read: max gap *between* chunks (stalled streams that never finish).
* total: wall-clock budget for the whole call including retries.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from genai_platform.domain.errors import DeadlineExceeded, FirstTokenTimeout, ReadTimeout
from genai_platform.domain.ports.clock import Clock, SystemClock


@dataclass(frozen=True)
class DeadlinePolicy:
    connect_seconds: float = 3.0
    ttft_seconds: float = 15.0
    read_seconds: float = 30.0
    total_seconds: float = 90.0


class Deadline:
    def __init__(self, seconds: float, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._expires = self._clock.monotonic() + seconds

    def remaining(self) -> float:
        return max(0.0, self._expires - self._clock.monotonic())

    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def check(self) -> None:
        if self.expired():
            raise DeadlineExceeded("request deadline exceeded")

    def bound(self, seconds: float) -> float:
        """Clamp a per-phase timeout so it never outlives the overall deadline."""
        return min(seconds, self.remaining())


async def guard_stream[T](source: AsyncIterator[T], policy: DeadlinePolicy, deadline: Deadline) -> AsyncIterator[T]:
    """Re-yield ``source`` enforcing TTFT, inter-chunk read, and total deadlines.

    The upstream iterator is always closed (``aclose``) so the provider connection is released
    on timeout *and* when the consumer stops early (client disconnect).
    """
    first = True
    try:
        while True:
            phase = policy.ttft_seconds if first else policy.read_seconds
            timeout = deadline.bound(phase)
            if timeout <= 0:
                raise DeadlineExceeded("request deadline exceeded while streaming")
            try:
                item = await asyncio.wait_for(anext(source), timeout=timeout)
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                if deadline.expired():
                    raise DeadlineExceeded("request deadline exceeded while streaming") from exc
                raise (FirstTokenTimeout if first else ReadTimeout)(
                    f"no chunk within {phase:.1f}s ({'ttft' if first else 'read'})"
                ) from exc
            first = False
            yield item
    finally:
        aclose = getattr(source, "aclose", None)
        if aclose is not None:
            await aclose()
