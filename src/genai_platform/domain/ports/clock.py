"""Time source port. Injected everywhere so guards, leases and reapers are testable."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime:
        """Wall-clock time (UTC, tz-aware). Used for persisted expiry timestamps."""
        ...

    def monotonic(self) -> float:
        """Monotonic seconds. Used for deadlines and durations."""
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()
