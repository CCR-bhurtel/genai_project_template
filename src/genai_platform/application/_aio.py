"""Async-iterator helpers shared by application services."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any


@contextlib.asynccontextmanager
async def closing_iter[T](it: AsyncIterator[T]) -> AsyncIterator[AsyncIterator[T]]:
    """Like :func:`contextlib.aclosing` but typed for ``AsyncIterator`` ports.

    Closing nested async generators deterministically matters: when an SSE client disconnects the
    outermost generator is closed, and every inner one must run its ``finally`` (usage settlement,
    breaker bookkeeping, connection release) *now*, not at garbage collection.
    """
    try:
        yield it
    finally:
        aclose: Any = getattr(it, "aclose", None)
        if aclose is not None:
            await aclose()
