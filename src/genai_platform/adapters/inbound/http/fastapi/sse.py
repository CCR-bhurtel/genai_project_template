"""Server-Sent Events with heartbeats, disconnect detection and drain-aware termination.

The producer (use-case event stream) runs in a pump task feeding a bounded queue. The consumer
loop emits events, sends ``heartbeat`` events when idle (keeps proxies/LBs from cutting the
connection), polls ``is_disconnected`` and stops on server drain. In *every* exit path the pump
is cancelled and the producer generator is ``aclose()``d, which runs the use case's ``finally``
and settles partial token usage exactly once.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from genai_platform.domain.models.messages import StreamEvent, StreamEventKind
from genai_platform.domain.ports.telemetry import MetricsPort
from genai_platform.obs.metrics import SSE_HEARTBEATS

_END = object()


def format_sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'), default=str)}\n\n"


async def sse_stream(
    source: AsyncIterator[StreamEvent],
    *,
    is_disconnected: Callable[[], Awaitable[bool]],
    heartbeat_seconds: float = 15.0,
    poll_seconds: float = 1.0,
    should_stop: Callable[[], bool] = lambda: False,
    metrics: MetricsPort | None = None,
) -> AsyncIterator[str]:
    queue: asyncio.Queue[object] = asyncio.Queue(maxsize=64)

    async def pump() -> None:
        try:
            async for event in source:
                await queue.put(event)
        except Exception as exc:  # surfaced to the client as an error event
            await queue.put(exc)
        finally:
            aclose = getattr(source, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(_END)

    task = asyncio.create_task(pump(), name="sse-pump")
    last_sent = time.monotonic()
    tick = min(heartbeat_seconds, poll_seconds)
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=tick)
            except TimeoutError:
                if await is_disconnected():
                    return
                if should_stop():
                    yield format_sse("error", {"code": "server_draining", "retryable": True})
                    return
                if time.monotonic() - last_sent >= heartbeat_seconds:
                    yield format_sse(StreamEventKind.HEARTBEAT.value, {"ts": time.time()})
                    last_sent = time.monotonic()
                    if metrics is not None:
                        metrics.increment(SSE_HEARTBEATS)
                continue
            if item is _END:
                return
            if isinstance(item, Exception):
                yield format_sse("error", {"code": "internal_error", "retryable": True})
                return
            assert isinstance(item, StreamEvent)
            yield format_sse(item.kind.value, item.data)
            last_sent = time.monotonic()
            if item.kind in (StreamEventKind.DONE, StreamEventKind.ERROR):
                return
            if await is_disconnected():
                return
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
