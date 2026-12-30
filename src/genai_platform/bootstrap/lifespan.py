"""Process lifecycle: readiness drain on SIGTERM, in-flight tracking, telemetry flush.

Kubernetes shutdown timeline (terminationGracePeriodSeconds = G)::

    t=0      SIGTERM -> draining=True -> /readyz returns 503 (endpoints controller removes pod)
    t=0..D   keep serving: the LB may still route for a few seconds (D = readiness_drain_delay)
    t=D      hand SIGTERM to uvicorn: stop accepting, let in-flight requests finish;
             open SSE streams receive a terminal ``server_draining`` event and settle usage
    t<G-B    lifespan shutdown: wait for in-flight, flush telemetry exporters, close pools
             (B = drain_buffer_seconds safety margin before SIGKILL)

``/livez`` keeps returning 200 throughout: the process is healthy, just leaving.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from types import FrameType
from typing import Any

import structlog

from genai_platform.bootstrap.container import Container, build_container
from genai_platform.bootstrap.settings import load_settings

log = structlog.get_logger(__name__)


class DrainState:
    def __init__(self) -> None:
        self.draining = False
        self.inflight = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._listeners: list[Callable[[], None]] = []

    def start(self) -> None:
        if not self.draining:
            self.draining = True
            for cb in self._listeners:
                cb()

    def on_drain(self, cb: Callable[[], None]) -> None:
        self._listeners.append(cb)

    def enter(self) -> None:
        self.inflight += 1
        self._idle.clear()

    def exit(self) -> None:
        self.inflight -= 1
        if self.inflight <= 0:
            self.inflight = 0
            self._idle.set()

    async def wait_idle(self, timeout: float) -> bool:  # noqa: ASYNC109
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=timeout)
            return True
        except TimeoutError:
            return False


def install_sigterm_drain(drain: DrainState, *, delay_seconds: float) -> Callable[[], None]:
    """Chain a SIGTERM handler in front of the server's own (uvicorn's ``handle_exit``).

    Returns a function restoring the previous handler. No-op off the main thread (TestClient).
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    loop = asyncio.get_running_loop()
    previous = signal.getsignal(signal.SIGTERM)

    def handler(signum: int, frame: FrameType | None) -> None:
        log.info("sigterm_received", delay_seconds=delay_seconds)
        drain.start()
        if callable(previous):
            loop.call_later(delay_seconds, previous, signum, frame)

    signal.signal(signal.SIGTERM, handler)

    def restore() -> None:
        signal.signal(signal.SIGTERM, previous)

    return restore


def create_lifespan(
    container_factory: Callable[[], Awaitable[Container]] | None = None,
) -> Callable[[Any], contextlib.AbstractAsyncContextManager[None]]:
    @contextlib.asynccontextmanager
    async def lifespan(app: Any) -> AsyncIterator[None]:
        container: Container = getattr(app.state, "container", None) or await (
            container_factory() if container_factory else build_container(load_settings())
        )
        app.state.container = container
        drain: DrainState = getattr(app.state, "drain", None) or DrainState()
        app.state.drain = drain
        cfg = container.settings.app
        restore = install_sigterm_drain(drain, delay_seconds=cfg.readiness_drain_delay_seconds)
        log.info("startup_complete", environment=cfg.environment)
        try:
            yield
        finally:
            drain.start()
            budget = max(
                0.0, cfg.termination_grace_seconds - cfg.drain_buffer_seconds - cfg.readiness_drain_delay_seconds
            )
            idle = await drain.wait_idle(timeout=budget)
            if not idle:
                log.warning("drain_timeout", inflight=drain.inflight)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    container.ports.tracer.flush(timeout_seconds=min(5.0, cfg.drain_buffer_seconds)),
                    timeout=cfg.drain_buffer_seconds,
                )
            await container.aclose()
            restore()
            log.info("shutdown_complete")

    return lifespan
