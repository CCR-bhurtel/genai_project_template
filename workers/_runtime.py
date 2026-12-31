"""Shared worker bootstrap: settings, logging, container, signal-driven graceful shutdown."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from typing import Protocol

import structlog

from genai_platform.bootstrap.container import Container, build_container
from genai_platform.bootstrap.settings import Settings, load_settings
from genai_platform.obs.logging import configure_logging

log = structlog.get_logger("worker")


class _Drainable(Protocol):
    def drain(self) -> None: ...


def drain_all(runners: Iterable[_Drainable]) -> None:
    """Stop claiming new jobs on every runner; in-flight jobs finish (or checkpoint) within grace."""
    for r in runners:
        r.drain()


async def boot(name: str) -> tuple[Settings, Container]:
    settings = load_settings()
    configure_logging(
        level=settings.app.log_level,
        json=settings.app.log_json,
        redact_fields=settings.redaction.fields,
        redact_patterns=settings.redaction.patterns,
    )
    container = await build_container(settings)
    _serve_metrics(container, name)
    log.info("worker_started", worker=name, environment=settings.app.environment)
    return settings, container


def _serve_metrics(container: Container, name: str) -> None:
    """Workers have no HTTP API, so expose the Prometheus registry on ``$WORKER_METRICS_PORT``
    (default 9100, ``0`` disables) for scraping. Only when ``adapters.metrics`` is prometheus."""
    registry = getattr(container.ports.metrics, "registry", None)
    port = int(os.environ.get("WORKER_METRICS_PORT", "9100"))
    if registry is None or port == 0:
        return
    from prometheus_client import start_http_server

    start_http_server(port, registry=registry)
    log.info("worker_metrics_listening", worker=name, port=port)


async def run_until_signal(
    name: str,
    body: Callable[[Container, asyncio.Event], Coroutine[object, object, None]],
    *,
    on_stop: Callable[[], None] | None = None,
) -> None:
    """Run ``body`` until SIGTERM/SIGINT, then give it ``grace - buffer`` seconds to finish
    (checkpoint, requeue) before cancelling hard. Telemetry is flushed last."""
    settings, container = await boot(name)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def request_stop() -> None:
        if not stop.is_set():
            log.info("worker_stopping", worker=name)
            stop.set()
            if on_stop is not None:
                on_stop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, request_stop)
    task: asyncio.Task[None] = asyncio.create_task(body(container, stop))
    stop_wait = asyncio.create_task(stop.wait())
    await asyncio.wait({task, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
    stop_wait.cancel()
    grace = settings.app.termination_grace_seconds - settings.app.drain_buffer_seconds
    done, _ = await asyncio.wait({task}, timeout=grace)
    if not done:
        log.warning("worker_forced_cancel", worker=name, grace_seconds=grace)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
    with contextlib.suppress(Exception):
        await asyncio.wait_for(container.ports.tracer.flush(), timeout=settings.app.drain_buffer_seconds)
    await container.aclose()
    log.info("worker_stopped", worker=name)
    if done:
        task.result()  # propagate startup or processing failures after cleanup


async def periodic(stop: asyncio.Event, interval_seconds: float, fn: Callable[[], Awaitable[None]]) -> None:
    while not stop.is_set():
        try:
            await fn()
        except Exception:
            log.exception("periodic_task_failed")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)


async def leader_loop(
    container: Container,
    stop: asyncio.Event,
    *,
    name: str,
    interval_seconds: float,
    fn: Callable[[Callable[[], None]], Awaitable[None]],
) -> None:
    """Run ``fn(ensure_held)`` every ``interval_seconds`` on exactly one replica (leader lease).

    ``ensure_held`` raises if leadership was lost mid-run, so long sweeps stop promptly."""
    import functools
    import os

    from genai_platform.domain.ports.lease import LeaseHeartbeat

    s = container.settings.leases
    owner = f"{container.settings.app.instance_id}:{name}:{os.getpid()}"
    while not stop.is_set():
        lease = await container.ports.lease.acquire(f"{name}:leader", owner, ttl_seconds=s.ttl_seconds)
        if lease is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=s.ttl_seconds / 2)
            continue
        lost = asyncio.Event()
        async with LeaseHeartbeat(
            container.ports.lease,
            lease,
            interval_seconds=s.heartbeat_seconds,
            ttl_seconds=s.ttl_seconds,
            on_lost=functools.partial(lambda e, _exc: e.set(), lost),
        ) as hb:
            runner = asyncio.create_task(periodic(stop, interval_seconds, lambda: fn(hb.ensure_held)))
            waiter = asyncio.create_task(lost.wait())
            await asyncio.wait({runner, waiter}, return_when=asyncio.FIRST_COMPLETED)
            runner.cancel()
            waiter.cancel()
        await container.ports.lease.release(hb.lease)
