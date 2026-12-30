"""At-least-once job execution with fenced leases, heartbeats and graceful drain.

For each dequeued job:

1. acquire ``job:{job_id}`` lease (fencing token N). If another live worker holds it (duplicate
   delivery), put the job back with a delay.
2. run the handler with a ``JobContext`` exposing the fencing token, a ``cancel_event`` (set on
   SIGTERM drain or lease loss) and ``ensure_lease()`` for fenced writes.
3. heartbeat renews the lease every ``heartbeat_seconds``; on loss the handler is cancelled
   immediately (it must not write anything else).
4. outcome: ``DONE`` -> ack; ``REQUEUE`` (drained, checkpointed) -> nack without consuming an
   attempt budget beyond the normal increment; retryable error -> nack with backoff or DLQ after
   ``max_attempts``; terminal error -> DLQ; lease lost -> no ack (the new owner finishes it).
5. release is compare-and-delete, so it is safe even if the lease was taken over.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass
from enum import StrEnum

from genai_platform.domain.errors import DomainError, LeaseLost
from genai_platform.domain.ports.lease import LeaseHeartbeat, LeasePort
from genai_platform.domain.ports.queue import DeadLetterPort, Job, QueuePort
from genai_platform.domain.ports.telemetry import MetricsPort


class JobResult(StrEnum):
    DONE = "done"
    REQUEUE = "requeue"


class JobOutcome(StrEnum):
    ACKED = "acked"
    REQUEUED = "requeued"
    RETRIED = "retried"
    DEAD_LETTERED = "dead_lettered"
    LEASE_BUSY = "lease_busy"
    LEASE_LOST = "lease_lost"


@dataclass
class JobContext:
    job: Job
    fencing_token: int
    cancel_event: asyncio.Event
    heartbeat: LeaseHeartbeat

    def ensure_lease(self) -> None:
        self.heartbeat.ensure_held()


JobHandler = Callable[[Job, JobContext], Coroutine[object, object, JobResult]]


@dataclass(frozen=True)
class RunnerConfig:
    lease_ttl_seconds: float = 30.0
    heartbeat_seconds: float = 10.0
    visibility_timeout_seconds: float = 60.0
    retry_base_delay_seconds: float = 2.0
    busy_requeue_delay_seconds: float = 5.0
    poll_interval_seconds: float = 0.5


class LeasedJobRunner:
    def __init__(
        self,
        *,
        queue: QueuePort,
        dlq: DeadLetterPort,
        leases: LeasePort,
        metrics: MetricsPort,
        handlers: Mapping[str, JobHandler],
        owner_id: str,
        config: RunnerConfig | None = None,
    ) -> None:
        self._queue = queue
        self._dlq = dlq
        self._leases = leases
        self._metrics = metrics
        self._handlers = dict(handlers)
        self.owner_id = owner_id
        self.config = config or RunnerConfig()
        self.draining = asyncio.Event()
        self._active: set[asyncio.Event] = set()

    def drain(self) -> None:
        """SIGTERM: stop taking new jobs and ask in-flight handlers to checkpoint and return."""
        self.draining.set()
        for ev in self._active:
            ev.set()

    async def run_once(self) -> JobOutcome | None:
        if self.draining.is_set():
            return None
        job = await self._queue.dequeue(visibility_timeout_seconds=self.config.visibility_timeout_seconds)
        if job is None:
            return None
        return await self.process(job)

    async def process(self, job: Job) -> JobOutcome:
        cfg = self.config
        lease = await self._leases.acquire(f"job:{job.job_id}", self.owner_id, ttl_seconds=cfg.lease_ttl_seconds)
        if lease is None:
            await self._queue.nack(
                job.model_copy(update={"attempts": job.attempts - 1}), delay_seconds=cfg.busy_requeue_delay_seconds
            )
            return JobOutcome.LEASE_BUSY
        cancel = asyncio.Event()
        if self.draining.is_set():
            cancel.set()
        self._active.add(cancel)
        handler_task: asyncio.Task[JobResult] | None = None

        def on_lost(_: BaseException) -> None:
            cancel.set()
            if handler_task is not None:
                handler_task.cancel()

        heartbeat = LeaseHeartbeat(
            self._leases,
            lease,
            interval_seconds=cfg.heartbeat_seconds,
            ttl_seconds=cfg.lease_ttl_seconds,
            on_lost=on_lost,
        )
        try:
            async with heartbeat:
                ctx = JobContext(
                    job=job, fencing_token=lease.fencing_token.value, cancel_event=cancel, heartbeat=heartbeat
                )
                handler = self._handlers.get(job.kind)
                if handler is None:
                    await self._dlq.send(job, f"no handler for kind {job.kind!r}")
                    await self._queue.ack(job.job_id)
                    return JobOutcome.DEAD_LETTERED
                handler_task = asyncio.create_task(handler(job, ctx))
                try:
                    result = await handler_task
                except asyncio.CancelledError:
                    if heartbeat.lost.is_set():
                        raise LeaseLost(f"lease for job {job.job_id} lost") from None
                    raise
            if heartbeat.lost.is_set():
                raise LeaseLost(f"lease for job {job.job_id} lost")
            if result is JobResult.REQUEUE:
                await self._queue.nack(job, delay_seconds=0.0)
                self._metrics.increment("jobs.requeued", tags={"kind": job.kind})
                return JobOutcome.REQUEUED
            await self._queue.ack(job.job_id)
            self._metrics.increment("jobs.done", tags={"kind": job.kind})
            return JobOutcome.ACKED
        except LeaseLost:
            self._metrics.increment("jobs.lease_lost", tags={"kind": job.kind})
            return JobOutcome.LEASE_LOST
        except DomainError as exc:
            return await self._fail(job, exc)
        finally:
            self._active.discard(cancel)
            with contextlib.suppress(Exception):
                await self._leases.release(heartbeat.lease)

    async def _fail(self, job: Job, exc: DomainError) -> JobOutcome:
        if exc.retryable and job.attempts + 1 < job.max_attempts:
            delay = self.config.retry_base_delay_seconds * (2**job.attempts)
            await self._queue.nack(job, delay_seconds=delay)
            self._metrics.increment("jobs.retried", tags={"kind": job.kind, "code": exc.code})
            return JobOutcome.RETRIED
        await self._dlq.send(job, f"{exc.code}: {exc}")
        await self._queue.ack(job.job_id)
        self._metrics.increment("jobs.dead_lettered", tags={"kind": job.kind, "code": exc.code})
        return JobOutcome.DEAD_LETTERED

    async def run_forever(self) -> None:
        while not self.draining.is_set():
            outcome = await self.run_once()
            if outcome is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.draining.wait(), timeout=self.config.poll_interval_seconds)
