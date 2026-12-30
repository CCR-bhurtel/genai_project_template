"""In-memory queue (visibility timeout, delayed retry, idempotency keys), DLQ and outbox."""

from __future__ import annotations

from datetime import datetime, timedelta

from genai_platform.domain.ports.clock import Clock, SystemClock
from genai_platform.domain.ports.queue import DeadLetter, Job, OutboxEvent


class InMemoryQueue:
    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._ready: dict[str, tuple[Job, datetime]] = {}  # job_id -> (job, visible_at)
        self._seen_keys: set[str] = set()
        self._seq: dict[str, int] = {}
        self._n = 0

    async def enqueue(self, job: Job) -> bool:
        if job.idempotency_key:
            if job.idempotency_key in self._seen_keys:
                return False
            self._seen_keys.add(job.idempotency_key)
        self._n += 1
        self._seq[job.job_id] = self._n
        self._ready[job.job_id] = (job, self._clock.now())
        return True

    async def dequeue(self, *, visibility_timeout_seconds: float) -> Job | None:
        now = self._clock.now()
        candidates = [(self._seq[jid], jid) for jid, (_, vis) in self._ready.items() if vis <= now]
        if not candidates:
            return None
        _, jid = min(candidates)
        job, _ = self._ready[jid]
        self._ready[jid] = (job, now + timedelta(seconds=visibility_timeout_seconds))
        return job

    async def ack(self, job_id: str) -> None:
        self._ready.pop(job_id, None)

    async def nack(self, job: Job, *, delay_seconds: float = 0.0) -> None:
        updated = job.model_copy(update={"attempts": job.attempts + 1})
        self._ready[job.job_id] = (updated, self._clock.now() + timedelta(seconds=delay_seconds))

    def depth(self) -> int:
        return len(self._ready)


class InMemoryDeadLetter:
    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock or SystemClock()
        self._items: dict[str, DeadLetter] = {}

    async def send(self, job: Job, reason: str) -> None:
        self._items[job.job_id] = DeadLetter(job=job, reason=reason, failed_at=self._clock.now())

    async def list(self, *, limit: int = 100) -> list[DeadLetter]:
        return sorted(self._items.values(), key=lambda d: d.failed_at)[:limit]

    async def remove(self, job_id: str) -> None:
        self._items.pop(job_id, None)


class InMemoryOutbox:
    def __init__(self) -> None:
        self._events: dict[str, OutboxEvent] = {}
        self._published: set[str] = set()

    async def add(self, event: OutboxEvent) -> None:
        self._events.setdefault(event.event_id, event)

    async def fetch_unpublished(self, *, limit: int = 100) -> list[OutboxEvent]:
        pending = [e for eid, e in self._events.items() if eid not in self._published]
        return sorted(pending, key=lambda e: e.created_at)[:limit]

    async def mark_published(self, event_ids: list[str]) -> None:
        self._published.update(event_ids)
