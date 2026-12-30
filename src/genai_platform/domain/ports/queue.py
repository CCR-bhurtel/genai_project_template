"""Job queue, dead-letter and transactional outbox ports."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class Job(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    kind: str
    tenant_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    attempts: int = 0
    max_attempts: int = 3
    idempotency_key: str | None = None


class DeadLetter(BaseModel):
    model_config = ConfigDict(frozen=True)

    job: Job
    reason: str
    failed_at: datetime


class OutboxEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: str
    topic: str
    payload: dict[str, Any]
    created_at: datetime


@runtime_checkable
class QueuePort(Protocol):
    async def enqueue(self, job: Job) -> bool:
        """Returns False when ``idempotency_key`` was already enqueued (dedupe)."""
        ...

    async def dequeue(self, *, visibility_timeout_seconds: float) -> Job | None:
        """Claim a job; it becomes visible again if not acked before the timeout."""
        ...

    async def ack(self, job_id: str) -> None: ...

    async def nack(self, job: Job, *, delay_seconds: float = 0.0) -> None:
        """Return the job for retry with ``attempts`` incremented."""
        ...


@runtime_checkable
class DeadLetterPort(Protocol):
    async def send(self, job: Job, reason: str) -> None: ...

    async def list(self, *, limit: int = 100) -> list[DeadLetter]: ...

    async def remove(self, job_id: str) -> None: ...


@runtime_checkable
class OutboxPort(Protocol):
    async def add(self, event: OutboxEvent) -> None: ...

    async def fetch_unpublished(self, *, limit: int = 100) -> list[OutboxEvent]: ...

    async def mark_published(self, event_ids: list[str]) -> None: ...
