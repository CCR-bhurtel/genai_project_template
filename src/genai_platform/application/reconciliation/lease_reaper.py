"""Orphaned reservation / slot recovery.

A worker that is SIGKILLed (OOM, node loss) never runs its ``finally`` blocks: its TPM
reservation stays held and its job lease simply times out. This coordinator:

1. scans the ledger for PENDING reservations past ``expires_at``;
2. refunds the limiter (idempotent: Lua checks the reservation state);
3. marks the reservation EXPIRED (PENDING -> EXPIRED compare-and-set, so a concurrent late
   settle wins cleanly);
4. emits ``job.lease_expired`` to the outbox for job-linked reservations. The queue's
   visibility timeout redelivers the job; the job runner DLQs it after ``max_attempts``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from genai_platform.domain.models.leases import ReservationStatus
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.ledger import UsageLedgerPort
from genai_platform.domain.ports.queue import OutboxEvent, OutboxPort
from genai_platform.domain.ports.quota import RateLimiterPort
from genai_platform.domain.ports.telemetry import MetricsPort


@dataclass(frozen=True)
class ReapReport:
    scanned: int = 0
    expired: int = 0
    refunded_tokens: int = 0
    orphaned_jobs: int = 0


class LeaseReaper:
    def __init__(
        self,
        *,
        ledger: UsageLedgerPort,
        limiter: RateLimiterPort,
        outbox: OutboxPort,
        clock: Clock,
        metrics: MetricsPort,
        batch_size: int = 500,
    ) -> None:
        self._ledger = ledger
        self._limiter = limiter
        self._outbox = outbox
        self._clock = clock
        self._metrics = metrics
        self._batch = batch_size

    async def sweep(self) -> ReapReport:
        expired = await self._ledger.list_expired_pending(self._clock.now(), limit=self._batch)
        n_expired = refunded = orphaned = 0
        for res in expired:
            # Mark first: if a late settle races us, exactly one transition wins.
            if not await self._ledger.mark(res.reservation_id, ReservationStatus.EXPIRED):
                continue
            n_expired += 1
            refunded += await self._limiter.refund(res)
            if res.job_id:
                orphaned += 1
                await self._outbox.add(
                    OutboxEvent(
                        event_id=uuid.uuid4().hex,
                        topic="job.lease_expired",
                        payload={
                            "job_id": res.job_id,
                            "reservation_id": res.reservation_id,
                            "tenant_id": res.tenant_id,
                        },
                        created_at=self._clock.now(),
                    )
                )
        report = ReapReport(scanned=len(expired), expired=n_expired, refunded_tokens=refunded, orphaned_jobs=orphaned)
        self._metrics.increment("reaper.reservations_expired", float(n_expired))
        self._metrics.increment("reaper.tokens_refunded", float(refunded))
        return report
