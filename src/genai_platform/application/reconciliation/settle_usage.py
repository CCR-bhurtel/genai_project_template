"""Reserve-then-settle usage metering.

Lifecycle of every billable model call::

    reserve(prompt + max_output)  -> ledger PENDING + limiter TPM held (TTL'd)
    ... model call (may stream, may be cut short by a disconnect) ...
    settle(actual usage)          -> ledger SETTLED exactly once + unused TPM refunded

If the process dies between reserve and settle, ``LeaseReaper`` finds the expired PENDING row,
refunds the limiter and marks it EXPIRED. A late settle after that still records billing
(EXPIRED -> SETTLED) but does not touch the limiter again, so capacity is never double-refunded.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import timedelta

from genai_platform.application.tenancy import TenantDirectory
from genai_platform.domain.errors import QuotaExceeded
from genai_platform.domain.models.budgets import SpendLedgerEntry
from genai_platform.domain.models.leases import Reservation, ReservationStatus
from genai_platform.domain.models.messages import TokenUsage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.policies.pricing import ModelPricing
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.ledger import UsageLedgerPort
from genai_platform.domain.ports.quota import RateLimiterPort
from genai_platform.domain.ports.telemetry import MetricsPort


class UsageMeter:
    def __init__(
        self,
        *,
        limiter: RateLimiterPort,
        ledger: UsageLedgerPort,
        tenants: TenantDirectory,
        clock: Clock,
        metrics: MetricsPort,
        reservation_ttl_seconds: float = 120.0,
        id_factory: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._limiter = limiter
        self._ledger = ledger
        self._tenants = tenants
        self._clock = clock
        self._metrics = metrics
        self._ttl = reservation_ttl_seconds
        self._ids = id_factory

    async def reserve(
        self, principal: Principal, *, limiter_key: str, estimated_tokens: int, job_id: str | None = None
    ) -> Reservation:
        policy = self._tenants.get(principal.tenant_id)
        decision = await self._limiter.reserve(
            tenant_id=principal.tenant_id,
            limiter_key=limiter_key,
            estimated_tokens=estimated_tokens,
            rpm_limit=policy.rpm,
            tpm_limit=policy.tpm,
            reservation_ttl_seconds=self._ttl,
            job_id=job_id,
        )
        if not decision.allowed or decision.reservation is None:
            self._metrics.increment("quota.rejected", tags={"tenant": principal.tenant_id, "reason": decision.reason})
            raise QuotaExceeded(decision.reason or "rate limited", retry_after_seconds=decision.retry_after_seconds)
        await self._ledger.record_reservation(decision.reservation)
        return decision.reservation

    async def settle(
        self,
        reservation: Reservation,
        *,
        usage: TokenUsage,
        provider: str,
        model: str,
        pricing: ModelPricing,
        fencing_token: int | None = None,
        partial: bool = False,
    ) -> SpendLedgerEntry | None:
        entry = SpendLedgerEntry(
            entry_id=self._ids(),
            tenant_id=reservation.tenant_id,
            reservation_id=reservation.reservation_id,
            provider=provider,
            model=model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=pricing.cost(usage),
            created_at=self._clock.now(),
            fencing_token=fencing_token,
            partial=partial,
        )
        prior = await self._ledger.settle(reservation.reservation_id, entry, fencing_token=fencing_token)
        if prior is None:
            self._metrics.increment("ledger.duplicate_settle", tags={"tenant": reservation.tenant_id})
            return None
        if prior is ReservationStatus.PENDING:
            refunded = await self._limiter.settle(reservation, actual_tokens=usage.total_tokens)
            self._metrics.increment("quota.tokens_refunded", float(refunded), tags={"tenant": reservation.tenant_id})
        else:
            self._metrics.increment("ledger.late_settlement", tags={"tenant": reservation.tenant_id})
        if partial:
            self._metrics.increment("usage.partial_settlements", tags={"tenant": reservation.tenant_id})
        return entry

    async def release(self, reservation: Reservation) -> None:
        """Nothing was consumed (failed before the provider call): return everything."""
        if await self._ledger.mark(reservation.reservation_id, ReservationStatus.REFUNDED):
            await self._limiter.refund(reservation)

    def expires_in(self) -> timedelta:
        return timedelta(seconds=self._ttl)
