"""Rate limiting (dual RPM/TPM) and USD budget reservation ports.

Reserve-then-settle protocol:

1. ``reserve`` atomically checks *both* the request window (RPM) and the token window (TPM)
   for ``estimated_tokens = prompt_tokens + max_output_tokens`` and records a reservation with
   a TTL. Nothing is consumed if either limit would be exceeded.
2. ``settle`` replaces the estimate with actual usage and refunds the unused difference.
3. If the worker dies before settling, the reservation expires and the reaper calls ``refund``
   so orphaned capacity is returned (see ``application.reconciliation.lease_reaper``).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from genai_platform.domain.models.leases import RateDecision, Reservation


@runtime_checkable
class RateLimiterPort(Protocol):
    async def reserve(
        self,
        *,
        tenant_id: str,
        limiter_key: str,
        estimated_tokens: int,
        rpm_limit: int,
        tpm_limit: int,
        reservation_ttl_seconds: float,
        job_id: str | None = None,
    ) -> RateDecision: ...

    async def settle(self, reservation: Reservation, *, actual_tokens: int) -> int:
        """Commit actual usage; return the number of tokens refunded to the window."""
        ...

    async def refund(self, reservation: Reservation) -> int:
        """Return the full reservation (idempotent). Used by the reaper for orphaned slots."""
        ...


@runtime_checkable
class BudgetReservationPort(Protocol):
    async def reserve_usd(self, tenant_id: str, amount_usd: float, *, cap_usd: float) -> bool: ...

    async def settle_usd(self, tenant_id: str, reserved_usd: float, actual_usd: float) -> None: ...

    async def spent_usd(self, tenant_id: str) -> float: ...
