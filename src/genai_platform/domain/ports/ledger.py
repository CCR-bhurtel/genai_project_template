"""Usage ledger (source of truth for billing) and reconciliation report store."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from genai_platform.domain.models.budgets import SpendLedgerEntry
from genai_platform.domain.models.leases import Reservation, ReservationStatus


class DriftRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    period: str
    ledger_usd: float
    provider_usd: float
    drift_usd: float
    flagged: bool


@runtime_checkable
class UsageLedgerPort(Protocol):
    async def record_reservation(self, reservation: Reservation) -> None: ...

    async def settle(
        self, reservation_id: str, entry: SpendLedgerEntry, *, fencing_token: int | None = None
    ) -> ReservationStatus | None:
        """Record actual usage exactly once.

        Allowed transitions: PENDING -> SETTLED and EXPIRED -> SETTLED (late settle after the
        reaper refunded capacity: billing must still capture real usage). Returns the *prior*
        status when applied, or None if already SETTLED/REFUNDED or unknown (idempotent).

        Raises ``StaleFencingToken`` if ``fencing_token`` is lower than the highest token
        already applied for the same job (split-brain guard).
        """
        ...

    async def mark(self, reservation_id: str, status: ReservationStatus) -> bool:
        """Transition PENDING -> status. Returns False if not PENDING (idempotent)."""
        ...

    async def get(self, reservation_id: str) -> Reservation | None: ...

    async def list_expired_pending(self, now: datetime, *, limit: int = 500) -> list[Reservation]: ...

    async def entries(self, tenant_id: str, *, since: datetime | None = None) -> list[SpendLedgerEntry]: ...


@runtime_checkable
class ReconciliationStorePort(Protocol):
    async def save(self, records: list[DriftRecord]) -> None: ...

    async def flagged(self, *, limit: int = 100) -> list[DriftRecord]: ...
