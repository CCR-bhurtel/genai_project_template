"""In-memory usage ledger with exactly-once settlement and per-job fencing."""

from __future__ import annotations

from datetime import datetime

from genai_platform.domain.errors import StaleFencingToken
from genai_platform.domain.models.budgets import SpendLedgerEntry
from genai_platform.domain.models.leases import Reservation, ReservationStatus
from genai_platform.domain.ports.ledger import DriftRecord


class InMemoryUsageLedger:
    def __init__(self) -> None:
        self._res: dict[str, Reservation] = {}
        self._entries: list[SpendLedgerEntry] = []
        self._job_fences: dict[str, int] = {}

    async def record_reservation(self, reservation: Reservation) -> None:
        self._res.setdefault(reservation.reservation_id, reservation)

    async def settle(
        self, reservation_id: str, entry: SpendLedgerEntry, *, fencing_token: int | None = None
    ) -> ReservationStatus | None:
        res = self._res.get(reservation_id)
        if res is None or res.status not in (ReservationStatus.PENDING, ReservationStatus.EXPIRED):
            return None
        if fencing_token is not None and res.job_id:
            high = self._job_fences.get(res.job_id, 0)
            if fencing_token < high:
                raise StaleFencingToken(f"settle {reservation_id}: token {fencing_token} < {high}")
            self._job_fences[res.job_id] = fencing_token
        prior = res.status
        self._res[reservation_id] = res.model_copy(
            update={
                "status": ReservationStatus.SETTLED,
                "settled_tokens": entry.input_tokens + entry.output_tokens,
            }
        )
        self._entries.append(entry)
        return prior

    async def mark(self, reservation_id: str, status: ReservationStatus) -> bool:
        res = self._res.get(reservation_id)
        if res is None or res.status is not ReservationStatus.PENDING:
            return False
        self._res[reservation_id] = res.model_copy(update={"status": status})
        return True

    async def get(self, reservation_id: str) -> Reservation | None:
        return self._res.get(reservation_id)

    async def list_expired_pending(self, now: datetime, *, limit: int = 500) -> list[Reservation]:
        out = [r for r in self._res.values() if r.status is ReservationStatus.PENDING and r.expires_at <= now]
        return sorted(out, key=lambda r: r.expires_at)[:limit]

    async def entries(self, tenant_id: str, *, since: datetime | None = None) -> list[SpendLedgerEntry]:
        return [e for e in self._entries if e.tenant_id == tenant_id and (since is None or e.created_at >= since)]


class InMemoryReconciliationStore:
    def __init__(self) -> None:
        self._records: list[DriftRecord] = []

    async def save(self, records: list[DriftRecord]) -> None:
        self._records.extend(records)

    async def flagged(self, *, limit: int = 100) -> list[DriftRecord]:
        return [r for r in self._records if r.flagged][:limit]
