"""Postgres usage ledger: exactly-once settlement via conditional UPDATE + UNIQUE(reservation_id),
fencing via a per-job high-water row updated in the same transaction."""

from __future__ import annotations

from datetime import datetime

from genai_platform.adapters.outbound._postgres import PgPool
from genai_platform.domain.errors import StaleFencingToken
from genai_platform.domain.models.budgets import SpendLedgerEntry
from genai_platform.domain.models.leases import Reservation, ReservationStatus


class PostgresUsageLedger:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def record_reservation(self, r: Reservation) -> None:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            await conn.execute(
                """INSERT INTO usage_reservations (reservation_id, tenant_id, limiter_key, reserved_tokens, status,
                   job_id, created_at, expires_at) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT DO NOTHING""",
                r.reservation_id,
                r.tenant_id,
                r.limiter_key,
                r.reserved_tokens,
                r.status.value,
                r.job_id,
                r.created_at,
                r.expires_at,
            )

    async def settle(
        self, reservation_id: str, entry: SpendLedgerEntry, *, fencing_token: int | None = None
    ) -> ReservationStatus | None:
        async with self._pool.acquire() as conn, conn.transaction():  # TODO(live-adapter)
            row = await conn.fetchrow(
                "SELECT status, job_id FROM usage_reservations WHERE reservation_id=$1 FOR UPDATE", reservation_id
            )
            if row is None or row["status"] not in ("pending", "expired"):
                return None
            if fencing_token is not None and row["job_id"]:
                ok = await conn.fetchval(
                    """INSERT INTO job_fences (job_id, high_water) VALUES ($1, $2)
                       ON CONFLICT (job_id) DO UPDATE SET high_water = EXCLUDED.high_water
                       WHERE job_fences.high_water <= EXCLUDED.high_water RETURNING high_water""",
                    row["job_id"],
                    fencing_token,
                )
                if ok is None:
                    raise StaleFencingToken(f"settle {reservation_id}: stale token {fencing_token}")
            await conn.execute(
                "UPDATE usage_reservations SET status='settled', settled_tokens=$2 WHERE reservation_id=$1",
                reservation_id,
                entry.input_tokens + entry.output_tokens,
            )
            await conn.execute(
                """INSERT INTO usage_ledger (entry_id, reservation_id, tenant_id, provider, model, input_tokens,
                   output_tokens, cost_usd, fencing_token, partial, created_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)""",
                entry.entry_id,
                reservation_id,
                entry.tenant_id,
                entry.provider,
                entry.model,
                entry.input_tokens,
                entry.output_tokens,
                entry.cost_usd,
                entry.fencing_token,
                entry.partial,
                entry.created_at,
            )
            return ReservationStatus(row["status"])

    async def mark(self, reservation_id: str, status: ReservationStatus) -> bool:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            res = await conn.execute(
                "UPDATE usage_reservations SET status=$2 WHERE reservation_id=$1 AND status='pending'",
                reservation_id,
                status.value,
            )
        return str(res).endswith(" 1")

    async def get(self, reservation_id: str) -> Reservation | None:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            row = await conn.fetchrow("SELECT * FROM usage_reservations WHERE reservation_id=$1", reservation_id)
        return None if row is None else Reservation(**dict(row))

    async def list_expired_pending(self, now: datetime, *, limit: int = 500) -> list[Reservation]:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            rows = await conn.fetch(
                "SELECT * FROM usage_reservations WHERE status='pending' AND expires_at <= $1 "
                "ORDER BY expires_at LIMIT $2",
                now,
                limit,
            )
        return [Reservation(**dict(r)) for r in rows]

    async def entries(self, tenant_id: str, *, since: datetime | None = None) -> list[SpendLedgerEntry]:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            rows = await conn.fetch(
                "SELECT * FROM usage_ledger WHERE tenant_id=$1 AND ($2::timestamptz IS NULL OR created_at >= $2)",
                tenant_id,
                since,
            )
        return [
            SpendLedgerEntry(
                **{k: (float(v) if k == "cost_usd" else v) for k, v in dict(r).items() if k != "reservation_id"},
                reservation_id=r["reservation_id"],
            )
            for r in rows
        ]
