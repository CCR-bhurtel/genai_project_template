"""Postgres store for billing drift records."""

from __future__ import annotations

from genai_platform.adapters.outbound._postgres import PgPool
from genai_platform.domain.ports.ledger import DriftRecord


class PostgresReconciliationStore:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def save(self, records: list[DriftRecord]) -> None:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            await conn.executemany(
                "INSERT INTO reconciliation_drift (tenant_id, period, ledger_usd, provider_usd, drift_usd, flagged) "
                "VALUES ($1,$2,$3,$4,$5,$6)",
                [(r.tenant_id, r.period, r.ledger_usd, r.provider_usd, r.drift_usd, r.flagged) for r in records],
            )

    async def flagged(self, *, limit: int = 100) -> list[DriftRecord]:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            rows = await conn.fetch(
                "SELECT tenant_id, period, ledger_usd, provider_usd, drift_usd, flagged FROM reconciliation_drift "
                "WHERE flagged ORDER BY created_at DESC LIMIT $1",
                limit,
            )
        return [DriftRecord(**{k: (float(v) if k.endswith("_usd") else v) for k, v in dict(r).items()}) for r in rows]
