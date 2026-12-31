"""Ledger vs. provider (or Stripe) discrepancy report."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from genai_platform.domain.ports.ledger import DriftRecord, ReconciliationStorePort, UsageLedgerPort


class BillingAudit:
    def __init__(
        self,
        *,
        ledger: UsageLedgerPort,
        store: ReconciliationStorePort,
        tolerance_usd: float = 0.01,
        tolerance_pct: float = 0.02,
    ) -> None:
        self._ledger = ledger
        self._store = store
        self._tol_usd = tolerance_usd
        self._tol_pct = tolerance_pct

    async def run(
        self,
        provider_totals_usd: Mapping[str, float],
        *,
        period: str,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[DriftRecord]:
        """``provider_totals_usd`` maps tenant_id -> invoiced USD for ``period``."""
        records: list[DriftRecord] = []
        for tenant_id, provider_usd in sorted(provider_totals_usd.items()):
            ledger_usd = round(
                sum(
                    e.cost_usd
                    for e in await self._ledger.entries(tenant_id, since=since)
                    if until is None or e.created_at < until
                ),
                6,
            )
            drift = round(provider_usd - ledger_usd, 6)
            allowed = max(self._tol_usd, abs(provider_usd) * self._tol_pct)
            records.append(
                DriftRecord(
                    tenant_id=tenant_id,
                    period=period,
                    ledger_usd=ledger_usd,
                    provider_usd=provider_usd,
                    drift_usd=drift,
                    flagged=abs(drift) > allowed,
                )
            )
        await self._store.save(records)
        return records
