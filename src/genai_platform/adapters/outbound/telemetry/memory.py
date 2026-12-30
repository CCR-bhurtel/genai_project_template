"""Recording telemetry for tests and local debugging."""

from __future__ import annotations

import contextlib
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from genai_platform.adapters.outbound.telemetry._chain import GENESIS, chain_hash, verify_rows
from genai_platform.domain.ports.telemetry import AttrValue


@dataclass
class RecordedSpan:
    name: str
    attributes: dict[str, AttrValue] = field(default_factory=dict)
    exceptions: list[BaseException] = field(default_factory=list)
    ended: bool = False

    def set_attribute(self, key: str, value: AttrValue) -> None:
        self.attributes[key] = value

    def record_exception(self, exc: BaseException) -> None:
        self.exceptions.append(exc)


class RecordingTracer:
    def __init__(self) -> None:
        self.spans: list[RecordedSpan] = []
        self.flushed = 0

    @contextlib.contextmanager
    def span(self, name: str, attributes: Mapping[str, AttrValue] | None = None) -> Iterator[RecordedSpan]:
        s = RecordedSpan(name=name, attributes=dict(attributes or {}))
        self.spans.append(s)
        try:
            yield s
        except BaseException as exc:
            s.record_exception(exc)
            raise
        finally:
            s.ended = True

    async def flush(self, timeout_seconds: float = 5.0) -> None:
        self.flushed += 1


class RecordingMetrics:
    def __init__(self) -> None:
        self.counters: dict[str, float] = defaultdict(float)
        self.observations: dict[str, list[float]] = defaultdict(list)
        self.gauges: dict[str, float] = {}
        self.tagged: list[tuple[str, float, dict[str, str]]] = []

    def increment(self, name: str, value: float = 1.0, *, tags: Mapping[str, str] | None = None) -> None:
        self.counters[name] += value
        self.tagged.append((name, value, dict(tags or {})))

    def observe(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        self.observations[name].append(value)

    def gauge(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        self.gauges[name] = value


class RecordingAuditLog:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict[str, Any]]] = []

    async def write(self, event: str, *, tenant_id: str, data: Mapping[str, Any]) -> None:
        self.events.append((event, tenant_id, dict(data)))


class InMemoryAuditStore:
    """Hash-chained (tamper-evident) audit trail; same semantics as ``PostgresAuditStore``."""

    def __init__(self, *, clock: Any = None) -> None:
        from genai_platform.domain.ports.clock import SystemClock

        self._clock = clock or SystemClock()
        self.rows: list[dict[str, Any]] = []

    async def write(self, event: str, *, tenant_id: str, data: Mapping[str, Any]) -> None:
        prev = next((r["hash"] for r in reversed(self.rows) if r["tenant_id"] == tenant_id), GENESIS)
        at = self._clock.now()
        payload = dict(data)
        self.rows.append(
            {
                "tenant_id": tenant_id,
                "event": event,
                "actor": str(payload.get("actor") or payload.get("user_id") or ""),
                "data": payload,
                "created_at": at,
                "prev_hash": prev,
                "hash": chain_hash(prev, tenant_id, event, payload, at),
            }
        )

    async def query(
        self, tenant_id: str, *, since: datetime | None = None, actor: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        out = [
            r
            for r in self.rows
            if r["tenant_id"] == tenant_id
            and (since is None or r["created_at"] >= since)
            and (actor is None or r["actor"] == actor)
        ]
        return [dict(r) for r in out[-limit:]]

    async def verify_chain(self, tenant_id: str) -> bool:
        rows = [r for r in self.rows if r["tenant_id"] == tenant_id]
        return verify_rows(rows)

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int:
        before = len(self.rows)
        self.rows = [
            r
            for r in self.rows
            if not (r["created_at"] < cutoff and (tenant_id is None or r["tenant_id"] == tenant_id))
        ]
        return before - len(self.rows)
