"""Transactional outbox in Postgres. Insert in the same transaction as the business write; a
relay publishes and marks rows (at-least-once; consumers dedupe on ``event_id``)."""

from __future__ import annotations

import json

from genai_platform.adapters.outbound._postgres import PgPool
from genai_platform.domain.ports.queue import OutboxEvent


class PostgresOutbox:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def add(self, event: OutboxEvent) -> None:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            await conn.execute(
                "INSERT INTO outbox (event_id, topic, payload, created_at) VALUES ($1,$2,$3::jsonb,$4) "
                "ON CONFLICT (event_id) DO NOTHING",
                event.event_id,
                event.topic,
                json.dumps(event.payload),
                event.created_at,
            )

    async def fetch_unpublished(self, *, limit: int = 100) -> list[OutboxEvent]:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            rows = await conn.fetch(
                "SELECT event_id, topic, payload, created_at FROM outbox WHERE published_at IS NULL "
                "ORDER BY created_at LIMIT $1 FOR UPDATE SKIP LOCKED",
                limit,
            )
        return [
            OutboxEvent(
                event_id=r["event_id"], topic=r["topic"], payload=json.loads(r["payload"]), created_at=r["created_at"]
            )
            for r in rows
        ]

    async def mark_published(self, event_ids: list[str]) -> None:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            await conn.execute("UPDATE outbox SET published_at = now() WHERE event_id = ANY($1::text[])", event_ids)
