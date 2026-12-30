"""Postgres episodic memory with full-text recall."""

from __future__ import annotations

from datetime import datetime

from genai_platform.adapters.outbound._postgres import PgPool
from genai_platform.domain.ports.memory import Episode


class PgEpisodicMemory:
    def __init__(self, pool: PgPool) -> None:
        self._pool = pool

    async def record(self, episode: Episode) -> None:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            await conn.execute(
                "INSERT INTO episodes (episode_id, tenant_id, subject, summary, created_at) VALUES ($1,$2,$3,$4,$5) "
                "ON CONFLICT (episode_id) DO NOTHING",
                episode.episode_id,
                episode.tenant_id,
                episode.subject,
                episode.summary,
                episode.created_at,
            )

    async def recall(self, tenant_id: str, subject: str, *, limit: int = 5) -> list[Episode]:
        async with self._pool.acquire() as conn:  # TODO(live-adapter)
            rows = await conn.fetch(
                """SELECT episode_id, tenant_id, subject, summary, created_at FROM episodes,
                   plainto_tsquery('english', $2) q WHERE tenant_id=$1 AND tsv @@ q
                   ORDER BY ts_rank_cd(tsv, q) DESC, created_at DESC LIMIT $3""",
                tenant_id,
                subject,
                limit,
            )
        return [Episode(**dict(r)) for r in rows]

    async def forget_subject(self, tenant_id: str, subject: str) -> int:
        async with self._pool.acquire() as conn:
            status = await conn.execute("DELETE FROM episodes WHERE tenant_id=$1 AND subject=$2", tenant_id, subject)
        return int(status.split()[-1])

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int:
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM episodes WHERE created_at < $1 AND ($2::text IS NULL OR tenant_id = $2)", cutoff, tenant_id
            )
        return int(status.split()[-1])
