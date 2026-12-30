"""Redis queue with visibility timeouts + Redis DLQ.

Used instead of an ``arq`` wrapper: ``QueuePort`` needs explicit ack/nack and visibility
semantics that arq's job model hides. Time comes from the injected clock (testable, and
consistent with the in-memory adapter).
"""

from __future__ import annotations

import json
from pathlib import Path

from genai_platform.adapters.outbound._redis import RedisClient
from genai_platform.domain.ports.clock import Clock, SystemClock
from genai_platform.domain.ports.queue import DeadLetter, Job

_DEQUEUE = (Path(__file__).parent / "scripts" / "dequeue.lua").read_text()


class RedisQueue:
    def __init__(
        self,
        redis: RedisClient,
        *,
        name: str = "jobs",
        clock: Clock | None = None,
        idempotency_ttl_seconds: int = 86_400,
    ) -> None:
        self._r = redis
        self._clock = clock or SystemClock()
        tag = f"{{q:{name}}}"
        self._vis, self._jobs, self._idem = f"{tag}:vis", f"{tag}:jobs", f"{tag}:idem"
        self._idem_ttl = idempotency_ttl_seconds
        self._dequeue = redis.register_script(_DEQUEUE)

    def _now_ms(self) -> int:
        return int(self._clock.now().timestamp() * 1000)

    async def enqueue(self, job: Job) -> bool:
        if job.idempotency_key:
            ok = await self._r.set(f"{self._idem}:{job.idempotency_key}", job.job_id, nx=True, ex=self._idem_ttl)
            if not ok:
                return False
        pipe = self._r.pipeline(transaction=True)
        pipe.hset(self._jobs, job.job_id, job.model_dump_json())
        pipe.zadd(self._vis, {job.job_id: self._now_ms()})
        await pipe.execute()
        return True

    async def dequeue(self, *, visibility_timeout_seconds: float) -> Job | None:
        raw = await self._dequeue(
            keys=[self._vis, self._jobs], args=[self._now_ms(), int(visibility_timeout_seconds * 1000)]
        )
        return None if not raw else Job.model_validate_json(raw)

    async def ack(self, job_id: str) -> None:
        pipe = self._r.pipeline(transaction=True)
        pipe.zrem(self._vis, job_id)
        pipe.hdel(self._jobs, job_id)
        await pipe.execute()

    async def nack(self, job: Job, *, delay_seconds: float = 0.0) -> None:
        updated = job.model_copy(update={"attempts": job.attempts + 1})
        pipe = self._r.pipeline(transaction=True)
        pipe.hset(self._jobs, job.job_id, updated.model_dump_json())
        pipe.zadd(self._vis, {job.job_id: self._now_ms() + int(delay_seconds * 1000)})
        await pipe.execute()


class RedisDeadLetter:
    def __init__(self, redis: RedisClient, *, name: str = "jobs", clock: Clock | None = None) -> None:
        self._r = redis
        self._clock = clock or SystemClock()
        self._key = f"{{q:{name}}}:dlq"

    async def send(self, job: Job, reason: str) -> None:
        item = DeadLetter(job=job, reason=reason, failed_at=self._clock.now())
        await self._r.hset(self._key, job.job_id, item.model_dump_json())

    async def list(self, *, limit: int = 100) -> list[DeadLetter]:
        raw = await self._r.hgetall(self._key)
        items = [DeadLetter.model_validate(json.loads(v)) for v in raw.values()]
        return sorted(items, key=lambda d: d.failed_at)[:limit]

    async def remove(self, job_id: str) -> None:
        await self._r.hdel(self._key, job_id)
