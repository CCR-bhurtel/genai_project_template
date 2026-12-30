"""Redis short-term memory: capped history lists + fenced checkpoints (``fenced_set.lua``)."""

from __future__ import annotations

from pathlib import Path

from genai_platform.adapters.outbound._redis import RedisClient
from genai_platform.domain.errors import StaleFencingToken
from genai_platform.domain.models.budgets import AgentCheckpoint
from genai_platform.domain.models.messages import Message

_FENCED_SET = (Path(__file__).parents[1] / "leases" / "redis" / "scripts" / "fenced_set.lua").read_text()


class RedisShortTermMemory:
    def __init__(
        self,
        redis: RedisClient,
        *,
        prefix: str = "stm",
        max_messages: int = 200,
        checkpoint_ttl_seconds: int = 7 * 24 * 3600,
    ) -> None:
        self._r = redis
        self._prefix = prefix
        self._max = max_messages
        self._cp_ttl_ms = checkpoint_ttl_seconds * 1000
        self._fenced_set = redis.register_script(_FENCED_SET)

    async def append(self, session_id: str, message: Message) -> None:
        key = f"{self._prefix}:hist:{{{session_id}}}"
        pipe = self._r.pipeline(transaction=True)
        pipe.rpush(key, message.model_dump_json())
        pipe.ltrim(key, -self._max, -1)
        await pipe.execute()

    async def history(self, session_id: str, *, limit: int = 50) -> list[Message]:
        raw = await self._r.lrange(f"{self._prefix}:hist:{{{session_id}}}", -limit, -1)
        return [Message.model_validate_json(r) for r in raw]

    async def clear(self, session_id: str) -> None:
        await self._r.delete(f"{self._prefix}:hist:{{{session_id}}}")

    async def save_checkpoint(self, checkpoint: AgentCheckpoint, *, fencing_token: int) -> None:
        tag = f"{{{checkpoint.run_id}}}"
        ok = await self._fenced_set(
            keys=[f"{self._prefix}:cp:{tag}", f"{self._prefix}:cp:{tag}:fence"],
            args=[fencing_token, checkpoint.model_dump_json(), self._cp_ttl_ms],
        )
        if int(ok) != 1:
            raise StaleFencingToken(f"checkpoint for {checkpoint.run_id} rejected: stale token {fencing_token}")

    async def load_checkpoint(self, run_id: str) -> AgentCheckpoint | None:
        raw = await self._r.get(f"{self._prefix}:cp:{{{run_id}}}")
        return None if raw is None else AgentCheckpoint.model_validate_json(raw)
