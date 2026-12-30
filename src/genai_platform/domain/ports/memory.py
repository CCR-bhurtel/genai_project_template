"""Agent memory ports.

State writes that can race between workers (checkpoints) carry a ``fencing_token``. Stores
remember the highest token seen per key and reject lower ones with ``StaleFencingToken``
(storage-side fencing). This blocks a paused/resurrected worker from overwriting newer state.
"""

from __future__ import annotations

import builtins
from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from genai_platform.domain.models.budgets import AgentCheckpoint
from genai_platform.domain.models.memory import MemoryItem, MemoryKind, MemoryQuery, ScoredMemory
from genai_platform.domain.models.messages import Message


class Episode(BaseModel):
    model_config = ConfigDict(frozen=True)

    episode_id: str
    tenant_id: str
    subject: str
    summary: str
    created_at: datetime


class GraphEdge(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    source: str
    relation: str
    target: str


@runtime_checkable
class ShortTermMemoryPort(Protocol):
    async def append(self, session_id: str, message: Message) -> None: ...

    async def history(self, session_id: str, *, limit: int = 50) -> list[Message]: ...

    async def clear(self, session_id: str) -> None:
        """Drop a session's working memory (logout, erasure, or after summarisation)."""
        ...

    async def save_checkpoint(self, checkpoint: AgentCheckpoint, *, fencing_token: int) -> None:
        """Persist the run checkpoint; raise ``StaleFencingToken`` on an outdated token."""
        ...

    async def load_checkpoint(self, run_id: str) -> AgentCheckpoint | None: ...


@runtime_checkable
class EpisodicMemoryPort(Protocol):
    async def record(self, episode: Episode) -> None: ...

    async def recall(self, tenant_id: str, subject: str, *, limit: int = 5) -> list[Episode]: ...

    async def forget_subject(self, tenant_id: str, subject: str) -> int:
        """Erase every episode about ``subject`` (right to erasure)."""
        ...

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int: ...


@runtime_checkable
class GraphMemoryPort(Protocol):
    async def upsert_edges(self, edges: Sequence[GraphEdge]) -> int: ...

    async def neighbors(self, tenant_id: str, node: str, *, depth: int = 1) -> list[GraphEdge]: ...

    async def delete_node(self, tenant_id: str, node: str) -> int:
        """Remove a node and every edge touching it (forgetting / erasure)."""
        ...


@runtime_checkable
class LongTermMemoryPort(Protocol):
    """Durable store for semantic / episodic / procedural / profile / summary memories.

    Implementations must keep tenants isolated and filter by namespace *before* ranking.
    ``search`` returns relevance in [0, 1] (cosine when an embedding is given, keyword overlap
    otherwise); the application blends it with retention strength.
    """

    async def put(self, item: MemoryItem) -> MemoryItem:
        """Insert, or replace the item with the same ``memory_id``."""
        ...

    async def get(self, tenant_id: str, memory_id: str) -> MemoryItem | None: ...

    async def find_by_key(self, tenant_id: str, namespace: str, kind: MemoryKind, key: str) -> MemoryItem | None: ...

    async def search(self, query: MemoryQuery) -> list[ScoredMemory]: ...

    async def list(
        self,
        tenant_id: str,
        namespace: str,
        *,
        kinds: Sequence[MemoryKind] = (),
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryItem]: ...

    async def touch(self, tenant_id: str, memory_ids: Sequence[str], *, at: datetime) -> None:
        """Record an access (bumps ``access_count``, ``last_accessed_at``)."""
        ...

    async def delete(self, tenant_id: str, memory_ids: Sequence[str]) -> int: ...

    async def delete_namespace(self, tenant_id: str, namespace: str) -> int: ...

    async def namespaces(self, tenant_id: str | None = None) -> builtins.list[tuple[str, str]]:
        """(tenant_id, namespace) pairs that hold items (used by the forgetting sweep)."""
        ...

    async def purge_expired(self, now: datetime, *, tenant_id: str | None = None) -> int: ...
