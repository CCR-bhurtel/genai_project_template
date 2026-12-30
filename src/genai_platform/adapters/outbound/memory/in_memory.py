"""In-memory short-term (with storage-side fencing), episodic and graph memory."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from datetime import datetime

from genai_platform.adapters.outbound._text import terms
from genai_platform.domain.errors import StaleFencingToken
from genai_platform.domain.models.budgets import AgentCheckpoint
from genai_platform.domain.models.messages import Message
from genai_platform.domain.ports.memory import Episode, GraphEdge


class InMemoryShortTermMemory:
    def __init__(self, *, max_messages: int = 200) -> None:
        self._history: dict[str, deque[Message]] = {}
        self._checkpoints: dict[str, AgentCheckpoint] = {}
        self._fences: dict[str, int] = {}
        self._max = max_messages

    async def append(self, session_id: str, message: Message) -> None:
        self._history.setdefault(session_id, deque(maxlen=self._max)).append(message)

    async def history(self, session_id: str, *, limit: int = 50) -> list[Message]:
        return list(self._history.get(session_id, ()))[-limit:]

    async def clear(self, session_id: str) -> None:
        self._history.pop(session_id, None)

    async def save_checkpoint(self, checkpoint: AgentCheckpoint, *, fencing_token: int) -> None:
        high = self._fences.get(checkpoint.run_id, 0)
        if fencing_token < high:
            raise StaleFencingToken(f"checkpoint for {checkpoint.run_id}: token {fencing_token} < {high}")
        self._fences[checkpoint.run_id] = fencing_token
        self._checkpoints[checkpoint.run_id] = checkpoint

    async def load_checkpoint(self, run_id: str) -> AgentCheckpoint | None:
        return self._checkpoints.get(run_id)


class InMemoryEpisodicMemory:
    def __init__(self) -> None:
        self._episodes: list[Episode] = []

    async def record(self, episode: Episode) -> None:
        self._episodes.append(episode)

    async def recall(self, tenant_id: str, subject: str, *, limit: int = 5) -> list[Episode]:
        q = set(terms(subject))
        scored = [
            (len(q & set(terms(e.subject + " " + e.summary))), e.created_at, e)
            for e in self._episodes
            if e.tenant_id == tenant_id
        ]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        return [s[2] for s in scored[:limit]]

    async def forget_subject(self, tenant_id: str, subject: str) -> int:
        before = len(self._episodes)
        self._episodes = [e for e in self._episodes if not (e.tenant_id == tenant_id and e.subject == subject)]
        return before - len(self._episodes)

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int:
        before = len(self._episodes)
        self._episodes = [
            e for e in self._episodes if not (e.created_at < cutoff and (tenant_id is None or e.tenant_id == tenant_id))
        ]
        return before - len(self._episodes)


class InMemoryGraphMemory:
    def __init__(self) -> None:
        self._edges: set[GraphEdge] = set()

    async def upsert_edges(self, edges: Sequence[GraphEdge]) -> int:
        before = len(self._edges)
        self._edges.update(edges)
        return len(self._edges) - before

    async def neighbors(self, tenant_id: str, node: str, *, depth: int = 1) -> list[GraphEdge]:
        frontier, seen_nodes, out = {node}, {node}, []
        for _ in range(depth):
            nxt: set[str] = set()
            for e in sorted(self._edges, key=lambda e: (e.source, e.relation, e.target)):
                if e.tenant_id != tenant_id or e.source not in frontier:
                    continue
                out.append(e)
                if e.target not in seen_nodes:
                    nxt.add(e.target)
                    seen_nodes.add(e.target)
            frontier = nxt
        return out

    async def delete_node(self, tenant_id: str, node: str) -> int:
        doomed = {e for e in self._edges if e.tenant_id == tenant_id and node in (e.source, e.target)}
        self._edges -= doomed
        return len(doomed)
