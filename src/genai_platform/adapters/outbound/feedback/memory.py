"""In-memory feedback store."""

from __future__ import annotations

from datetime import datetime

from genai_platform.domain.models.feedback import Feedback, ResponseRecord


class InMemoryFeedbackStore:
    def __init__(self) -> None:
        self._responses: dict[tuple[str, str], ResponseRecord] = {}
        self._feedback: list[Feedback] = []

    async def record_response(self, record: ResponseRecord) -> None:
        self._responses[(record.tenant_id, record.response_id)] = record

    async def get_response(self, tenant_id: str, response_id: str) -> ResponseRecord | None:
        return self._responses.get((tenant_id, response_id))

    async def submit(self, feedback: Feedback) -> None:
        self._feedback.append(feedback)

    async def list(
        self, tenant_id: str, *, since: datetime | None = None, user_id: str | None = None, limit: int = 500
    ) -> list[Feedback]:
        rows = [
            f
            for f in self._feedback
            if f.tenant_id == tenant_id
            and (since is None or f.created_at >= since)
            and (user_id is None or f.user_id == user_id)
        ]
        return sorted(rows, key=lambda f: f.created_at, reverse=True)[:limit]

    async def delete_user(self, tenant_id: str, user_id: str) -> int:
        before = len(self._feedback) + len(self._responses)
        self._feedback = [f for f in self._feedback if not (f.tenant_id == tenant_id and f.user_id == user_id)]
        self._responses = {
            k: r for k, r in self._responses.items() if not (r.tenant_id == tenant_id and r.user_id == user_id)
        }
        return before - len(self._feedback) - len(self._responses)

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> dict[str, int]:
        def old(t: str, at: datetime) -> bool:
            return at < cutoff and (tenant_id is None or t == tenant_id)

        nf, nr = len(self._feedback), len(self._responses)
        self._feedback = [f for f in self._feedback if not old(f.tenant_id, f.created_at)]
        self._responses = {k: r for k, r in self._responses.items() if not old(r.tenant_id, r.created_at)}
        return {"feedback": nf - len(self._feedback), "responses": nr - len(self._responses)}
