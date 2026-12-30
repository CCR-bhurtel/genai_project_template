"""Response provenance + user feedback store."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from genai_platform.domain.models.feedback import Feedback, ResponseRecord


@runtime_checkable
class FeedbackStorePort(Protocol):
    async def record_response(self, record: ResponseRecord) -> None: ...

    async def get_response(self, tenant_id: str, response_id: str) -> ResponseRecord | None: ...

    async def submit(self, feedback: Feedback) -> None: ...

    async def list(
        self, tenant_id: str, *, since: datetime | None = None, user_id: str | None = None, limit: int = 500
    ) -> list[Feedback]: ...

    async def delete_user(self, tenant_id: str, user_id: str) -> int:
        """Erase feedback and response records of a data subject."""
        ...

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> dict[str, int]: ...
