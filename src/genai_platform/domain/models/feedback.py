"""User feedback on generated responses, linked to the prompt versions and model that produced them."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResponseKind(StrEnum):
    CHAT = "chat"
    RAG = "rag"
    AGENT = "agent"


class ResponseRecord(BaseModel):
    """Minimal provenance of a served response (no content), so feedback can be attributed."""

    model_config = ConfigDict(frozen=True)

    response_id: str
    tenant_id: str
    user_id: str
    kind: ResponseKind
    model: str = ""
    prompt_refs: tuple[str, ...] = ()
    created_at: datetime
    metadata: dict[str, str] = Field(default_factory=dict)


class Feedback(BaseModel):
    model_config = ConfigDict(frozen=True)

    feedback_id: str
    tenant_id: str
    user_id: str
    response_id: str
    kind: ResponseKind | None = None
    thumbs: Literal["up", "down"] | None = None
    stars: int | None = Field(default=None, ge=1, le=5)
    labels: tuple[str, ...] = ()
    comment: str = Field(default="", max_length=4000)
    correction: str = Field(default="", max_length=16000)
    prompt_refs: tuple[str, ...] = ()
    model: str = ""
    created_at: datetime

    @model_validator(mode="after")
    def _has_signal(self) -> Feedback:
        if self.thumbs is None and self.stars is None and not self.labels and not self.comment and not self.correction:
            raise ValueError("feedback needs at least one of thumbs, stars, labels, comment, correction")
        return self

    @property
    def negative(self) -> bool:
        return self.thumbs == "down" or (self.stars is not None and self.stars <= 2)
