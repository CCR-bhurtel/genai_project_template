"""User feedback on answers (optional: ``feedback.enabled``)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, PrincipalDep
from genai_platform.domain.models.feedback import Feedback

router = APIRouter(prefix="/v1/feedback", tags=["feedback"])


class FeedbackBody(BaseModel):
    response_id: str = Field(min_length=1, max_length=64)
    thumbs: Literal["up", "down"] | None = None
    stars: int | None = Field(default=None, ge=1, le=5)
    labels: list[str] = Field(default_factory=list, max_length=10)
    comment: str = Field(default="", max_length=4_000)
    correction: str = Field(default="", max_length=8_000)


@router.post("", status_code=201)
async def submit(body: FeedbackBody, container: ContainerDep, principal: PrincipalDep) -> dict[str, str]:
    fb = await container.feedback.submit(
        principal,
        response_id=body.response_id,
        thumbs=body.thumbs,
        stars=body.stars,
        labels=tuple(body.labels),
        comment=body.comment,
        correction=body.correction,
    )
    return {"feedback_id": fb.feedback_id}


@router.get("")
async def list_feedback(
    container: ContainerDep,
    principal: PrincipalDep,
    mine: bool = False,
    since: datetime | None = None,
    limit: int = 200,
) -> list[Feedback]:
    """Reviewers see the tenant's feedback; everyone else only their own (``mine=true``)."""
    return await container.feedback.list(principal, since=since, mine=mine, limit=min(limit, 1000))


@router.get("/eval-candidates")
async def eval_candidates(
    container: ContainerDep, principal: PrincipalDep, since: datetime | None = None
) -> list[dict[str, object]]:
    """Negative feedback with corrections, shaped as eval rows for curation (`genai-eval datasets import`)."""
    return await container.feedback.export_eval_cases(principal, since=since)
