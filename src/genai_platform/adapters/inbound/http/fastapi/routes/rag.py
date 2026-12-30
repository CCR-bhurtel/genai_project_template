"""Citation-grounded question answering."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, PrincipalDep
from genai_platform.domain.models.feedback import ResponseKind
from genai_platform.domain.models.messages import Citation, TokenUsage

router = APIRouter(prefix="/v1/rag", tags=["rag"])


class RagBody(BaseModel):
    question: str = Field(min_length=1, max_length=8_000)
    model_tier: str | None = None


class RagResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounded: bool
    usage: TokenUsage
    cached: bool = False
    prompt_refs: list[str] = Field(default_factory=list)
    response_id: str
    # NB: ACL-denied counts and guardrail details are deliberately NOT returned (would leak
    # document existence / detector internals). They are in metrics, traces and audit.


@router.post("/answer")
async def answer(body: RagBody, container: ContainerDep, principal: PrincipalDep) -> RagResponse:
    result = await container.rag.answer(principal, body.question, model_tier=body.model_tier)
    rid = await container.feedback.record_response(principal, kind=ResponseKind.RAG, prompt_refs=result.prompt_refs)
    return RagResponse(
        answer=result.answer,
        citations=list(result.citations),
        grounded=result.grounded,
        usage=result.usage,
        cached=result.cached,
        prompt_refs=list(result.prompt_refs),
        response_id=rid,
    )
