"""Chat completion (JSON) and streaming (SSE)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from genai_platform.adapters.inbound.http.fastapi.dependencies import ContainerDep, DrainDep, PrincipalDep
from genai_platform.adapters.inbound.http.fastapi.sse import sse_stream
from genai_platform.domain.models.feedback import ResponseKind
from genai_platform.domain.models.messages import ChatRequest, ChatResponse, Message

router = APIRouter(prefix="/v1", tags=["chat"])


class ChatBody(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=200)
    model_tier: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=512, gt=0, le=32_000)
    session_id: str | None = Field(default=None, max_length=128)

    def to_request(self) -> ChatRequest:
        return ChatRequest(
            messages=tuple(self.messages),
            model_tier=self.model_tier,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            session_id=self.session_id,
        )


class ChatResult(ChatResponse):
    response_id: str  # pass to POST /v1/feedback


@router.post("/chat")
async def chat(body: ChatBody, container: ContainerDep, principal: PrincipalDep) -> ChatResult:
    result = await container.chat.complete(principal, body.to_request())
    rid = await container.feedback.record_response(
        principal, kind=ResponseKind.CHAT, model=result.model, prompt_refs=result.prompt_refs
    )
    return ChatResult(**result.model_dump(), response_id=rid)


@router.post("/chat/stream")
async def chat_stream(
    body: ChatBody, request: Request, container: ContainerDep, principal: PrincipalDep, drain: DrainDep
) -> StreamingResponse:
    cfg = container.settings.app
    # The id is announced up front (header) so the client can attach feedback to the stream.
    rid = uuid.uuid4().hex
    await container.feedback.record_response(principal, kind=ResponseKind.CHAT, response_id=rid)
    events = container.chat.stream(principal, body.to_request())
    return StreamingResponse(
        sse_stream(
            events,
            is_disconnected=request.is_disconnected,
            heartbeat_seconds=cfg.sse_heartbeat_seconds,
            poll_seconds=cfg.sse_disconnect_poll_seconds,
            should_stop=lambda: drain.draining,
            metrics=container.ports.metrics,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            "X-Response-Id": rid,
        },
    )
