"""Conversation, LLM request/response and streaming value objects."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(_Frozen):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(_Frozen):
    role: Role
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


class ToolSpec(_Frozen):
    """Tool schema advertised to the model."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(_Frozen):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CLIENT_DISCONNECT = "client_disconnect"
    PARTIAL_STOPPED = "partial_stopped"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


class Citation(_Frozen):
    """A pinned reference from an answer span back to a retrieved chunk."""

    marker: int
    document_id: str
    chunk_id: str
    quote: str = ""
    source: str | None = None


class LLMRequest(_Frozen):
    """Provider-agnostic completion request."""

    messages: tuple[Message, ...]
    model: str
    temperature: float = 0.0
    max_output_tokens: int = 512
    tools: tuple[ToolSpec, ...] = ()
    stop: tuple[str, ...] = ()
    metadata: dict[str, str] = Field(default_factory=dict)


class LLMResult(_Frozen):
    text: str
    usage: TokenUsage
    model: str
    provider: str
    finish_reason: FinishReason = FinishReason.STOP
    tool_calls: tuple[ToolCall, ...] = ()


class LLMChunk(_Frozen):
    """One streamed fragment. The final chunk carries ``usage`` and ``finish_reason``."""

    delta: str = ""
    usage: TokenUsage | None = None
    finish_reason: FinishReason | None = None


class StreamEventKind(StrEnum):
    DELTA = "delta"
    CITATION = "citation"
    USAGE = "usage"
    HEARTBEAT = "heartbeat"
    DONE = "done"
    ERROR = "error"


class StreamEvent(_Frozen):
    kind: StreamEventKind
    data: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(_Frozen):
    messages: tuple[Message, ...]
    model_tier: str | None = None
    temperature: float = 0.0
    max_output_tokens: int = 512
    session_id: str | None = None


class ChatResponse(_Frozen):
    text: str
    usage: TokenUsage
    model: str
    finish_reason: FinishReason
    citations: tuple[Citation, ...] = ()
    cached: bool = False
    prompt_refs: tuple[str, ...] = ()
