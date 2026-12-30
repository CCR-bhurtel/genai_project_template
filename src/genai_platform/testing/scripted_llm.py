"""LLM double that replays a script of turns: drives agent-loop, chaos and eval scenarios."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from genai_platform.domain.errors import DomainError
from genai_platform.domain.models.messages import (
    FinishReason,
    LLMChunk,
    LLMRequest,
    LLMResult,
    TokenUsage,
    ToolCall,
)


@dataclass(frozen=True)
class ScriptedTurn:
    text: str = ""
    tool_calls: Sequence[tuple[str, dict[str, Any]]] = ()
    output_tokens: int | None = None
    delay_seconds: float = 0.0
    error: DomainError | None = None
    chunk_delay_seconds: float = 0.0


TurnSource = ScriptedTurn | Callable[[LLMRequest, int], ScriptedTurn]


@dataclass
class ScriptedLLM:
    turns: Sequence[TurnSource]
    loop_last: bool = True
    provider_name: str = "scripted"
    requests: list[LLMRequest] = field(default_factory=list)
    closed_streams: int = 0

    @property
    def provider(self) -> str:
        return self.provider_name

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _turn(self, request: LLMRequest) -> ScriptedTurn:
        """Callable turns receive the 0-based *call number* (not the clamped script index)."""
        call_no = len(self.requests)
        self.requests.append(request)
        idx = call_no
        if idx >= len(self.turns):
            if not self.loop_last or not self.turns:
                return ScriptedTurn(text="(script exhausted)")
            idx = len(self.turns) - 1
        src = self.turns[idx]
        return src(request, call_no) if callable(src) else src

    def _usage(self, request: LLMRequest, turn: ScriptedTurn) -> TokenUsage:
        out = turn.output_tokens if turn.output_tokens is not None else max(1, len(turn.text.split()))
        return TokenUsage(input_tokens=sum(len(m.content.split()) for m in request.messages), output_tokens=out)

    async def complete(self, request: LLMRequest) -> LLMResult:
        turn = self._turn(request)
        if turn.delay_seconds:
            await asyncio.sleep(turn.delay_seconds)
        if turn.error is not None:
            raise turn.error
        n = len(self.requests)
        calls = tuple(
            ToolCall(id=f"call_{n}_{i}", name=name, arguments=args) for i, (name, args) in enumerate(turn.tool_calls)
        )
        return LLMResult(
            text=turn.text,
            usage=self._usage(request, turn),
            model=request.model,
            provider=self.provider,
            tool_calls=calls,
            finish_reason=FinishReason.TOOL_CALLS if calls else FinishReason.STOP,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        turn = self._turn(request)
        try:
            if turn.delay_seconds:
                await asyncio.sleep(turn.delay_seconds)
            if turn.error is not None:
                raise turn.error
            for i, w in enumerate(turn.text.split(" ")):
                if turn.chunk_delay_seconds:
                    await asyncio.sleep(turn.chunk_delay_seconds)
                yield LLMChunk(delta=w if i == 0 else " " + w)
            yield LLMChunk(usage=self._usage(request, turn), finish_reason=FinishReason.STOP)
        finally:
            self.closed_streams += 1
