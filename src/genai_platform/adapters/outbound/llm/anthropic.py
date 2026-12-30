"""Anthropic Messages API adapter (``anthropic`` SDK, imported lazily)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from genai_platform.adapters.outbound._text import approx_tokens
from genai_platform.adapters.outbound.llm._errors import map_http_error
from genai_platform.domain.errors import ProviderError
from genai_platform.domain.models.messages import FinishReason, LLMChunk, LLMRequest, LLMResult, TokenUsage, ToolCall

_FINISH = {
    "end_turn": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "tool_use": FinishReason.TOOL_CALLS,
    "stop_sequence": FinishReason.STOP,
}


class AnthropicLLM:
    def __init__(self, *, api_key_env: str = "ANTHROPIC_API_KEY", timeout_seconds: float = 60.0) -> None:
        import os

        import anthropic

        # TODO(live-adapter): requires ANTHROPIC_API_KEY.
        self._sdk = anthropic
        self._client = anthropic.AsyncAnthropic(
            api_key=os.environ.get(api_key_env), timeout=timeout_seconds, max_retries=0
        )  # retries are owned by application/resilience

    @property
    def provider(self) -> str:
        return "anthropic"

    def count_tokens(self, text: str) -> int:
        # TODO(live-adapter): use client.messages.count_tokens for exact counts.
        return approx_tokens(text) + 1

    def _params(self, request: LLMRequest) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        msgs: list[dict[str, Any]] = []
        for m in request.messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                msgs.append(
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}],
                    }
                )
            elif m.tool_calls:
                blocks: list[dict[str, Any]] = [{"type": "text", "text": m.content}] if m.content else []
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m.tool_calls]
                msgs.append({"role": "assistant", "content": blocks})
            else:
                msgs.append({"role": m.role, "content": m.content})
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "messages": msgs,
        }
        if system:
            params["system"] = system
        if request.tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters or {"type": "object"}}
                for t in request.tools
            ]
        return params

    def _map(self, exc: Exception) -> Exception:
        status = getattr(exc, "status_code", None)
        if isinstance(status, int):
            headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
            return map_http_error(status, provider="anthropic", headers=dict(headers), body=str(exc))
        return ProviderError(str(exc), provider="anthropic")

    async def complete(self, request: LLMRequest) -> LLMResult:
        try:
            msg = await self._client.messages.create(**self._params(request))  # TODO(live-adapter)
        except self._sdk.APIError as exc:
            raise self._map(exc) from exc
        text = "".join(b.text for b in msg.content if b.type == "text")
        calls = tuple(
            ToolCall(id=b.id, name=b.name, arguments=dict(b.input)) for b in msg.content if b.type == "tool_use"
        )
        return LLMResult(
            text=text,
            model=msg.model,
            provider=self.provider,
            usage=TokenUsage(input_tokens=msg.usage.input_tokens, output_tokens=msg.usage.output_tokens),
            finish_reason=_FINISH.get(msg.stop_reason or "end_turn", FinishReason.STOP),
            tool_calls=calls,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        try:
            async with self._client.messages.stream(**self._params(request)) as stream:  # TODO(live-adapter)
                async for text in stream.text_stream:
                    yield LLMChunk(delta=text)
                final = await stream.get_final_message()
                yield LLMChunk(
                    usage=TokenUsage(input_tokens=final.usage.input_tokens, output_tokens=final.usage.output_tokens),
                    finish_reason=_FINISH.get(final.stop_reason or "end_turn", FinishReason.STOP),
                )
        except self._sdk.APIError as exc:
            raise self._map(exc) from exc
