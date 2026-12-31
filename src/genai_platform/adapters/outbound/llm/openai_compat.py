"""OpenAI-compatible Chat Completions adapter (OpenAI, Azure OpenAI, vLLM, Together, Groq, ...).

Uses raw ``httpx`` (no SDK) so connect/read timeouts are explicit and stream closing on client
disconnect is under our control: closing the async generator closes the HTTP response.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

from genai_platform.adapters.outbound._text import approx_tokens
from genai_platform.adapters.outbound.llm._errors import map_http_error
from genai_platform.domain.errors import ConnectTimeout, ProviderError
from genai_platform.domain.models.messages import (
    FinishReason,
    LLMChunk,
    LLMRequest,
    LLMResult,
    Message,
    TokenUsage,
    ToolCall,
)

_FINISH = {
    "content_filter": FinishReason.CONTENT_FILTER,
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALLS,
}


def to_openai_messages(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        d: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_call_id:
            d["tool_call_id"] = m.tool_call_id
        if m.tool_calls:
            d["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in m.tool_calls
            ]
        out.append(d)
    return out


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        provider: str = "openai",
        connect_timeout_seconds: float = 3.0,
        read_timeout_seconds: float = 30.0,
        transport: Any = None,
    ) -> None:
        """``transport`` (an ``httpx.AsyncBaseTransport``) lets tests run the real request/stream
        parsing code against ``httpx.MockTransport`` with no network."""
        import httpx

        self._provider = provider
        self._api_key_env = api_key_env
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(read_timeout_seconds, connect=connect_timeout_seconds),
            transport=transport,
        )

    @property
    def provider(self) -> str:
        return self._provider

    def count_tokens(self, text: str) -> int:
        # TODO(live-adapter): use the model's tokenizer (e.g. tiktoken) for exact packing.
        return approx_tokens(text) + 1

    def _headers(self) -> dict[str, str]:
        key = os.environ.get(self._api_key_env, "")
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _body(self, request: LLMRequest, *, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": to_openai_messages(request.messages),
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if request.stop:
            body["stop"] = list(request.stop)
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return body

    async def complete(self, request: LLMRequest) -> LLMResult:
        import httpx

        try:
            # TODO(live-adapter): requires OPENAI_API_KEY (or provider key) and network access.
            resp = await self._client.post(
                "/chat/completions", json=self._body(request, stream=False), headers=self._headers()
            )
        except httpx.ConnectTimeout as exc:
            raise ConnectTimeout(str(exc)) from exc
        except httpx.TransportError as exc:
            raise ProviderError(str(exc), provider=self._provider) from exc
        if resp.status_code >= 400:
            raise map_http_error(resp.status_code, provider=self._provider, headers=resp.headers, body=resp.text)
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]
        calls = tuple(
            ToolCall(id=c["id"], name=c["function"]["name"], arguments=json.loads(c["function"]["arguments"] or "{}"))
            for c in msg.get("tool_calls") or []
        )
        usage = data.get("usage") or {}
        return LLMResult(
            text=msg.get("content") or "",
            model=data.get("model", request.model),
            provider=self._provider,
            usage=TokenUsage(
                input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0)
            ),
            finish_reason=_FINISH.get(choice.get("finish_reason") or "stop", FinishReason.STOP),
            tool_calls=calls,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        import httpx

        try:
            # TODO(live-adapter): requires OPENAI_API_KEY (or provider key) and network access.
            async with self._client.stream(
                "POST", "/chat/completions", json=self._body(request, stream=True), headers=self._headers()
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    raise map_http_error(resp.status_code, provider=self._provider, headers=resp.headers, body=body)
                finish: FinishReason | None = None
                usage = None
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    if data.get("usage"):
                        u = data["usage"]
                        usage = TokenUsage(
                            input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0)
                        )
                    for choice in data.get("choices") or []:
                        delta = (choice.get("delta") or {}).get("content")
                        if delta:
                            yield LLMChunk(delta=delta)
                        if choice.get("finish_reason"):
                            finish = _FINISH.get(choice["finish_reason"], FinishReason.ERROR)
                if finish is None:
                    raise ProviderError("incomplete upstream stream", provider=self._provider)
                yield LLMChunk(usage=usage, finish_reason=finish)
        except (ValueError, TypeError, KeyError) as exc:
            raise ProviderError("invalid upstream stream", provider=self._provider) from exc
        except httpx.ConnectTimeout as exc:
            raise ConnectTimeout(str(exc)) from exc
        except httpx.TransportError as exc:
            raise ProviderError(str(exc), provider=self._provider) from exc

    async def aclose(self) -> None:
        await self._client.aclose()
