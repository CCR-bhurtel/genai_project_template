"""LLM provider 429/503 storms through the *real* OpenAI-compatible adapter (httpx MockTransport)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from genai_platform.adapters.outbound.llm.openai_compat import OpenAICompatibleLLM
from genai_platform.domain.errors import ProviderRateLimited, ProviderRejected
from genai_platform.domain.models.messages import ChatRequest, LLMRequest, Message
from genai_platform.domain.models.tenancy import Principal


def ok_completion(text: str = "hi from provider") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "gpt-x",
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 4},
        },
    )


def sse_body(words: list[str]) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': w}}]})}\n\n" for w in words]
    lines.append(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n")
    lines.append(
        f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': len(words)}})}\n\n"
    )
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


async def test_retry_after_honored_then_success(make_container: Callable[..., Any], alice: Principal) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0.01"}, text="slow down")
        if len(calls) == 2:
            return httpx.Response(503, text="overloaded")
        return ok_completion()

    llm = OpenAICompatibleLLM(base_url="https://provider.test/v1", transport=httpx.MockTransport(handler))
    c = await make_container(**{"llm:standard": llm})
    gw = c.gateway.resolve(requested_tier=None, tenant_tier="standard", routing_key="k")
    result = await gw.complete(LLMRequest(messages=(Message(role="user", content="x"),), model="m"))
    assert result.text == "hi from provider" and result.usage.input_tokens == 7 and len(calls) == 3


async def test_503_storm_opens_breaker_and_falls_back(make_container: Callable[..., Any], alice: Principal) -> None:
    hits: list[int] = []

    def down(request: httpx.Request) -> httpx.Response:
        hits.append(1)
        return httpx.Response(503, text="down")

    premium = OpenAICompatibleLLM(base_url="https://provider.test/v1", transport=httpx.MockTransport(down))
    c = await make_container(**{"llm:premium": premium})
    acme = Principal(tenant_id="acme", user_id="u")
    for i in range(5):
        r = await c.chat.complete(acme, ChatRequest(messages=(Message(role="user", content=f"q{i}"),)))
        assert r.text.startswith("Echo")  # served by the standard fallback tier
    assert c.breakers.snapshot()["premium/fake/deterministic-chat-premium"] == "open"
    assert len(hits) == 3  # breaker stopped hammering the dead provider after the threshold


async def test_client_errors_are_terminal(make_container: Callable[..., Any]) -> None:
    llm = OpenAICompatibleLLM(
        base_url="https://p.test/v1", transport=httpx.MockTransport(lambda r: httpx.Response(400, text="bad"))
    )
    with pytest.raises(ProviderRejected):
        await llm.complete(LLMRequest(messages=(Message(role="user", content="x"),), model="m"))
    llm429 = OpenAICompatibleLLM(
        base_url="https://p.test/v1",
        transport=httpx.MockTransport(lambda r: httpx.Response(429, headers={"retry-after": "12"})),
    )
    with pytest.raises(ProviderRateLimited) as ei:
        await llm429.complete(LLMRequest(messages=(Message(role="user", content="x"),), model="m"))
    assert ei.value.retry_after_seconds == 12


async def test_streaming_parser_and_usage(make_container: Callable[..., Any], alice: Principal) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(
            200, content=sse_body(["Hello", " streaming", " world"]), headers={"content-type": "text/event-stream"}
        )

    llm = OpenAICompatibleLLM(base_url="https://p.test/v1", transport=httpx.MockTransport(handler))
    c = await make_container(**{"llm:standard": llm})
    resp = await c.chat.complete(alice, ChatRequest(messages=(Message(role="user", content="x"),)))
    assert resp.text == "Hello streaming world" and resp.usage.output_tokens == 3


async def test_incomplete_stream_never_finishes_successfully():
    from genai_platform.domain.errors import ProviderError

    model = OpenAICompatibleLLM(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
        )
    )
    try:
        with pytest.raises(ProviderError, match="incomplete"):
            async for _ in model.stream(LLMRequest(messages=(Message(role="user", content="question"),), model="test")):
                pass
    finally:
        await model.aclose()
