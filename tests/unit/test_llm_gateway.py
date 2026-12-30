"""Gateway: retry, breaker, fallback-before-first-token, no replay after first token."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from genai_platform.adapters.outbound.llm.fake import FakeLLM
from genai_platform.domain.errors import CircuitOpen, ProviderError, ProviderRejected
from genai_platform.domain.models.messages import LLMRequest, Message
from genai_platform.testing import ScriptedLLM, ScriptedTurn

REQ = LLMRequest(messages=(Message(role="user", content="hello world"),), model="x")


async def test_transient_errors_are_retried(make_container: Callable[..., Any]) -> None:
    flaky = FakeLLM(fail_times=2)
    c = await make_container(**{"llm:standard": flaky})
    llm = c.gateway.resolve(requested_tier=None, tenant_tier="standard", routing_key="k")
    result = await llm.complete(REQ)
    assert result.text == "Echo: hello world" and flaky.calls == 3
    assert result.model == "deterministic-chat"  # gateway sets the tier's model name


async def test_breaker_opens_then_falls_back_to_next_tier(make_container: Callable[..., Any]) -> None:
    down = FakeLLM(fail_times=10_000)
    c = await make_container(**{"llm:premium": down})
    for _ in range(3):  # retries exhaust, then fall back to standard each time
        llm = c.gateway.resolve(requested_tier="premium", tenant_tier="premium", routing_key="k")
        assert (await llm.complete(REQ)).text.startswith("Echo")
        assert llm.served is not None and llm.served.target.tier == "standard"
    assert c.breakers.snapshot()["premium/fake/deterministic-chat-premium"] == "open"
    calls = down.calls
    llm = c.gateway.resolve(requested_tier="premium", tenant_tier="premium", routing_key="k")
    await llm.complete(REQ)
    assert down.calls == calls  # open breaker: premium not even attempted


async def test_terminal_errors_do_not_fall_back(make_container: Callable[..., Any]) -> None:
    bad = FakeLLM(fail_times=1, error_factory=lambda: ProviderRejected("400 invalid"))
    c = await make_container(**{"llm:premium": bad})
    llm = c.gateway.resolve(requested_tier="premium", tenant_tier="premium", routing_key="k")
    with pytest.raises(ProviderRejected):
        await llm.complete(REQ)


async def test_stream_failure_after_first_token_is_not_replayed(make_container: Callable[..., Any]) -> None:
    class MidStreamFailure(ScriptedLLM):
        async def stream(self, request: LLMRequest) -> Any:  # type: ignore[override]
            self.requests.append(request)
            from genai_platform.domain.models.messages import LLMChunk

            yield LLMChunk(delta="partial")
            raise ProviderError("connection reset")

    flaky = MidStreamFailure([ScriptedTurn(text="x")])
    c = await make_container(**{"llm:standard": flaky})
    llm = c.gateway.resolve(requested_tier=None, tenant_tier="standard", routing_key="k")
    got = []
    with pytest.raises(ProviderError):
        async for chunk in llm.stream(REQ):
            got.append(chunk.delta)
    assert got == ["partial"] and len(flaky.requests) == 1


async def test_circuit_open_is_raised_when_no_fallback(make_container: Callable[..., Any]) -> None:
    c = await make_container(**{"llm:standard": FakeLLM(fail_times=10_000)})
    llm = c.gateway.resolve(requested_tier=None, tenant_tier="standard", routing_key="k")
    with pytest.raises(ProviderError):  # 3 attempts = threshold -> breaker opens
        await llm.complete(REQ)
    llm = c.gateway.resolve(requested_tier=None, tenant_tier="standard", routing_key="k")
    with pytest.raises(CircuitOpen):
        await llm.complete(REQ)
