"""LLM, embedding, reranker and telemetry adapters: structural + behavioural contracts."""

from __future__ import annotations

from typing import Any

import pytest

from genai_platform.adapters.outbound.embeddings.fake import HashingEmbedder
from genai_platform.adapters.outbound.llm.fake import FakeLLM
from genai_platform.adapters.outbound.rerankers.fake import OverlapReranker
from genai_platform.adapters.outbound.rerankers.noop import NoopReranker
from genai_platform.adapters.outbound.telemetry.fanout import FanoutTracer
from genai_platform.adapters.outbound.telemetry.memory import RecordingMetrics, RecordingTracer
from genai_platform.adapters.outbound.telemetry.noop import NoopAuditLog, NoopMetrics, NoopTracer
from genai_platform.domain.models.messages import FinishReason, LLMRequest, Message, ToolSpec
from genai_platform.domain.models.rag import Chunk, RetrievalHit
from genai_platform.domain.ports.llm import EmbeddingPort, LLMPort, RerankerPort
from genai_platform.domain.ports.telemetry import AuditLogPort, GenAI, MetricsPort, TracerPort
from genai_platform.testing import ScriptedLLM, ScriptedTurn


class LLMContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, LLMPort)

    async def test_stream_ends_with_usage_and_matches_complete(self, port: LLMPort) -> None:
        req = LLMRequest(messages=(Message(role="user", content="hello there world"),), model="m")
        chunks = [c async for c in port.stream(req)]
        final = chunks[-1]
        assert final.usage is not None and final.finish_reason is not None
        assert final.usage.output_tokens > 0
        text = "".join(c.delta for c in chunks)
        assert text == (await port.complete(req)).text

    async def test_stream_close_releases_upstream(self, port: Any) -> None:
        req = LLMRequest(messages=(Message(role="user", content="one two three four five"),), model="m")
        gen = port.stream(req)
        await anext(gen)
        await gen.aclose()
        assert port.closed_streams >= 1


class TestFakeLLM(LLMContract):
    @pytest.fixture
    def port(self) -> Any:
        return FakeLLM()

    async def test_tool_call_then_answer(self, port: FakeLLM) -> None:
        tools = (ToolSpec(name="search"),)
        r1 = await port.complete(LLMRequest(messages=(Message(role="user", content="q"),), model="m", tools=tools))
        assert r1.finish_reason is FinishReason.TOOL_CALLS and r1.tool_calls[0].name == "search"

    async def test_respects_max_output_tokens(self, port: FakeLLM) -> None:
        req = LLMRequest(messages=(Message(role="user", content="a b c d e f g h"),), model="m", max_output_tokens=3)
        r = await port.complete(req)
        assert r.finish_reason is FinishReason.LENGTH and port.count_tokens(r.text) <= 3


class TestScriptedLLM(LLMContract):
    @pytest.fixture
    def port(self) -> Any:
        return ScriptedLLM([ScriptedTurn(text="hello there world")])


class TestHashingEmbedder:
    async def test_contract(self) -> None:
        e = HashingEmbedder(dimensions=64)
        assert isinstance(e, EmbeddingPort)
        a, b, c = await e.embed(["redis lease fencing", "fencing redis leases", "holiday calendar"])
        assert len(a) == 64
        dot = lambda x, y: sum(p * q for p, q in zip(x, y, strict=True))  # noqa: E731
        assert dot(a, b) > dot(a, c)
        assert (await e.embed(["redis lease fencing"]))[0] == a  # deterministic


def _hits() -> list[RetrievalHit]:
    mk = lambda i, t: RetrievalHit(chunk=Chunk(chunk_id=i, document_id=i, tenant_id="t", text=t), score=0.1)  # noqa: E731
    return [mk("a", "holiday calendar"), mk("b", "redis lease fencing token"), mk("c", "redis")]


@pytest.mark.parametrize("reranker", [NoopReranker(), OverlapReranker()])
async def test_reranker_contract(reranker: Any) -> None:
    assert isinstance(reranker, RerankerPort)
    out = await reranker.rerank("redis fencing", _hits(), top_n=2)
    assert len(out) == 2
    assert {h.chunk.chunk_id for h in out} <= {"a", "b", "c"}  # never invents chunks


async def test_overlap_reranker_orders_by_relevance() -> None:
    out = await OverlapReranker().rerank("redis fencing", _hits(), top_n=3)
    assert out[0].chunk.chunk_id == "b"


@pytest.mark.parametrize("tracer", [NoopTracer(), RecordingTracer(), FanoutTracer([RecordingTracer(), NoopTracer()])])
async def test_tracer_contract(tracer: Any) -> None:
    assert isinstance(tracer, TracerPort)
    with tracer.span("chat", {GenAI.OPERATION_NAME: "chat"}) as span:
        span.set_attribute(GenAI.USAGE_INPUT_TOKENS, 3)
        span.record_exception(RuntimeError("x"))
    await tracer.flush()


@pytest.mark.parametrize("metrics", [NoopMetrics(), RecordingMetrics()])
def test_metrics_contract(metrics: Any) -> None:
    assert isinstance(metrics, MetricsPort)
    metrics.increment("x", tags={"a": "b"})
    metrics.observe("y", 1.5)


async def test_audit_contract() -> None:
    audit = NoopAuditLog()
    assert isinstance(audit, AuditLogPort)
    await audit.write("e", tenant_id="t", data={})
