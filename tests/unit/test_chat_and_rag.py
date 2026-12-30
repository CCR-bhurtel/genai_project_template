"""Chat streaming billing/caching and RAG pipeline behaviour."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from genai_platform.adapters.outbound.llm.fake import FakeLLM
from genai_platform.adapters.outbound.rerankers.fake import OverlapReranker
from genai_platform.application.use_cases.rag_answer import NO_CONTEXT_ANSWER, extract_citations
from genai_platform.application.use_cases.retrieval import rrf_fuse
from genai_platform.domain.errors import QuotaExceeded
from genai_platform.domain.models.leases import ReservationStatus
from genai_platform.domain.models.messages import ChatRequest, FinishReason, Message, StreamEventKind
from genai_platform.domain.models.rag import Chunk, RetrievalHit, RetrievalMode
from genai_platform.domain.models.tenancy import Principal
from genai_platform.testing import ScriptedLLM, ScriptedTurn
from tests.conftest import SAMPLE_DOCS

REQ = ChatRequest(messages=(Message(role="user", content="tell me about leases"),))


async def ingest_samples(c: Any) -> None:
    for d in SAMPLE_DOCS:
        await c.ingest.ingest(d)


class TestChat:
    async def test_complete_settles_and_caches_deterministic_response(
        self, make_container: Callable[..., Any], alice: Principal
    ) -> None:
        c = await make_container()
        r1 = await c.chat.complete(alice, REQ)
        assert r1.text == "Echo: tell me about leases" and not r1.cached and r1.usage.output_tokens > 0
        entries = await c.ports.ledger.entries("default")
        assert len(entries) == 1 and entries[0].cost_usd > 0 and not entries[0].partial
        r2 = await c.chat.complete(alice, REQ)
        assert r2.cached and r2.text == r1.text
        assert len(await c.ports.ledger.entries("default")) == 1  # cache hit costs nothing

    async def test_cache_is_acl_scoped(
        self, make_container: Callable[..., Any], alice: Principal, bob: Principal
    ) -> None:
        c = await make_container()
        await c.chat.complete(alice, REQ)
        assert not (await c.chat.complete(bob, REQ)).cached

    async def test_nonzero_temperature_never_cached(self, make_container: Callable[..., Any], alice: Principal) -> None:
        c = await make_container()
        req = REQ.model_copy(update={"temperature": 0.7})
        await c.chat.complete(alice, req)
        assert not (await c.chat.complete(alice, req)).cached

    async def test_client_disconnect_bills_partial_and_skips_cache(
        self, make_container: Callable[..., Any], settings_factory: Callable[..., Any], alice: Principal
    ) -> None:
        llm = ScriptedLLM([ScriptedTurn(text="one two three four five six seven eight", chunk_delay_seconds=0.01)])
        # No streaming output guard here: its holdback window would batch these tiny deltas.
        c = await make_container(settings=settings_factory(guardrails={"enabled": False}), **{"llm:standard": llm})
        stream = c.chat.stream(alice, REQ)
        seen = []
        async for ev in stream:
            if ev.kind is StreamEventKind.DELTA:
                seen.append(ev.data["text"])
            if len(seen) == 3:
                break
        await stream.aclose()  # what the SSE adapter does on disconnect
        [entry] = await c.ports.ledger.entries("default")
        assert entry.partial and entry.output_tokens == 3  # exactly what was generated
        assert llm.closed_streams == 1  # upstream connection released
        assert c.ports.metrics.counters["chat.client_disconnect"] == 1
        assert not (await c.chat.complete(alice, REQ)).cached

    async def test_provider_failure_before_output_refunds_everything(
        self, make_container: Callable[..., Any], alice: Principal
    ) -> None:
        c = await make_container(**{"llm:standard": FakeLLM(fail_times=100)})
        events = [ev async for ev in c.chat.stream(alice, REQ)]
        assert events[-1].kind is StreamEventKind.ERROR and events[-1].data["retryable"]
        assert await c.ports.ledger.entries("default") == []
        assert await c.ports.rate_limiter.current_tokens("default", "fake:deterministic-chat") == 0

    async def test_quota_exceeded(
        self, make_container: Callable[..., Any], settings_factory: Callable[..., Any], alice: Principal
    ) -> None:
        s = settings_factory(tenants={"default": {"tenant_id": "default", "rpm": 1, "tpm": 100000}})
        c = await make_container(settings=s)
        await c.chat.complete(alice, REQ.model_copy(update={"temperature": 1.0}))
        with pytest.raises(QuotaExceeded) as ei:
            await c.chat.complete(alice, REQ.model_copy(update={"temperature": 1.0}))
        assert ei.value.retry_after_seconds > 0

    async def test_stream_event_order(self, make_container: Callable[..., Any], alice: Principal) -> None:
        c = await make_container()
        kinds = [ev.kind for ev in [ev async for ev in c.chat.stream(alice, REQ)]]
        assert kinds[-2:] == [StreamEventKind.USAGE, StreamEventKind.DONE]
        assert all(k is StreamEventKind.DELTA for k in kinds[:-2])


class TestRetrieval:
    def test_rrf_fuse_weights_and_dedup(self) -> None:
        mk = lambda c: RetrievalHit(chunk=Chunk(chunk_id=c, document_id=c, tenant_id="t", text=c), score=0)  # noqa: E731
        fused = rrf_fuse([([mk("a"), mk("b")], 1.0), ([mk("b"), mk("c")], 1.0)], k=60, top_k=3)
        assert [h.chunk.chunk_id for h in fused] == ["b", "a", "c"]
        fused = rrf_fuse([([mk("a"), mk("b")], 0.0), ([mk("b"), mk("c")], 1.0)], k=60, top_k=3)
        assert fused[0].chunk.chunk_id == "b"

    @pytest.mark.parametrize("mode", list(RetrievalMode))
    async def test_modes(
        self, mode: RetrievalMode, make_container: Callable[..., Any], settings_factory: Callable[..., Any]
    ) -> None:
        c = await make_container(settings=settings_factory(rag={"retrieval": {"mode": mode.value}}))
        await ingest_samples(c)
        hits = await c.retriever.retrieve("default", "redis lease fencing token")
        assert hits[0].chunk.document_id == "runbook-redis"
        assert all(h.chunk.tenant_id == "default" for h in hits)

    async def test_hybrid_degrades_when_one_side_fails(self, make_container: Callable[..., Any]) -> None:
        class Broken:
            async def search(self, *a: Any, **k: Any) -> Any:
                raise ConnectionError("lexical down")

            async def index(self, chunks: Any) -> int:
                return len(chunks)

            async def delete_document(self, *a: Any) -> int:
                return 0

        c = await make_container(lexical=Broken())
        await ingest_samples(c)
        hits = await c.retriever.retrieve("default", "redis lease fencing")
        assert hits and c.ports.metrics.counters["retrieval.degraded"] == 1


class TestRag:
    async def test_grounded_answer_with_valid_citation(
        self, make_container: Callable[..., Any], alice: Principal
    ) -> None:
        c = await make_container()
        await ingest_samples(c)
        ans = await c.rag.answer(alice, "How do redis leases block stale writers?")
        assert ans.grounded and ans.citations[0].document_id == "runbook-redis"
        assert "[1]" in ans.answer

    async def test_acl_filters_before_llm_and_never_leaks(
        self, make_container: Callable[..., Any], bob: Principal
    ) -> None:
        llm = FakeLLM()
        c = await make_container(**{"llm:standard": llm})
        await ingest_samples(c)
        ans = await c.rag.answer(bob, "redis lease fencing token")
        docs = {h.chunk.document_id for h in ans.hits}
        assert "runbook-redis" not in docs and "other-tenant-secret" not in docs
        assert ans.acl_denied >= 1

    async def test_no_visible_context_skips_llm(self, make_container: Callable[..., Any]) -> None:
        llm = FakeLLM()
        c = await make_container(**{"llm:standard": llm})
        stranger = Principal(tenant_id="default", user_id="eve", groups=frozenset())
        await c.ingest.ingest(SAMPLE_DOCS[0])
        ans = await c.rag.answer(stranger, "redis lease")
        assert ans.answer == NO_CONTEXT_ANSWER and not ans.grounded and llm.calls == 0

    async def test_reranker_timeout_falls_back(
        self, make_container: Callable[..., Any], settings_factory: Callable[..., Any], alice: Principal
    ) -> None:
        s = settings_factory(rag={"reranker": {"enabled": True, "timeout_seconds": 0.02}})
        c = await make_container(settings=s, reranker=OverlapReranker(delay_seconds=0.5))
        await ingest_samples(c)
        ans = await c.rag.answer(alice, "redis lease fencing")
        assert ans.rerank_fallback and not ans.reranked and ans.grounded

    async def test_hallucinated_citation_is_stripped_and_ungrounded(
        self, make_container: Callable[..., Any], alice: Principal
    ) -> None:
        c = await make_container(
            **{"llm:standard": ScriptedLLM([ScriptedTurn(text="Leases use TTLs [1] and magic [7].")])}
        )
        await ingest_samples(c)
        ans = await c.rag.answer(alice, "redis lease fencing")
        assert "[7]" not in ans.answer and not ans.grounded

    def test_extract_citations(self) -> None:
        h = RetrievalHit(chunk=Chunk(chunk_id="c", document_id="d", tenant_id="t", text="txt"), score=1)
        text, cites, invalid = extract_citations("a [1] b [1] c [2]", {1: h})
        assert text == "a [1] b [1] c " and [x.marker for x in cites] == [1] and invalid == 1


class TestIngest:
    async def test_idempotent_reingest(self, make_container: Callable[..., Any]) -> None:
        c = await make_container()
        doc = SAMPLE_DOCS[0]
        r1 = await c.ingest.ingest(doc)
        r2 = await c.ingest.ingest(doc)
        assert r2.skipped and r2.version == r1.version  # unchanged content + index profile: no work
        hits = await c.retriever.retrieve("default", "redis lease")
        assert len({h.chunk.chunk_id for h in hits}) == len(hits) == r1.chunks
        assert len(await c.ports.outbox.fetch_unpublished()) == 1
        r3 = await c.ingest.ingest(doc, force=True)  # forced re-index is still idempotent in the stores
        assert r3.chunks == r1.chunks and not r3.skipped
        hits = await c.retriever.retrieve("default", "redis lease")
        assert len({h.chunk.chunk_id for h in hits}) == len(hits) == r1.chunks

    async def test_fence_check_aborts_before_writes(self, make_container: Callable[..., Any]) -> None:
        from genai_platform.domain.errors import LeaseLost

        c = await make_container()

        async def lost() -> None:
            raise LeaseLost("superseded")

        with pytest.raises(LeaseLost):
            await c.ingest.ingest(SAMPLE_DOCS[0], fence_check=lost)
        assert await c.retriever.retrieve("default", "redis") == []

    def test_chunking_overlap(self) -> None:
        from genai_platform.application.use_cases.ingest_pipeline import chunk_text

        text = " ".join(f"w{i}" for i in range(200))
        chunks = chunk_text(text, size=100, overlap=20)
        assert all(len(ch) <= 100 for ch in chunks) and len(chunks) > 5
        assert chunks[0].split()[-1] in chunks[1]  # overlap carries context forward
        with pytest.raises(ValueError):
            chunk_text("x", size=10, overlap=10)


async def test_reservation_lifecycle_visible_in_ledger(make_container: Callable[..., Any], alice: Principal) -> None:
    c = await make_container()
    await c.chat.complete(alice, REQ.model_copy(update={"temperature": 1.0}))
    ledger = c.ports.ledger
    statuses = {r.status for r in ledger._res.values()}
    assert statuses == {ReservationStatus.SETTLED}
    _ = asyncio  # keep import for pytest-asyncio auto mode
    _ = FinishReason
