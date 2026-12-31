"""Context packing/compaction, allocation, routing, pricing, cache keys."""

from __future__ import annotations

import pytest

from genai_platform.adapters.outbound._text import approx_tokens
from genai_platform.application.context.compactor import Compactor
from genai_platform.application.context.packer import ContextPacker
from genai_platform.domain.models.messages import Message, TokenUsage
from genai_platform.domain.models.rag import Chunk, RetrievalHit
from genai_platform.domain.policies.context_budget import ContextAllocation, allocate_context
from genai_platform.domain.policies.pricing import ModelPricing
from genai_platform.domain.policies.routing import fallback_chain, select_tier, stable_bucket
from genai_platform.domain.ports.cache import CacheScope, cache_key, is_cacheable, temperature_policy


def mkhit(i: int, words: int, score: float) -> RetrievalHit:
    return RetrievalHit(
        chunk=Chunk(chunk_id=f"c{i}", document_id=f"d{i}", tenant_id="t", text=" ".join(f"w{i}" for _ in range(words))),
        score=score,
    )


class TestPacker:
    def test_pins_contiguous_markers_skipping_oversized_chunks(self) -> None:
        packer = ContextPacker(approx_tokens)
        hits = [mkhit(1, 30, 0.9), mkhit(2, 500, 0.8), mkhit(3, 30, 0.7)]
        alloc = ContextAllocation(system=10, history=0, retrieval=200, output=100)
        packed = packer.pack(system_prompt="sys", question="what?", allocation=alloc, hits=hits)
        assert sorted(packed.citation_map) == [1, 2]
        assert packed.citation_map[2].chunk.chunk_id == "c3"  # renumbered after the skip
        assert packed.dropped_hits == 1
        assert packed.messages[0].content == "sys" and packed.messages[-1].content == "what?"
        assert "[2] (source: d3#c3)" in packed.messages[1].content
        assert packed.messages[1].content.count("<</untrusted_data>>") == 2

    def test_history_evicts_oldest_first_and_never_drops_question(self) -> None:
        packer = ContextPacker(approx_tokens)
        history = [Message(role="user", content="old " * 50), Message(role="assistant", content="recent reply")]
        alloc = ContextAllocation(system=10, history=20, retrieval=0, output=100)
        packed = packer.pack(system_prompt="sys", question="what?", allocation=alloc, history=history)
        assert [m.content for m in packed.messages] == ["sys", "recent reply", "what?"]
        assert packed.dropped_messages == 1

    def test_unused_retrieval_budget_rolls_into_history(self) -> None:
        packer = ContextPacker(approx_tokens)
        history = [Message(role="user", content="old " * 50)]
        alloc = ContextAllocation(system=10, history=20, retrieval=100, output=100)
        assert packer.pack(system_prompt="s", question="q", allocation=alloc, history=history).dropped_messages == 0

    def test_no_hits_no_context_block(self) -> None:
        packed = ContextPacker(approx_tokens).pack(
            system_prompt="s", question="q", allocation=ContextAllocation(system=1, history=10, retrieval=10, output=1)
        )
        assert [m.role for m in packed.messages] == ["system", "user"]


class TestCompactor:
    async def test_prunes_tool_outputs_and_summarizes_old_turns(self) -> None:
        c = Compactor(approx_tokens, max_tool_output_tokens=10, keep_recent=2)
        msgs = [
            Message(role="system", content="sys"),
            *[Message(role="user", content=f"turn {i}. details here") for i in range(6)],
            Message(role="tool", content="x " * 100),
        ]
        res = await c.compact(msgs, budget_tokens=20)
        assert res.pruned_tool_outputs == 1
        assert res.summary is not None and "turn 0" in res.summary
        assert res.messages[0].content == "sys" and "Summary" in res.messages[1].content
        assert len(res.messages) == 4

    async def test_noop_when_within_budget(self) -> None:
        msgs = [Message(role="user", content="hi")]
        res = await Compactor(approx_tokens).compact(msgs, budget_tokens=100)
        assert res.messages == msgs and res.summary is None


def test_allocate_context() -> None:
    a = allocate_context(1000, system_tokens=100, reserved_output_tokens=200, retrieval_share=0.5)
    assert (a.retrieval, a.history, a.output) == (350, 350, 200)
    with pytest.raises(ValueError):
        allocate_context(100, system_tokens=80, reserved_output_tokens=50)


class TestRouting:
    def test_requested_tier_must_be_allowed(self) -> None:
        assert select_tier("premium", "standard", routing_key="k", allowed_tiers=["standard"]) == "standard"
        assert select_tier("premium", "standard", routing_key="k", allowed_tiers=["standard", "premium"]) == "premium"

    def test_canary_is_sticky_and_proportional(self) -> None:
        picks = [
            select_tier(None, "standard", routing_key=f"user{i}", canary_tier="canary", canary_percent=20)
            for i in range(2000)
        ]
        share = picks.count("canary") / len(picks)
        assert 0.15 < share < 0.25
        assert select_tier(None, "standard", routing_key="u1", canary_tier="c", canary_percent=20) == select_tier(
            None, "standard", routing_key="u1", canary_tier="c", canary_percent=20
        )
        assert 0 <= stable_bucket("x") < 100

    def test_fallback_chain_cycle_safe(self) -> None:
        assert fallback_chain("a", {"a": ["b"], "b": ["a", "c"]}) == ["a", "b", "c"]


def test_pricing() -> None:
    p = ModelPricing(input_per_1k_usd=1.0, output_per_1k_usd=2.0)
    assert p.cost(TokenUsage(input_tokens=500, output_tokens=250)) == pytest.approx(1.0)


class TestCacheKeys:
    def test_key_includes_every_scope_dimension(self) -> None:
        scope = CacheScope(tenant_id="t", acl_hash="h", model_version="p/m@v", temperature_policy="t0")
        key = cache_key("exact", scope, "prompt")
        assert key.startswith("exact:t:h:p/m@v:t0:")
        variants = {
            cache_key("exact", scope.model_copy(update={f: "other"}), "prompt")
            for f in ("tenant_id", "acl_hash", "model_version", "temperature_policy")
        }
        assert key not in variants and len(variants) == 4

    def test_temperature_policy(self) -> None:
        assert temperature_policy(0.0) == "t0"
        assert temperature_policy(0.7) == "nocache"
        assert temperature_policy(0.3, cacheable_max=0.5) == "t0.3"
        assert not is_cacheable(
            CacheScope(tenant_id="t", acl_hash="h", model_version="m", temperature_policy="nocache")
        )
