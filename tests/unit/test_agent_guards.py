"""Deadlines, budget guard, loop detector, ACL guard."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from genai_platform.application.guards.acl_guard import AclMode, filter_hits, is_visible
from genai_platform.application.guards.budget_guard import BudgetGuard
from genai_platform.application.guards.deadline import Deadline, DeadlinePolicy, guard_stream
from genai_platform.application.guards.loop_detector import LoopDetector, is_ping_pong
from genai_platform.domain.errors import DeadlineExceeded, FirstTokenTimeout, ReadTimeout
from genai_platform.domain.models.budgets import LoopSignature, RunBudget, StopReason, canonical_json
from genai_platform.domain.models.rag import Chunk, RetrievalHit
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.policies.loop_policy import Escalation, LoopPolicy, escalation_for
from genai_platform.testing import ManualClock


async def slow_stream(first: float, gap: float, n: int = 3, closed: list[bool] | None = None) -> AsyncIterator[int]:
    try:
        await asyncio.sleep(first)
        for i in range(n):
            if i:
                await asyncio.sleep(gap)
            yield i
    finally:
        if closed is not None:
            closed.append(True)


class TestDeadlines:
    async def test_ttft_timeout(self) -> None:
        policy = DeadlinePolicy(ttft_seconds=0.05, read_seconds=1, total_seconds=5)
        closed: list[bool] = []
        with pytest.raises(FirstTokenTimeout):
            async for _ in guard_stream(slow_stream(0.3, 0, closed=closed), policy, Deadline(5)):
                pass

    async def test_read_timeout_between_chunks(self) -> None:
        policy = DeadlinePolicy(ttft_seconds=1, read_seconds=0.05, total_seconds=5)
        got = []
        with pytest.raises(ReadTimeout):
            async for x in guard_stream(slow_stream(0, 0.3), policy, Deadline(5)):
                got.append(x)
        assert got == [0]

    async def test_total_deadline_wins(self) -> None:
        policy = DeadlinePolicy(ttft_seconds=10, read_seconds=10, total_seconds=0.08)
        with pytest.raises(DeadlineExceeded):
            async for _ in guard_stream(slow_stream(0, 0.05, n=10), policy, Deadline(0.08)):
                pass

    async def test_upstream_closed_on_early_consumer_exit(self) -> None:
        closed: list[bool] = []
        gen = guard_stream(slow_stream(0, 0, n=5, closed=closed), DeadlinePolicy(), Deadline(5))
        assert await anext(gen) == 0
        await gen.aclose()
        assert closed == [True]

    def test_deadline_bound(self) -> None:
        clock = ManualClock()
        d = Deadline(10, clock=clock)
        clock.advance(8)
        assert d.bound(5) == pytest.approx(2)
        clock.advance(3)
        with pytest.raises(DeadlineExceeded):
            d.check()


class TestBudgetGuard:
    def test_caps_in_priority_order(self) -> None:
        clock = ManualClock()
        g = BudgetGuard(
            RunBudget(max_steps=2, max_tool_calls=3, wall_clock_deadline_ms=10_000, max_cost_usd=1.0), clock=clock
        )
        assert g.check_before_step() is None
        g.record_step()
        g.record_step()
        assert g.check_before_step() is StopReason.MAX_STEPS
        g.add_cost(1.0)
        assert g.check_before_step() is StopReason.MAX_COST
        clock.advance(11)
        assert g.check_before_step() is StopReason.WALL_CLOCK_DEADLINE

    def test_projected_cost_and_tool_calls(self) -> None:
        g = BudgetGuard(RunBudget(max_tool_calls=3, max_cost_usd=1.0), clock=ManualClock())
        g.add_cost(0.9)
        assert g.check_before_step(estimated_step_cost_usd=0.2) is StopReason.MAX_COST
        g.record_tool_calls(2)
        assert g.check_tool_calls(1) is None
        assert g.check_tool_calls(2) is StopReason.MAX_TOOL_CALLS

    def test_restore_from_checkpoint_never_resets_caps(self) -> None:
        g = BudgetGuard(RunBudget(max_steps=5), clock=ManualClock())
        g.restore(steps=5, tool_calls=0, cost_usd=0)
        assert g.check_before_step() is StopReason.MAX_STEPS


class TestLoopDetector:
    def test_canonical_args_defeat_trivial_variation(self) -> None:
        a = LoopSignature.of("search", {"q": "Redis  Leases", "k": 5.0})
        b = LoopSignature.of("search", {"k": 5, "q": "redis leases"})
        assert a.digest == b.digest
        assert canonical_json({"b": [1, {"z": 1, "a": 2}]}) == '{"b":[1,{"a":2,"z":1}]}'

    def test_repeated_call_trips_at_limit(self) -> None:
        d = LoopDetector(LoopPolicy(repeated_call_limit=3))
        sig = LoopSignature.of("search", {"q": "x"})
        assert d.observe_action(sig) is None
        assert d.observe_action(sig) is None
        assert d.observe_action(sig) is StopReason.REPEATED_CALL

    def test_ping_pong_agents(self) -> None:
        d = LoopDetector(LoopPolicy(ping_pong_cycles=2))
        results = [d.observe_handoff(a) for a in ["A", "B", "A", "B"]]
        assert results[-1] is StopReason.PING_PONG and results[:-1] == [None, None, None]

    def test_ping_pong_actions(self) -> None:
        d = LoopDetector(LoopPolicy(ping_pong_cycles=2, repeated_call_limit=10))
        a, b = LoopSignature.of("get", {"id": 1}), LoopSignature.of("put", {"id": 1})
        out = [d.observe_action(s) for s in (a, b, a, b)]
        assert out[-1] is StopReason.PING_PONG

    def test_is_ping_pong_edge_cases(self) -> None:
        assert not is_ping_pong(["A", "A", "A", "A"], 2)
        assert not is_ping_pong(["A", "B", "C", "B"], 2)
        assert not is_ping_pong(["A", "B"], 2)

    def test_stall_requires_no_tokens_and_no_new_state(self) -> None:
        d = LoopDetector(LoopPolicy(stall_window=2, stall_min_token_delta=5))
        assert d.observe_step(output_tokens=1, state_hash="s1") is None  # new state = progress
        assert d.observe_step(output_tokens=50, state_hash="s1") is None  # tokens = progress
        assert d.observe_step(output_tokens=1, state_hash="s1") is None
        assert d.observe_step(output_tokens=1, state_hash="s1") is StopReason.STALL

    def test_escalation(self) -> None:
        assert escalation_for(StopReason.PING_PONG) is Escalation.HUMAN_REVIEW
        assert escalation_for(StopReason.MAX_COST) is Escalation.RETURN_PARTIAL
        assert escalation_for(StopReason.LEASE_LOST) is Escalation.DEAD_LETTER


def hit(cid: str, tenant: str, acl: set[str]) -> RetrievalHit:
    return RetrievalHit(
        chunk=Chunk(chunk_id=cid, document_id=cid, tenant_id=tenant, text="t", acl=frozenset(acl)), score=1.0
    )


class TestAclGuard:
    alice = Principal(tenant_id="t1", user_id="alice", groups=frozenset({"eng"}))

    def test_cross_tenant_always_denied(self) -> None:
        for mode in AclMode:
            assert not is_visible(hit("x", "t2", {"eng"}).chunk, self.alice, mode)

    def test_strict_denies_empty_acl(self) -> None:
        assert not is_visible(hit("x", "t1", set()).chunk, self.alice, AclMode.STRICT)
        assert is_visible(hit("x", "t1", set()).chunk, self.alice, AclMode.TENANT)

    def test_group_user_and_tenant_principals(self) -> None:
        decision = filter_hits(
            [
                hit("g", "t1", {"eng"}),
                hit("u", "t1", {"user:alice"}),
                hit("t", "t1", {"tenant:t1"}),
                hit("no", "t1", {"sales"}),
                hit("x", "t2", {"eng"}),
            ],
            self.alice,
            AclMode.STRICT,
        )
        assert [h.chunk.chunk_id for h in decision.allowed] == ["g", "u", "t"]
        assert [h.chunk.chunk_id for h in decision.denied] == ["no", "x"]

    def test_acl_hash_differs_per_principal_set(self) -> None:
        bob = Principal(tenant_id="t1", user_id="bob", groups=frozenset({"eng"}))
        assert self.alice.acl_hash != bob.acl_hash
        same = Principal(tenant_id="t1", user_id="alice", groups=frozenset({"eng"}))
        assert self.alice.acl_hash == same.acl_hash
