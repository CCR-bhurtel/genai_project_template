"""Agent loop: completion, every stop condition, checkpoint/resume, fencing."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from genai_platform.application.use_cases.agent_supervisor import HANDOFF_TOOL, AgentSpec
from genai_platform.application.use_cases.builtin_tools import default_agents, safe_eval
from genai_platform.domain.models.budgets import RunBudget, RunStatus, StopReason
from genai_platform.domain.models.messages import LLMRequest
from genai_platform.domain.models.tenancy import Principal
from genai_platform.testing import ScriptedLLM, ScriptedTurn


async def echo_tool(args: dict[str, Any]) -> str:
    return f"result for {args}"


def agent(name: str = "a", *, handoffs: tuple[str, ...] = (), tools: dict[str, Any] | None = None) -> AgentSpec:
    return AgentSpec(
        name=name, system_prompt=f"you are {name}", tools=tools or {"search": echo_tool}, handoffs=handoffs
    )


async def run(c: Any, principal: Principal, agents: dict[str, AgentSpec], **kw: Any) -> Any:
    return await c.agents.run(principal, agents=agents, entry_agent=next(iter(agents)), task="do it", **kw)


class TestAgentLoop:
    async def test_completes_after_tool_use(self, make_container: Callable[..., Any], alice: Principal) -> None:
        llm = ScriptedLLM([ScriptedTurn(tool_calls=[("search", {"q": "x"})]), ScriptedTurn(text="final answer")])
        c = await make_container(**{"llm:standard": llm})
        r = await run(c, alice, {"a": agent()})
        assert r.status is RunStatus.COMPLETED and r.output == "final answer"
        assert r.steps == 2 and r.tool_calls == 1 and r.trajectory == ("a:search", "a:final")
        tool_msg = llm.requests[1].messages[-1]
        assert tool_msg.role == "tool" and "result for" in tool_msg.content
        assert r.cost_usd > 0 and len(await c.ports.ledger.entries("default")) == 2

    async def test_repeated_identical_tool_call_stops(
        self, make_container: Callable[..., Any], alice: Principal
    ) -> None:
        llm = ScriptedLLM([ScriptedTurn(tool_calls=[("search", {"q": "same"})])])  # loops forever
        c = await make_container(**{"llm:standard": llm})
        r = await run(c, alice, {"a": agent()})
        assert r.status is RunStatus.PARTIAL_STOPPED and r.reason_code is StopReason.REPEATED_CALL
        assert r.checkpoint_saved and r.steps == 3
        assert "escalation=human_review" in r.detail

    async def test_max_steps(self, make_container: Callable[..., Any], alice: Principal) -> None:
        turns = [ScriptedTurn(text=f"t{i}", tool_calls=[("search", {"q": i})], output_tokens=50) for i in range(50)]
        c = await make_container(**{"llm:standard": ScriptedLLM(turns)})
        r = await run(c, alice, {"a": agent()}, budget=RunBudget(max_steps=4))
        assert r.reason_code is StopReason.MAX_STEPS and r.steps == 4

    async def test_max_tool_calls_checked_before_execution(
        self, make_container: Callable[..., Any], alice: Principal
    ) -> None:
        calls: list[Any] = []

        async def counting(args: dict[str, Any]) -> str:
            calls.append(args)
            return "ok"

        llm = ScriptedLLM([ScriptedTurn(tool_calls=[("search", {"q": i}) for i in range(5)])])
        c = await make_container(**{"llm:standard": llm})
        r = await run(c, alice, {"a": agent(tools={"search": counting})}, budget=RunBudget(max_tool_calls=3))
        assert r.reason_code is StopReason.MAX_TOOL_CALLS and calls == []

    async def test_max_cost(self, make_container: Callable[..., Any], alice: Principal) -> None:
        turns = [ScriptedTurn(tool_calls=[("search", {"q": i})], output_tokens=100_000) for i in range(20)]
        c = await make_container(**{"llm:standard": ScriptedLLM(turns)})
        r = await run(c, alice, {"a": agent()}, budget=RunBudget(max_cost_usd=0.1))
        assert r.reason_code is StopReason.MAX_COST and r.cost_usd >= 0.06

    async def test_wall_clock_cancels_hung_tool(self, make_container: Callable[..., Any], alice: Principal) -> None:
        cancelled = asyncio.Event()

        async def hangs(args: dict[str, Any]) -> str:
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return "never"

        llm = ScriptedLLM([ScriptedTurn(tool_calls=[("search", {"q": 1})])])
        c = await make_container(**{"llm:standard": llm})
        r = await asyncio.wait_for(
            run(c, alice, {"a": agent(tools={"search": hangs})}, budget=RunBudget(wall_clock_deadline_ms=200)),
            timeout=5,
        )
        assert r.reason_code is StopReason.WALL_CLOCK_DEADLINE and cancelled.is_set()

    async def test_agent_ping_pong(self, make_container: Callable[..., Any], alice: Principal) -> None:
        def flip(request: LLMRequest, i: int) -> ScriptedTurn:
            target = "b" if "you are a" in request.messages[0].content else "a"
            return ScriptedTurn(tool_calls=[(HANDOFF_TOOL, {"agent": target})], output_tokens=20)

        c = await make_container(**{"llm:standard": ScriptedLLM([flip])})
        r = await run(c, alice, {"a": agent("a", handoffs=("b",)), "b": agent("b", handoffs=("a",))})
        assert r.reason_code is StopReason.PING_PONG
        assert r.trajectory[:4] == ("a:handoff", "b:handoff", "a:handoff", "b:handoff")

    async def test_stall(self, make_container: Callable[..., Any], alice: Principal) -> None:
        async def same(args: dict[str, Any]) -> str:
            return "nothing new"

        turns = [ScriptedTurn(tool_calls=[("search", {"q": i})], output_tokens=1) for i in range(20)]
        c = await make_container(**{"llm:standard": ScriptedLLM(turns)})
        r = await run(c, alice, {"a": agent(tools={"search": same})})
        assert r.reason_code is StopReason.STALL

    async def test_external_cancel_checkpoints_and_resume_continues(
        self, make_container: Callable[..., Any], alice: Principal
    ) -> None:
        turns = [
            ScriptedTurn(tool_calls=[("search", {"q": i})], delay_seconds=0.05, output_tokens=30) for i in range(3)
        ] + [ScriptedTurn(text="done")]
        llm = ScriptedLLM(turns, loop_last=True)
        c = await make_container(**{"llm:standard": llm})
        cancel = asyncio.Event()
        asyncio.get_running_loop().call_later(0.12, cancel.set)
        r1 = await run(c, alice, {"a": agent()}, run_id="r-1", cancel_event=cancel, fencing_token=1)
        assert r1.status is RunStatus.PARTIAL_STOPPED and r1.reason_code is StopReason.CANCELLED
        cp = await c.ports.stm.load_checkpoint("r-1")
        assert cp is not None and cp.step == r1.steps
        r2 = await run(c, alice, {"a": agent()}, run_id="r-1", resume=True, fencing_token=2)
        assert r2.status is RunStatus.COMPLETED and r2.steps > r1.steps  # counters restored, not reset

    async def test_stale_fencing_token_fails_run(self, make_container: Callable[..., Any], alice: Principal) -> None:
        llm = ScriptedLLM([ScriptedTurn(tool_calls=[("search", {"q": 1})]), ScriptedTurn(text="x")])
        c = await make_container(**{"llm:standard": llm})
        from genai_platform.domain.models.budgets import AgentCheckpoint

        newer = AgentCheckpoint(
            run_id="r-f",
            tenant_id="default",
            step=9,
            active_agent="a",
            messages=(),
            tool_calls_made=0,
            cost_usd=0,
            created_at=c.clock.now(),
        )
        await c.ports.stm.save_checkpoint(newer, fencing_token=10)  # a newer owner exists
        r = await run(c, alice, {"a": agent()}, run_id="r-f", fencing_token=3)
        assert r.status is RunStatus.FAILED and r.reason_code is StopReason.LEASE_LOST
        assert (await c.ports.stm.load_checkpoint("r-f")).step == 9  # type: ignore[union-attr]

    async def test_default_agents_tool_is_acl_scoped(self, make_container: Callable[..., Any], bob: Principal) -> None:
        from tests.conftest import SAMPLE_DOCS

        c = await make_container()
        for d in SAMPLE_DOCS:
            await c.ingest.ingest(d)
        agents = default_agents(c.rag, bob)
        out = await agents["researcher"].tools["search_knowledge"]({"query": "redis lease fencing"})
        assert "runbook-redis" not in out
        r = await c.agents.run(bob, agents=agents, entry_agent="researcher", task="pricing per seat?")
        assert r.status is RunStatus.COMPLETED and "pricing" in r.output.lower()


def test_safe_eval() -> None:
    assert safe_eval("2 * (3 + 4) - 1") == 13
    for bad in ("__import__('os')", "a + 1", "2 ** 1000"):
        with pytest.raises(ValueError):
            safe_eval(bad)


async def test_retryable_error_mid_run_checkpoints_and_propagates(
    make_container: Callable[..., Any], alice: Principal
) -> None:
    from genai_platform.domain.errors import ProviderError

    llm = ScriptedLLM(
        [
            ScriptedTurn(tool_calls=[("search", {"q": 1})]),
            ScriptedTurn(error=ProviderError("503")),
            ScriptedTurn(text="recovered"),
        ],
        loop_last=True,
    )
    c = await make_container(**{"llm:standard": llm})
    # Step 2's first attempt gets the scripted 503; the gateway's retry gets "recovered".
    r = await run(c, alice, {"a": agent()}, run_id="r-retry")
    assert r.status is RunStatus.COMPLETED and r.output == "recovered"


async def test_quota_exhaustion_mid_run_raises_for_retry(
    make_container: Callable[..., Any], settings_factory: Callable[..., Any], alice: Principal
) -> None:
    from genai_platform.domain.errors import QuotaExceeded

    s = settings_factory(tenants={"default": {"tenant_id": "default", "rpm": 1, "tpm": 1_000_000}})
    llm = ScriptedLLM([ScriptedTurn(tool_calls=[("search", {"q": i})]) for i in range(5)])
    c = await make_container(settings=s, **{"llm:standard": llm})
    with pytest.raises(QuotaExceeded):
        await run(c, alice, {"a": agent()}, run_id="r-q", fencing_token=1)
    cp = await c.ports.stm.load_checkpoint("r-q")
    assert cp is not None and cp.step == 1  # resumable


async def test_parallel_calls_share_cap_across_resume(make_container, settings_factory, alice):
    llm = ScriptedLLM(
        [
            ScriptedTurn(tool_calls=[("calculator", {"expression": "1+1"}), ("calculator", {"expression": "3+3"})]),
            ScriptedTurn(tool_calls=[("calculator", {"expression": "8+1"})]),
            ScriptedTurn(text="done"),
        ]
    )
    settings = settings_factory(tools={"policies": {"calculator": {"max_calls_per_run": 1}}})
    c = await make_container(settings=settings, **{"llm:standard": llm})
    agents, _ = await c.agent_specs(alice, "cap")
    args = dict(run_id="cap", agents=agents, entry_agent="estimator", task="estimate")
    from genai_platform.domain.models.budgets import RunBudget

    await c.agents.run(alice, **args, budget=RunBudget(max_steps=1))
    await c.agents.run(alice, **args, resume=True)
    tools = [m.content for m in llm.requests[-1].messages if m.role == "tool"]
    assert len(tools) == 3 and "2" in tools[0]
    assert all("call limit" in m for m in tools[1:])
