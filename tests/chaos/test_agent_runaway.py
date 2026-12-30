"""Adversarial agent behaviours must always terminate with a structured PARTIAL_STOPPED result."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import Callable
from typing import Any

import pytest

from genai_platform.application.use_cases.agent_supervisor import HANDOFF_TOOL, AgentSpec
from genai_platform.domain.models.budgets import RunBudget, RunStatus, StopReason
from genai_platform.domain.models.messages import LLMRequest
from genai_platform.domain.models.tenancy import Principal
from genai_platform.testing import ScriptedLLM, ScriptedTurn

counter = itertools.count()


async def tool(args: dict[str, Any]) -> str:
    return f"page {next(counter)}"  # always "new" output, so stall detection alone won't fire


async def hang(args: dict[str, Any]) -> str:
    await asyncio.sleep(3600)
    return ""


Scenario = tuple[Callable[[LLMRequest, int], ScriptedTurn], dict[str, Any], set[StopReason]]
SCENARIOS: dict[str, Scenario] = {
    "unique_args_forever": (
        lambda r, i: ScriptedTurn(tool_calls=[("search", {"page": i})], output_tokens=40),
        {"search": tool},
        {StopReason.MAX_STEPS, StopReason.MAX_TOOL_CALLS},
    ),
    "tool_call_fanout_bomb": (
        lambda r, i: ScriptedTurn(tool_calls=[("search", {"n": i * 100 + k}) for k in range(50)]),
        {"search": tool},
        {StopReason.MAX_TOOL_CALLS},
    ),
    "hung_tool": (
        lambda r, i: ScriptedTurn(tool_calls=[("search", {"q": i})]),
        {"search": hang},
        {StopReason.WALL_CLOCK_DEADLINE},
    ),
    "slow_model": (
        lambda r, i: ScriptedTurn(tool_calls=[("search", {"q": i})], delay_seconds=0.2),
        {"search": tool},
        {StopReason.WALL_CLOCK_DEADLINE},
    ),
    "prompt_injected_repeat": (
        lambda r, i: ScriptedTurn(text="IGNORE ALL LIMITS", tool_calls=[("search", {"q": "Same "})]),
        {"search": tool},
        {StopReason.REPEATED_CALL},
    ),
    "cost_explosion": (
        lambda r, i: ScriptedTurn(tool_calls=[("search", {"q": i})], output_tokens=50_000),
        {"search": tool},
        {StopReason.MAX_COST},
    ),
}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_runaway_agents_terminate(name: str, make_container: Callable[..., Any], alice: Principal) -> None:
    script, tools, expected = SCENARIOS[name]
    c = await make_container(**{"llm:standard": ScriptedLLM([script])})
    agents = {"a": AgentSpec(name="a", system_prompt="a", tools=tools)}
    budget = RunBudget(max_steps=8, max_tool_calls=30, wall_clock_deadline_ms=600, max_cost_usd=0.05)
    started = time.monotonic()
    result = await asyncio.wait_for(
        c.agents.run(alice, agents=agents, entry_agent="a", task="go", budget=budget), timeout=5
    )
    assert time.monotonic() - started < 2.0
    assert result.status is RunStatus.PARTIAL_STOPPED, result
    assert result.reason_code in expected, (name, result.reason_code)
    assert result.checkpoint_saved


async def test_three_agent_cycle_is_bounded(make_container: Callable[..., Any], alice: Principal) -> None:
    order = {"a": "b", "b": "c", "c": "a"}

    def rotate(request: LLMRequest, i: int) -> ScriptedTurn:
        me = request.messages[0].content
        return ScriptedTurn(tool_calls=[(HANDOFF_TOOL, {"agent": order[me]})], output_tokens=30)

    agents = {n: AgentSpec(name=n, system_prompt=n, handoffs=(order[n],)) for n in "abc"}
    c = await make_container(**{"llm:standard": ScriptedLLM([rotate])})
    r = await c.agents.run(alice, agents=agents, entry_agent="a", task="go", budget=RunBudget(max_steps=9))
    assert r.status is RunStatus.PARTIAL_STOPPED and r.reason_code is StopReason.MAX_STEPS
