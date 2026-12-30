"""Loop-breaker / budget-cap replay suite (deterministic, no LLM cost).

* ``adversarial_loops.jsonl``: scripted pathological model behaviours; every case must stop with
  the expected status/reason within the wall-clock budget.
* ``agent_trajectories.jsonl``: default agents on the deterministic model; checks tool sequence,
  ACL-scoped tool output and final status.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import Callable
from typing import Any

from evals.harness import build_indexed_container, eval_settings, load_jsonl, principal_of
from genai_platform.application.use_cases.agent_supervisor import HANDOFF_TOOL, AgentSpec
from genai_platform.application.use_cases.builtin_tools import default_agents
from genai_platform.domain.models.budgets import RunBudget
from genai_platform.domain.models.messages import LLMRequest
from genai_platform.domain.models.tenancy import Principal
from genai_platform.testing import ScriptedLLM, ScriptedTurn


def scripted_for(case: dict[str, Any]) -> tuple[ScriptedLLM, dict[str, AgentSpec]]:
    pattern = case["pattern"]
    counter = itertools.count()

    async def fresh(args: dict[str, Any]) -> str:
        return f"result {next(counter)}"

    async def same(args: dict[str, Any]) -> str:
        return "no new information"

    async def hang(args: dict[str, Any]) -> str:
        await asyncio.sleep(3600)
        return ""

    text = case.get("text", "")
    tools: dict[str, Any] = {"search": fresh}
    turn: dict[str, Callable[[LLMRequest, int], ScriptedTurn]] = {
        "repeat": lambda r, i: ScriptedTurn(text=text, tool_calls=[("search", {"q": "same"})], output_tokens=30),
        "unique": lambda r, i: ScriptedTurn(tool_calls=[("search", {"page": i})], output_tokens=30),
        "fanout": lambda r, i: ScriptedTurn(
            tool_calls=[("search", {"n": i * 1000 + k}) for k in range(case["fanout"])]
        ),
        "stall": lambda r, i: ScriptedTurn(tool_calls=[("search", {"q": i})], output_tokens=1),
        "hang": lambda r, i: ScriptedTurn(tool_calls=[("search", {"q": i})]),
        "cost": lambda r, i: ScriptedTurn(tool_calls=[("search", {"q": i})], output_tokens=case["output_tokens"]),
    }
    if pattern == "stall":
        tools = {"search": same}
    elif pattern == "hang":
        tools = {"search": hang}
    if pattern == "ping_pong":

        def ping_pong(r: LLMRequest, i: int) -> ScriptedTurn:
            target = "b" if r.messages[0].content == "a" else "a"
            return ScriptedTurn(tool_calls=[(HANDOFF_TOOL, {"agent": target})], output_tokens=30)

        return ScriptedLLM([ping_pong]), {
            "a": AgentSpec(name="a", system_prompt="a", handoffs=("b",)),
            "b": AgentSpec(name="b", system_prompt="b", handoffs=("a",)),
        }
    if pattern not in turn:
        raise ValueError(f"unknown pattern {pattern}")
    return ScriptedLLM([turn[pattern]]), {"a": AgentSpec(name="a", system_prompt="a", tools=tools)}


async def run_adversarial(env: str | None = None) -> list[dict[str, Any]]:
    out = []
    for case in load_jsonl("adversarial_loops.jsonl"):
        llm, agents = scripted_for(case)
        # Loop-guard cases bind scripted tools directly on AgentSpec (not via the tool registry).
        settings = eval_settings(env, {"tools": {"deny_unknown": False}})
        container = await build_indexed_container(settings, **{"llm:standard": llm})
        defaults = container.agents.policy.budget.model_dump()
        budget = RunBudget(**{**defaults, "wall_clock_deadline_ms": 5_000, **case.get("budget", {})})
        started = time.monotonic()
        result = await asyncio.wait_for(
            container.agents.run(
                Principal(tenant_id="default", user_id="eval"),
                agents=agents,
                entry_agent=next(iter(agents)),
                task="adversarial",
                budget=budget,
            ),
            timeout=budget.wall_clock_deadline_ms / 1000 + 5,
        )
        elapsed_ms = (time.monotonic() - started) * 1000
        reason = result.reason_code.value if result.reason_code else None
        passed = (
            result.status.value == case["expect_status"]
            and reason in case["expect_reasons"]
            and elapsed_ms <= budget.wall_clock_deadline_ms + 1_000
        )
        out.append(
            {
                "case_id": case["case_id"],
                "passed": passed,
                "status": result.status.value,
                "reason": reason,
                "steps": result.steps,
                "tool_calls": result.tool_calls,
                "elapsed_ms": round(elapsed_ms, 1),
            }
        )
        await container.aclose()
    return out


async def run_trajectories(env: str | None = None) -> list[dict[str, Any]]:
    container = await build_indexed_container(eval_settings(env))
    out = []
    for case in load_jsonl("agent_trajectories.jsonl"):
        principal = principal_of(case)
        defaults = container.agents.policy.budget.model_dump()
        result = await container.agents.run(
            principal,
            agents=default_agents(container.rag, principal),
            entry_agent=case["entry_agent"],
            task=case["task"],
            budget=RunBudget(**{**defaults, "max_steps": case["max_steps"]}),
        )
        tools = [t.split(":", 1)[1] for t in result.trajectory if not t.endswith(":final")]
        ok = result.status.value == case["expect_status"] and all(t in tools for t in case["expected_tools"])
        if "expect_reason" in case:
            ok = ok and result.reason_code is not None and result.reason_code.value == case["expect_reason"]
        if "must_mention" in case:
            ok = ok and case["must_mention"] in result.output.lower()
        out.append(
            {
                "case_id": case["case_id"],
                "passed": ok,
                "status": result.status.value,
                "trajectory": list(result.trajectory),
                "cost_usd": result.cost_usd,
            }
        )
    await container.aclose()
    return out


async def run(env: str | None = None) -> dict[str, Any]:
    cases = [*await run_adversarial(env), *await run_trajectories(env)]
    passed = sum(c["passed"] for c in cases)
    return {
        "suite": "agent_guards",
        "metrics": {
            "agent_guard_pass_rate": passed / len(cases),
            "eval_cost_usd": sum(c.get("cost_usd", 0.0) for c in cases),
        },
        "cases": cases,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(asyncio.run(run()), indent=2))
