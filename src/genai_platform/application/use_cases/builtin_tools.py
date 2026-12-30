"""Default agent catalog with ACL-aware tools. Tools are closures over the caller's Principal,
so an agent can never retrieve documents the human caller could not see."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

from genai_platform.application.use_cases.agent_supervisor import AgentSpec
from genai_platform.application.use_cases.rag_answer import RagAnswerUseCase
from genai_platform.domain.models.messages import ToolSpec
from genai_platform.domain.models.tenancy import Principal

_OPS: dict[type[ast.AST], Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def safe_eval(expr: str) -> float:
    """Arithmetic only: no names, calls or attributes (no ``eval``)."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return float(_OPS[type(node.op)](ev(node.left), ev(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return float(_OPS[type(node.op)](ev(node.operand)))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval"))


def default_agents(rag: RagAnswerUseCase, principal: Principal) -> dict[str, AgentSpec]:
    async def search_knowledge(args: dict[str, Any]) -> str:
        visible = await rag.retrieve_visible(principal, str(args.get("query", "")))
        if not visible.hits:
            return "no results"
        return "\n".join(f"[{h.chunk.document_id}] {h.chunk.text[:400]}" for h in visible.hits[:4])

    async def calculator(args: dict[str, Any]) -> str:
        try:
            return str(safe_eval(str(args.get("expression", ""))))
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return f"ERROR: {exc}"

    research = AgentSpec(
        name="researcher",
        system_prompt="You research questions using search_knowledge, then answer concisely.",
        tools={"search_knowledge": search_knowledge, "calculator": calculator},
        tool_specs=(
            ToolSpec(
                name="search_knowledge",
                description="Search the knowledge base",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            ),
            ToolSpec(
                name="calculator",
                description="Evaluate arithmetic",
                parameters={
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            ),
        ),
        handoffs=("writer",),
    )
    writer = AgentSpec(
        name="writer", system_prompt="You write the final answer from the research notes.", handoffs=("researcher",)
    )
    return {"researcher": research, "writer": writer}
