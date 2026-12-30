"""Built-in tools. Each is opt-in through ``tools.builtin`` and governed by ``tools.policies``.

``notify_team`` is the reference *side-effecting* tool: HIGH risk, approval required, and
disabled until a deployment enables it. Copy its shape when adding tools that change the world.
"""

from __future__ import annotations

import ast
import json
import operator
from collections.abc import Callable, Iterable
from typing import Any

from genai_platform.application.tools.registry import ToolContext, ToolDefinition, ToolRegistry
from genai_platform.domain.models.tools import ToolPolicy, ToolRisk, arguments_hash
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.queue import OutboxEvent, OutboxPort

_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Arithmetic only (no names, calls or attributes): never ``eval`` model output."""
    if len(expression) > 200:
        raise ValueError("expression too long")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return float(_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return float(_OPS[type(node.op)](ev(node.operand)))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expression, mode="eval"))


SearchFn = Callable[[Any, str], Any]  # (principal, query) -> awaitable VisibleHits


def register_builtin_tools(
    registry: ToolRegistry,
    names: Iterable[str],
    *,
    search: SearchFn | None = None,
    outbox: OutboxPort | None = None,
    clock: Clock | None = None,
) -> None:
    wanted = set(names)

    if "calculator" in wanted:

        async def calculator(args: dict[str, Any], ctx: ToolContext) -> str:
            try:
                return f"{safe_eval(str(args['expression'])):g}"
            except (ValueError, ZeroDivisionError, SyntaxError, OverflowError) as exc:
                return f"error: {exc}"

        registry.register(
            ToolDefinition(
                name="calculator",
                description="Evaluate an arithmetic expression (+ - * / // % **).",
                parameters={
                    "type": "object",
                    "properties": {"expression": {"type": "string", "maxLength": 200}},
                    "required": ["expression"],
                    "additionalProperties": False,
                },
                fn=calculator,
                policy=ToolPolicy(name="calculator", risk=ToolRisk.LOW, pii_in_args="allow"),
            )
        )

    if "search_knowledge" in wanted and search is not None:

        async def search_knowledge(args: dict[str, Any], ctx: ToolContext) -> str:
            # ACL-filtered for the *calling user*: agents can never read past their caller.
            visible = await search(ctx.principal, str(args["query"]))
            hits = visible.hits[: int(args.get("top_k") or 5)]
            return json.dumps(
                [{"chunk_id": h.chunk.chunk_id, "source": h.chunk.source, "text": h.chunk.text[:1500]} for h in hits]
            )

        registry.register(
            ToolDefinition(
                name="search_knowledge",
                description="Search the organisation knowledge base; returns cited passages.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "minLength": 2, "maxLength": 500},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
                fn=search_knowledge,
                policy=ToolPolicy(name="search_knowledge", risk=ToolRisk.LOW),
            )
        )

    if "notify_team" in wanted and outbox is not None and clock is not None:

        async def notify_team(args: dict[str, Any], ctx: ToolContext) -> str:
            # Deterministic id: a resumed/retried run re-emits the same event (dedup downstream).
            event_id = "notify:" + arguments_hash({"run": ctx.run_id, **args})
            await outbox.add(
                OutboxEvent(
                    event_id=event_id,
                    topic="tool.notify_team",
                    payload={
                        "tenant_id": ctx.principal.tenant_id,
                        "requested_by": ctx.principal.user_id,
                        "run_id": ctx.run_id,
                        "channel": args["channel"],
                        "message": args["message"],
                    },
                    created_at=clock.now(),
                )
            )
            return "notification queued"

        registry.register(
            ToolDefinition(
                name="notify_team",
                description="Send a message to a team channel (requires human approval).",
                parameters={
                    "type": "object",
                    "properties": {
                        "channel": {"type": "string", "pattern": "^[a-z0-9_-]{2,40}$"},
                        "message": {"type": "string", "minLength": 1, "maxLength": 2000},
                    },
                    "required": ["channel", "message"],
                    "additionalProperties": False,
                },
                fn=notify_team,
                policy=ToolPolicy(
                    name="notify_team",
                    enabled=False,
                    risk=ToolRisk.HIGH,
                    side_effects=True,
                    requires_approval=True,
                    max_calls_per_run=3,
                ),
            )
        )
