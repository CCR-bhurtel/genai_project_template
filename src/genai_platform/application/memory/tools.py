"""Memory as agent tools. Every tool acts *as the calling user* in their own namespace, so an
agent can never read or write another user's memories. Governed like any tool
(``tools.policies.memory_*``)."""

from __future__ import annotations

import json
from typing import Any

from genai_platform.application.memory.core import MemoryRejected
from genai_platform.application.memory.manager import MemoryManager
from genai_platform.application.tools.registry import ToolContext, ToolDefinition, ToolRegistry
from genai_platform.domain.models.memory import MemoryKind, MemorySource
from genai_platform.domain.models.tools import ToolPolicy, ToolRisk

MEMORY_TOOLS = ("memory_save", "memory_search", "memory_forget", "profile_get", "profile_update")

_KINDS = ["semantic", "episodic", "procedural"]


def register_memory_tools(registry: ToolRegistry, memory: MemoryManager, names: tuple[str, ...] = MEMORY_TOOLS) -> None:
    wanted = set(names)

    async def memory_save(args: dict[str, Any], ctx: ToolContext) -> str:
        try:
            item = await memory.core.remember(
                ctx.principal,
                MemoryKind(args["kind"]),
                str(args["content"]),
                key=args.get("key"),
                tags=args.get("tags") or (),
                importance=float(args.get("importance", 0.5)),
                source=MemorySource.INFERRED,
                origin=ctx.run_id,
            )
        except MemoryRejected as exc:
            return f"not stored: {exc}"
        return json.dumps({"memory_id": item.memory_id, "stored": True})

    async def memory_search(args: dict[str, Any], ctx: ToolContext) -> str:
        kinds = tuple(MemoryKind(k) for k in args.get("kinds") or ())
        hits = await memory.core.recall(
            ctx.principal, str(args["query"]), kinds=kinds, limit=int(args.get("limit") or 5)
        )
        return json.dumps(
            [
                {
                    "memory_id": h.item.memory_id,
                    "kind": h.item.kind.value,
                    "content": h.item.content,
                    "score": round(h.score, 3),
                }
                for h in hits
            ]
        )

    async def memory_forget(args: dict[str, Any], ctx: ToolContext) -> str:
        if args.get("memory_id"):
            n = await memory.core.forget(ctx.principal, [str(args["memory_id"])])
        else:
            n = await memory.forgetting.forget_about(ctx.principal, str(args.get("topic", "")))
        return json.dumps({"forgotten": n})

    async def profile_get(args: dict[str, Any], ctx: ToolContext) -> str:
        profile = await memory.profiles.get(ctx.principal)
        return json.dumps({k: a.value for k, a in profile.attributes.items()})

    async def profile_update(args: dict[str, Any], ctx: ToolContext) -> str:
        # Agent-written attributes are *inferred*: they never override what the user set explicitly.
        try:
            await memory.profiles.infer(ctx.principal, str(args["key"]), str(args["value"]), origin=ctx.run_id)
        except MemoryRejected as exc:
            return f"not stored: {exc}"
        return json.dumps({"updated": args["key"]})

    specs: dict[str, tuple[str, dict[str, Any], Any, ToolPolicy]] = {
        "memory_save": (
            "Save a durable memory about the user or task (facts, notable events, how the user wants to be helped).",
            {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": _KINDS},
                    "content": {"type": "string", "minLength": 3, "maxLength": 1000},
                    "key": {"type": "string", "pattern": "^[a-z][a-z0-9_.-]{0,63}$"},
                    "tags": {"type": "array", "items": {"type": "string", "maxLength": 40}, "maxItems": 5},
                    "importance": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["kind", "content"],
                "additionalProperties": False,
            },
            memory_save,
            ToolPolicy(name="memory_save", risk=ToolRisk.LOW, max_calls_per_run=5, pii_in_args="redact"),
        ),
        "memory_search": (
            "Search what you remember about this user (profile facts, preferences, past events).",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2, "maxLength": 500},
                    "kinds": {"type": "array", "items": {"type": "string", "enum": [*_KINDS, "profile", "summary"]}},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            memory_search,
            ToolPolicy(name="memory_search", risk=ToolRisk.LOW),
        ),
        "memory_forget": (
            "Forget a memory by id, or everything about a topic, when the user asks you to.",
            {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "maxLength": 64},
                    "topic": {"type": "string", "minLength": 2, "maxLength": 200},
                },
                "additionalProperties": False,
            },
            memory_forget,
            ToolPolicy(name="memory_forget", risk=ToolRisk.MEDIUM, side_effects=True, max_calls_per_run=3),
        ),
        "profile_get": (
            "Read the user's profile (name, role, language, timezone, ...).",
            {"type": "object", "properties": {}, "additionalProperties": False},
            profile_get,
            ToolPolicy(name="profile_get", risk=ToolRisk.LOW),
        ),
        "profile_update": (
            "Record a profile attribute the user revealed (inferred; never overrides what they set).",
            {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "pattern": "^[a-z][a-z0-9_.-]{0,63}$"},
                    "value": {"type": "string", "minLength": 1, "maxLength": 200},
                },
                "required": ["key", "value"],
                "additionalProperties": False,
            },
            profile_update,
            ToolPolicy(name="profile_update", risk=ToolRisk.LOW, max_calls_per_run=5, pii_in_args="allow"),
        ),
    }
    for name, (description, params, fn, policy) in specs.items():
        if name in wanted:
            registry.register(
                ToolDefinition(name=name, description=description, parameters=params, fn=fn, policy=policy)
            )
