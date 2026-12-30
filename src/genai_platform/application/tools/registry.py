"""Tool registry: register a tool once in code, govern it in config.

Adding a tool::

    registry.register(ToolDefinition(
        name="create_ticket",
        description="Open a support ticket",
        parameters={"type": "object", "properties": {"title": {"type": "string", "maxLength": 200}},
                    "required": ["title"], "additionalProperties": False},
        fn=create_ticket,                       # async (args, ToolContext) -> str
        policy=ToolPolicy(name="create_ticket", risk=ToolRisk.HIGH, side_effects=True, requires_approval=True),
    ))

and (optionally) override its policy per environment in ``configs/tools.yaml``::

    tools:
      policies:
        create_ticket: {allowed_roles: [support], requires_approval: true, approver_roles: [support_lead]}

The config override is merged *over* the code default; unknown tools are denied when
``deny_unknown`` is on. Agents only ever see tools the caller is permitted to use (least
privilege: a tool that is not advertised cannot be prompt-injected into being called).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from genai_platform.domain.errors import ConfigurationError
from genai_platform.domain.models.messages import ToolSpec
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.models.tools import ToolPolicy


@dataclass(frozen=True)
class ToolContext:
    principal: Principal
    run_id: str


ToolImpl = Callable[[dict[str, Any], ToolContext], Awaitable[str]]
BoundTool = Callable[[dict[str, Any]], Awaitable[str]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: ToolImpl
    policy: ToolPolicy | None = None


@dataclass
class ToolRegistry:
    overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    deny_unknown: bool = True
    _tools: dict[str, ToolDefinition] = field(default_factory=dict)

    def register(self, definition: ToolDefinition) -> ToolDefinition:
        if definition.name in self._tools:
            raise ConfigurationError(f"tool {definition.name!r} registered twice")
        self._tools[definition.name] = definition
        return definition

    def tool(
        self, name: str, description: str, parameters: dict[str, Any], **policy: Any
    ) -> Callable[[ToolImpl], ToolImpl]:
        """Decorator form of ``register``."""

        def wrap(fn: ToolImpl) -> ToolImpl:
            self.register(
                ToolDefinition(name, description, parameters, fn, ToolPolicy(name=name, **policy) if policy else None)
            )
            return fn

        return wrap

    def names(self) -> list[str]:
        return sorted(self._tools)

    def definition(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def policy(self, name: str) -> ToolPolicy:
        definition = self._tools.get(name)
        base = definition.policy if definition and definition.policy else None
        if base is None:
            if definition is None and self.deny_unknown:
                return ToolPolicy(name=name, enabled=False)
            base = ToolPolicy(name=name)
        override = dict(self.overrides.get(name, {}))
        if not override:
            return base
        merged = {**base.model_dump(), **override, "name": name}
        return ToolPolicy.model_validate(merged)

    def toolset(
        self, principal: Principal, run_id: str, names: Iterable[str]
    ) -> tuple[dict[str, BoundTool], tuple[ToolSpec, ...]]:
        """Bind the permitted subset of ``names`` to the caller (tools see their principal)."""
        bound: dict[str, BoundTool] = {}
        specs: list[ToolSpec] = []
        ctx = ToolContext(principal=principal, run_id=run_id)
        for name in names:
            definition = self._tools.get(name)
            if definition is None or not self.policy(name).permits(principal):
                continue

            def make(d: ToolDefinition) -> BoundTool:
                async def call(args: dict[str, Any]) -> str:
                    return await d.fn(args, ctx)

                return call

            bound[name] = make(definition)
            specs.append(ToolSpec(name=name, description=definition.description, parameters=definition.parameters))
        return bound, tuple(specs)
