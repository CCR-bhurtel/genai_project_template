"""Config-driven agent catalog: agents = versioned system prompt + permitted tools + handoffs.

``configs/tools.yaml`` declares agents; prompts come from the prompt registry (so a prompt
promotion changes agent behaviour without a deploy) and tools are bound through the tool registry
(so each caller only gets the tools their roles/groups allow).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from genai_platform.application.prompts.registry import PromptRegistry
from genai_platform.application.tools.registry import ToolRegistry
from genai_platform.application.use_cases.agent_supervisor import AgentSpec
from genai_platform.domain.errors import ConfigurationError
from genai_platform.domain.models.tenancy import Principal


@dataclass(frozen=True)
class AgentDefinition:
    name: str
    prompt: str  # prompt registry name
    tools: tuple[str, ...] = ()
    handoffs: tuple[str, ...] = ()


class AgentCatalog:
    def __init__(
        self, definitions: Mapping[str, AgentDefinition], *, prompts: PromptRegistry, tools: ToolRegistry
    ) -> None:
        for d in definitions.values():
            unknown = set(d.handoffs) - set(definitions)
            if unknown:
                raise ConfigurationError(f"agent {d.name}: unknown handoff targets {sorted(unknown)}")
        self.definitions = dict(definitions)
        self._prompts = prompts
        self._tools = tools

    async def build(self, principal: Principal, run_id: str) -> tuple[dict[str, AgentSpec], tuple[str, ...]]:
        agents: dict[str, AgentSpec] = {}
        refs: list[str] = []
        for d in self.definitions.values():
            rendered = await self._prompts.render(d.prompt, tenant_id=principal.tenant_id, routing_key=run_id)
            refs.append(rendered.ref)
            bound, specs = self._tools.toolset(principal, run_id, d.tools)
            agents[d.name] = AgentSpec(
                name=d.name, system_prompt=rendered.text, tools=bound, tool_specs=specs, handoffs=d.handoffs
            )
        return agents, tuple(refs)
