"""Local API factory that demonstrates a deterministic researcher -> operator handoff.

This is a demo/test model override, not a production model. Run this server only on localhost.
"""

from __future__ import annotations

from fastapi import FastAPI

from genai_platform.adapters.inbound.http.fastapi.app import create_app
from genai_platform.bootstrap.container import build_container
from genai_platform.bootstrap.settings import load_settings
from genai_platform.testing import ScriptedLLM, ScriptedTurn


def _handoff_script(request: object, _call_number: int) -> ScriptedTurn:
    # The supervisor puts the active agent's configured prompt at message index zero.
    messages = getattr(request, "messages", ())
    system_prompt = messages[0].content if messages else ""
    if "You research questions" in system_prompt:
        return ScriptedTurn(
            tool_calls=[("handoff", {"agent": "operator"})],
            output_tokens=12,
        )
    return ScriptedTurn(text="Operator received the research handoff and completed the local demo task.")


def create_demo_app() -> FastAPI:
    """Build the configured platform app with a deterministic scripted LLM for this demo."""
    settings = load_settings(env="local")
    llm = ScriptedLLM(turns=[_handoff_script], loop_last=True, provider_name="scripted-demo")
    tier = settings.models.routing.default_tier

    async def container_factory():
        return await build_container(settings, overrides={f"llm:{tier}": llm})

    return create_app(container_factory=container_factory, settings=settings)
