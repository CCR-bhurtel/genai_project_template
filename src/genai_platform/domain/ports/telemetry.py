"""Tracing, metrics and audit ports aligned with OpenTelemetry GenAI semantic conventions.

Application code only ever speaks these attribute names; adapters (OTel, Langfuse, LangSmith,
Noop) map them to their own data model. Swapping observability vendors is a config change.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

AttrValue = str | int | float | bool


class GenAI:
    """OpenTelemetry ``gen_ai.*`` semantic-convention attribute names."""

    OPERATION_NAME = "gen_ai.operation.name"  # chat | embeddings | execute_tool | invoke_agent
    PROVIDER_NAME = "gen_ai.provider.name"
    REQUEST_MODEL = "gen_ai.request.model"
    RESPONSE_MODEL = "gen_ai.response.model"
    REQUEST_TEMPERATURE = "gen_ai.request.temperature"
    REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
    USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
    USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
    RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
    TOOL_NAME = "gen_ai.tool.name"
    AGENT_NAME = "gen_ai.agent.name"
    CONVERSATION_ID = "gen_ai.conversation.id"
    # Platform extensions (not part of the OTel spec; namespaced to avoid collisions).
    COST_USD = "genai_platform.cost.usd"
    TENANT_ID = "genai_platform.tenant.id"
    STOP_REASON = "genai_platform.agent.stop_reason"
    CACHE_HIT = "genai_platform.cache.hit"
    PROMPT_REF = "genai_platform.prompt.ref"
    INDEX_VERSION = "genai_platform.rag.index_version"
    GUARDRAIL_ACTION = "genai_platform.guardrail.action"


@runtime_checkable
class SpanPort(Protocol):
    def set_attribute(self, key: str, value: AttrValue) -> None: ...

    def record_exception(self, exc: BaseException) -> None: ...


@runtime_checkable
class TracerPort(Protocol):
    def span(
        self, name: str, attributes: Mapping[str, AttrValue] | None = None
    ) -> AbstractContextManager[SpanPort]: ...

    async def flush(self, timeout_seconds: float = 5.0) -> None:
        """Force-export buffered spans (called during SIGTERM drain)."""
        ...


@runtime_checkable
class MetricsPort(Protocol):
    def increment(self, name: str, value: float = 1.0, *, tags: Mapping[str, str] | None = None) -> None: ...

    def observe(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None: ...

    def gauge(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None: ...


@runtime_checkable
class AuditLogPort(Protocol):
    async def write(self, event: str, *, tenant_id: str, data: Mapping[str, Any]) -> None: ...


@runtime_checkable
class AuditStorePort(AuditLogPort, Protocol):
    """Queryable, tamper-evident audit trail (hash chain per tenant) with retention."""

    async def query(
        self, tenant_id: str, *, since: datetime | None = None, actor: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]: ...

    async def verify_chain(self, tenant_id: str) -> bool: ...

    async def purge_before(self, cutoff: datetime, *, tenant_id: str | None = None) -> int: ...
