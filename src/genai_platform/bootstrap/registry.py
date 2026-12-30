"""Adapter factory map: the single source of truth for "config name -> implementation".

Swapping a vendor is a YAML change (``adapters.*`` or ``models.tiers.*.provider``). Factories
import their adapter lazily, so optional SDKs are only needed when selected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from genai_platform.bootstrap.settings import ModelTierSettings, Settings
from genai_platform.domain.errors import ConfigurationError
from genai_platform.domain.ports.clock import Clock


@dataclass
class BuildContext:
    settings: Settings
    clock: Clock
    redis: Any = None
    pg_pool: Any = None
    closers: list[Callable[[], Any]] = field(default_factory=list)

    def require_redis(self) -> Any:
        if self.redis is None:
            from genai_platform.adapters.outbound._redis import create_redis

            self.redis = create_redis(self.settings.redis.url.get_secret_value())
            self.closers.append(self.redis.aclose)
        return self.redis

    def require_pg(self) -> Any:
        if self.pg_pool is None:
            raise ConfigurationError("postgres adapter selected but no pool was created")
        return self.pg_pool


Factory = Callable[[BuildContext], Any]
LLMFactory = Callable[[BuildContext, ModelTierSettings], Any]


# --- LLM providers ---------------------------------------------------------------------------


def _fake_llm(ctx: BuildContext, spec: ModelTierSettings) -> Any:
    from genai_platform.adapters.outbound.llm.fake import FakeLLM

    return FakeLLM(model=spec.name)


def _openai_llm(ctx: BuildContext, spec: ModelTierSettings) -> Any:
    from genai_platform.adapters.outbound.llm.openai_compat import OpenAICompatibleLLM

    t = ctx.settings.timeouts
    return OpenAICompatibleLLM(
        base_url=spec.base_url or "https://api.openai.com/v1",
        api_key_env=spec.api_key_env or "OPENAI_API_KEY",
        provider="openai",
        connect_timeout_seconds=t.connect_seconds,
        read_timeout_seconds=t.read_seconds,
    )


def _vllm_llm(ctx: BuildContext, spec: ModelTierSettings) -> Any:
    from genai_platform.adapters.outbound.llm.vllm import VLLMChat

    return VLLMChat(base_url=spec.base_url or "http://localhost:8000/v1")


def _anthropic_llm(ctx: BuildContext, spec: ModelTierSettings) -> Any:
    from genai_platform.adapters.outbound.llm.anthropic import AnthropicLLM

    return AnthropicLLM(
        api_key_env=spec.api_key_env or "ANTHROPIC_API_KEY", timeout_seconds=ctx.settings.timeouts.total_seconds
    )


def _gemini_llm(ctx: BuildContext, spec: ModelTierSettings) -> Any:
    from genai_platform.adapters.outbound.llm.gemini import GeminiLLM

    return GeminiLLM(api_key_env=spec.api_key_env or "GEMINI_API_KEY")


def _bedrock_llm(ctx: BuildContext, spec: ModelTierSettings) -> Any:
    from genai_platform.adapters.outbound.llm.bedrock import BedrockLLM

    return BedrockLLM()


LLM_PROVIDERS: dict[str, LLMFactory] = {
    "fake": _fake_llm,
    "openai": _openai_llm,
    "vllm": _vllm_llm,
    "anthropic": _anthropic_llm,
    "gemini": _gemini_llm,
    "bedrock": _bedrock_llm,
}


# --- Everything else ---------------------------------------------------------------------------


def _lazy(module: str, attr: str, build: Callable[[Any, BuildContext], Any]) -> Factory:
    def factory(ctx: BuildContext) -> Any:
        import importlib

        cls = getattr(importlib.import_module(f"genai_platform.adapters.outbound.{module}"), attr)
        return build(cls, ctx)

    return factory


def _plain(module: str, attr: str) -> Factory:
    return _lazy(module, attr, lambda cls, ctx: cls())


def _clocked(module: str, attr: str) -> Factory:
    return _lazy(module, attr, lambda cls, ctx: cls(clock=ctx.clock))


def _redis(module: str, attr: str, *, clock: bool = False) -> Factory:
    if clock:
        return _lazy(module, attr, lambda cls, ctx: cls(ctx.require_redis(), clock=ctx.clock))
    return _lazy(module, attr, lambda cls, ctx: cls(ctx.require_redis()))


def _pg(module: str, attr: str, *, clock: bool = False) -> Factory:
    if clock:
        return _lazy(module, attr, lambda cls, ctx: cls(ctx.require_pg(), clock=ctx.clock))
    return _lazy(module, attr, lambda cls, ctx: cls(ctx.require_pg()))


def _jwt_identity(ctx: BuildContext) -> Any:
    import json
    import os

    from genai_platform.adapters.outbound.identity.jwt_oidc import JwtIdentity

    a = ctx.settings.auth
    j = a.jwt
    inline = None
    if j.jwks_inline_env:
        raw = os.environ.get(j.jwks_inline_env)
        if not raw:
            raise ConfigurationError(f"auth.jwt.jwks_inline_env: ${j.jwks_inline_env} is empty")
        inline = json.loads(raw)
    return JwtIdentity(
        issuer=j.issuer,
        audience=j.audience,
        jwks_url=j.jwks_url,
        jwks=inline,
        algorithms=j.algorithms,
        hs256_secret_env=j.hs256_secret_env,
        leeway_seconds=j.leeway_seconds,
        required_claims=j.required_claims,
        tenant_claim=j.tenant_claim,
        user_claim=j.user_claim,
        groups_claim=j.groups_claim,
        roles_claim=j.roles_claim,
        email_claim=j.email_claim,
        default_tenant=a.default_tenant,
        jwks_cache_seconds=j.jwks_cache_seconds,
        http_timeout_seconds=ctx.settings.timeouts.connect_seconds,
    )


def _sqlite_evals(ctx: BuildContext) -> Any:
    from genai_platform.adapters.outbound.evals.sqlite import SqliteEvalStore

    return SqliteEvalStore(ctx.settings.evals.store_path, clock=ctx.clock)


REGISTRY: dict[str, dict[str, Factory]] = {
    "embeddings": {
        "hashing": _plain("embeddings.fake", "HashingEmbedder"),
        "openai": _plain("embeddings.openai", "OpenAIEmbedder"),
        "cohere": _plain("embeddings.cohere", "CohereEmbedder"),
        "local_bge": _plain("embeddings.local_bge", "LocalBGEEmbedder"),
    },
    "reranker": {
        "noop": _plain("rerankers.noop", "NoopReranker"),
        "overlap": _plain("rerankers.fake", "OverlapReranker"),
        "cohere": _plain("rerankers.cohere", "CohereReranker"),
        "cross_encoder": _plain("rerankers.cross_encoder", "CrossEncoderReranker"),
    },
    "vector": {
        "memory": _plain("vector.memory", "InMemoryVectorStore"),
        "pgvector": _pg("vector.pgvector", "PgVectorStore"),
        "qdrant": _plain("vector.qdrant", "QdrantVectorStore"),
    },
    "lexical": {
        "memory": _plain("vector.bm25_memory", "InMemoryLexicalStore"),
        "postgres": _pg("vector.pgvector", "PgFullTextStore"),
    },
    "stm": {
        "memory": _plain("memory.in_memory", "InMemoryShortTermMemory"),
        "redis": _redis("memory.redis_stm", "RedisShortTermMemory"),
    },
    "episodic": {
        "memory": _plain("memory.in_memory", "InMemoryEpisodicMemory"),
        "postgres": _pg("memory.pg_episodic", "PgEpisodicMemory"),
    },
    "graph": {
        "memory": _plain("memory.in_memory", "InMemoryGraphMemory"),
        "neo4j": _plain("memory.neo4j_graph", "Neo4jGraphMemory"),
    },
    "exact_cache": {
        "memory": _clocked("cache.memory", "InMemoryExactCache"),
        "redis": _redis("cache.redis.exact_cache", "RedisExactCache"),
    },
    "semantic_cache": {
        "memory": _clocked("cache.memory", "InMemorySemanticCache"),
        "redis": _redis("cache.redis.semantic_cache", "RedisSemanticCache"),
    },
    "rate_limiter": {
        "memory": _clocked("ratelimit.memory", "InMemoryRateLimiter"),
        "redis": _redis("ratelimit.redis.limiter", "RedisRateLimiter", clock=True),
    },
    "lease": {
        "memory": _clocked("leases.memory", "InMemoryLeaseStore"),
        "redis": _redis("leases.redis.lease", "RedisLeaseStore", clock=True),
    },
    "queue": {
        "memory": _clocked("queue.memory", "InMemoryQueue"),
        "redis": _redis("queue.redis_queue", "RedisQueue", clock=True),
        "sqs": _lazy(
            "queue.sqs_queue",
            "SQSQueue",
            lambda cls, ctx: cls(queue_url=__import__("os").environ["GENAI_SQS_QUEUE_URL"]),
        ),
    },
    "dlq": {
        "memory": _clocked("queue.memory", "InMemoryDeadLetter"),
        "redis": _redis("queue.redis_queue", "RedisDeadLetter", clock=True),
    },
    "outbox": {
        "memory": _plain("queue.memory", "InMemoryOutbox"),
        "postgres": _pg("queue.postgres_outbox", "PostgresOutbox"),
    },
    "ledger": {
        "memory": _plain("ledger.memory", "InMemoryUsageLedger"),
        "postgres": _pg("ledger.postgres_ledger", "PostgresUsageLedger"),
    },
    "reconciliation": {
        "memory": _plain("ledger.memory", "InMemoryReconciliationStore"),
        "postgres": _pg("ledger.reconciliation_repo", "PostgresReconciliationStore"),
    },
    "tracer": {
        "noop": _plain("telemetry.noop", "NoopTracer"),
        "memory": _plain("telemetry.memory", "RecordingTracer"),
        "otel": _lazy(
            "telemetry.otel_genai",
            "OtelTracer",
            lambda cls, ctx: cls(
                service_name=ctx.settings.telemetry.service_name, otlp_endpoint=ctx.settings.telemetry.otlp_endpoint
            ),
        ),
        "langfuse": _plain("telemetry.langfuse", "LangfuseTracer"),
        "langsmith": _lazy(
            "telemetry.langsmith",
            "LangSmithTracer",
            lambda cls, ctx: cls(project=ctx.settings.telemetry.langsmith_project),
        ),
    },
    "metrics": {
        "noop": _plain("telemetry.noop", "NoopMetrics"),
        "memory": _plain("telemetry.memory", "RecordingMetrics"),
        "otel": _lazy(
            "telemetry.otel_genai",
            "OtelMetrics",
            lambda cls, ctx: cls(service_name=ctx.settings.telemetry.service_name),
        ),
        "prometheus": _plain("telemetry.prometheus", "PrometheusMetrics"),
    },
    "audit": {
        "noop": _plain("telemetry.noop", "NoopAuditLog"),
        "memory": _plain("telemetry.memory", "RecordingAuditLog"),
        "memory_store": _clocked("telemetry.memory", "InMemoryAuditStore"),  # hash-chained, queryable
        "postgres": _pg("postgres.stores", "PostgresAuditStore", clock=True),
    },
    "identity": {
        "headers": _lazy(
            "identity.headers", "HeaderIdentity", lambda cls, ctx: cls(default_tenant=ctx.settings.auth.default_tenant)
        ),
        "jwt": _jwt_identity,
    },
    "documents": {
        "memory": _plain("documents.memory", "InMemoryDocumentRegistry"),
        "postgres": _pg("postgres.stores", "PostgresDocumentRegistry"),
    },
    "prompts": {
        "memory": _clocked("prompts.memory", "InMemoryPromptStore"),
        "postgres": _pg("postgres.stores", "PostgresPromptStore", clock=True),
    },
    "feedback": {
        "memory": _plain("feedback.memory", "InMemoryFeedbackStore"),
        "postgres": _pg("postgres.stores", "PostgresFeedbackStore"),
    },
    "approvals": {
        "memory": _plain("approvals.memory", "InMemoryApprovalStore"),
        "postgres": _pg("postgres.stores", "PostgresApprovalStore"),
    },
    "long_term_memory": {
        "memory": _plain("memory.ltm_memory", "InMemoryLongTermMemory"),
        "postgres": _pg("postgres.memory_store", "PostgresLongTermMemory"),
    },
    "eval_store": {
        "memory": _clocked("evals.memory", "InMemoryEvalStore"),
        "sqlite": _sqlite_evals,
        "postgres": _pg("postgres.stores", "PostgresEvalStore", clock=True),
    },
}

POSTGRES_ADAPTERS = {
    ("vector", "pgvector"),
    ("lexical", "postgres"),
    ("episodic", "postgres"),
    ("outbox", "postgres"),
    ("ledger", "postgres"),
    ("reconciliation", "postgres"),
    ("audit", "postgres"),
    ("documents", "postgres"),
    ("prompts", "postgres"),
    ("feedback", "postgres"),
    ("approvals", "postgres"),
    ("eval_store", "postgres"),
    ("long_term_memory", "postgres"),
}


def selections(settings: Settings) -> list[tuple[str, str]]:
    a = settings.adapters
    pairs = [(cap, getattr(a, cap)) for cap in REGISTRY if cap not in ("tracer", "identity")]
    pairs.append(("identity", settings.auth.mode))
    pairs += [("tracer", name) for name in a.tracer]
    return pairs


def validate(settings: Settings) -> list[str]:
    """Return human-readable configuration errors (empty list = valid)."""
    errors = [
        f"adapters.{cap}: unknown adapter {name!r} (choose from {sorted(REGISTRY[cap])})"
        for cap, name in selections(settings)
        if name not in REGISTRY[cap]
    ]
    errors += [
        f"models.tiers.{tier}.provider: unknown provider {spec.provider!r} (choose from {sorted(LLM_PROVIDERS)})"
        for tier, spec in settings.models.tiers.items()
        if spec.provider not in LLM_PROVIDERS
    ]
    return errors


def needs_postgres(settings: Settings) -> bool:
    return any(pair in POSTGRES_ADAPTERS for pair in selections(settings))


def build(capability: str, ctx: BuildContext, name: str | None = None) -> Any:
    chosen = name or (
        ctx.settings.auth.mode if capability == "identity" else getattr(ctx.settings.adapters, capability)
    )
    try:
        factory = REGISTRY[capability][chosen]
    except KeyError as exc:
        raise ConfigurationError(f"adapters.{capability}: unknown adapter {chosen!r}") from exc
    return factory(ctx)


def build_llm(ctx: BuildContext, spec: ModelTierSettings) -> Any:
    try:
        return LLM_PROVIDERS[spec.provider](ctx, spec)
    except KeyError as exc:
        raise ConfigurationError(f"unknown LLM provider {spec.provider!r}") from exc
