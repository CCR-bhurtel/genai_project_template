"""Typed settings: YAML deep-merge + environment overrides, validated with Pydantic.

Merge order (later wins)::

    configs/base.yaml -> models.yaml -> rag.yaml -> evals.yaml -> guardrails.yaml -> prompts.yaml
      -> tools.yaml -> memory.yaml -> tenants/*.yaml -> environments/{GENAI_ENV}.yaml -> overrides/{GENAI_ENV}.yaml
      -> explicit overrides -> GENAI__SECTION__KEY env vars

Example: ``GENAI__APP__LOG_LEVEL=DEBUG``, ``GENAI__ADAPTERS__LEASE=redis``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from genai_platform.domain.models.rag import RetrievalMode


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AppSettings(_Section):
    name: str = "genai-platform"
    environment: str = "local"
    log_level: str = "INFO"
    log_json: bool = True
    termination_grace_seconds: float = 25.0
    drain_buffer_seconds: float = 5.0
    readiness_drain_delay_seconds: float = 5.0
    sse_heartbeat_seconds: float = 15.0
    sse_disconnect_poll_seconds: float = 1.0
    instance_id: str = Field(default_factory=lambda: os.environ.get("HOSTNAME", "local"))


class JwtSettings(_Section):
    issuer: str = ""
    audience: list[str] = Field(default_factory=list)
    jwks_url: str | None = None
    jwks_inline_env: str | None = None  # env var holding a JWKS JSON document (air-gapped installs)
    algorithms: list[str] = Field(default_factory=lambda: ["RS256", "ES256"])
    hs256_secret_env: str | None = None  # dev/test only; rejected in production
    leeway_seconds: int = 30
    required_claims: list[str] = Field(default_factory=lambda: ["exp", "iat", "sub"])
    tenant_claim: str = "tenant_id"
    user_claim: str = "sub"
    groups_claim: str = "groups"
    roles_claim: str = "roles"
    email_claim: str = "email"
    jwks_cache_seconds: int = 300


class AuthSettings(_Section):
    """``headers`` trusts X-Tenant-ID/X-User-ID set by an authenticating gateway; ``jwt`` verifies
    OIDC bearer tokens itself. Header auth is refused in production unless explicitly allowed."""

    mode: Literal["headers", "jwt"] = "headers"
    default_tenant: str | None = "default"
    allow_header_auth_in_production: bool = False
    admin_roles: list[str] = Field(default_factory=lambda: ["admin"])
    privacy_officer_roles: list[str] = Field(default_factory=lambda: ["admin", "dpo"])
    eval_roles: list[str] = Field(default_factory=lambda: ["admin", "ml_engineer"])
    jwt: JwtSettings = JwtSettings()

    @model_validator(mode="after")
    def _jwt_complete(self) -> AuthSettings:
        if self.mode == "jwt" and (not self.jwt.issuer or not self.jwt.audience):
            raise ValueError("auth.jwt.issuer and auth.jwt.audience are required when auth.mode=jwt")
        if self.mode == "jwt" and not (self.jwt.jwks_url or self.jwt.jwks_inline_env or self.jwt.hs256_secret_env):
            raise ValueError("auth.jwt needs jwks_url, jwks_inline_env or hs256_secret_env")
        return self


class HttpSecuritySettings(_Section):
    cors_origins: list[str] = Field(default_factory=list)
    cors_allow_credentials: bool = False
    trusted_hosts: list[str] = Field(default_factory=lambda: ["*"])
    max_body_bytes: int = 1_000_000
    max_upload_bytes: int = 50_000_000
    expose_docs: bool = True
    security_headers: bool = True
    hsts_seconds: int = 31_536_000
    metrics_endpoint: bool = True


class AdapterSelection(_Section):
    embeddings: str = "hashing"
    reranker: str = "noop"
    vector: str = "memory"
    lexical: str = "memory"
    stm: str = "memory"
    episodic: str = "memory"
    graph: str = "memory"
    exact_cache: str = "memory"
    semantic_cache: str = "memory"
    rate_limiter: str = "memory"
    lease: str = "memory"
    queue: str = "memory"
    dlq: str = "memory"
    outbox: str = "memory"
    ledger: str = "memory"
    reconciliation: str = "memory"
    tracer: list[str] = Field(default_factory=lambda: ["noop"])
    metrics: str = "noop"
    audit: str = "noop"
    documents: str = "memory"
    prompts: str = "memory"
    feedback: str = "memory"
    approvals: str = "memory"
    eval_store: str = "sqlite"
    long_term_memory: str = "memory"


class RedisSettings(_Section):
    url: SecretStr = SecretStr("redis://localhost:6379/0")


class PostgresSettings(_Section):
    dsn: SecretStr = SecretStr("postgresql://genai:local-only@localhost:5432/genai")
    pool_min: int = 1
    pool_max: int = 10
    embedding_dimensions: int = 256
    # "alembic": schema is owned by `genai-platform migrate` (prod); "auto": apply on startup (dev/tests).
    schema_management: Literal["alembic", "auto"] = "auto"


class TimeoutSettings(_Section):
    connect_seconds: float = 3.0
    ttft_seconds: float = 15.0
    read_seconds: float = 30.0
    total_seconds: float = 90.0


class LeaseSettings(_Section):
    ttl_seconds: float = 30.0
    heartbeat_seconds: float = 10.0
    reservation_ttl_seconds: float = 120.0
    visibility_timeout_seconds: float = 60.0

    @model_validator(mode="after")
    def _heartbeat_margin(self) -> LeaseSettings:
        if self.heartbeat_seconds * 2 > self.ttl_seconds:
            raise ValueError("leases.heartbeat_seconds must be <= ttl_seconds / 2 (tolerate one missed beat)")
        return self


class AgentLoopSettings(_Section):
    max_steps: int = 12
    max_tool_calls: int = 20
    wall_clock_deadline_ms: int = 120_000
    max_cost_usd: float = 2.0
    repeated_call_limit: int = 3
    ping_pong_cycles: int = 3
    stall_window: int = 3
    stall_min_token_delta: int = 5
    tool_timeout_seconds: float = 20.0
    max_output_tokens: int = 512


class RetrySettings(_Section):
    max_attempts: int = 3
    base_delay_seconds: float = 0.1
    max_delay_seconds: float = 5.0
    strategy: Literal["full", "decorrelated"] = "full"
    max_retry_after_seconds: float = 30.0


class CircuitBreakerSettings(_Section):
    failure_threshold: int = 5
    recovery_seconds: float = 30.0
    half_open_max_calls: int = 1


class BulkheadSettings(_Section):
    max_concurrent: int = 32
    max_wait_seconds: float = 2.0


class ResilienceSettings(_Section):
    retry: RetrySettings = RetrySettings()
    circuit_breaker: CircuitBreakerSettings = CircuitBreakerSettings()
    bulkhead: BulkheadSettings = BulkheadSettings()


class CacheSettings(_Section):
    exact_ttl_seconds: int = 3600
    semantic_ttl_seconds: int = 3600
    semantic_threshold: float = 0.95
    cacheable_temperature_max: float = 0.0


class RedactionSettings(_Section):
    fields: list[str] = Field(default_factory=lambda: ["api_key", "authorization", "password", "secret", "token"])
    patterns: list[str] = Field(default_factory=list)


class TelemetrySettings(_Section):
    service_name: str = "genai-platform"
    otlp_endpoint: str | None = None
    langsmith_project: str = "genai-platform"


ParserName = Literal["docling", "pdf", "html", "markdown", "plain"]
_DEFAULT_PARSERS: tuple[ParserName, ...] = ("pdf", "html", "markdown", "plain")


class DoclingSettings(_Section):
    do_ocr: bool = True
    do_table_structure: bool = True
    formats: list[str] | None = None


class IngestSettings(_Section):
    embed_batch_size: int = 64
    # Tried in order; the first parser whose ``supports`` matches wins. ``docling`` needs the extra.
    parsers: list[ParserName] = Field(default_factory=lambda: list(_DEFAULT_PARSERS))
    docling: DoclingSettings = DoclingSettings()
    injection_action: Literal["allow", "flag", "quarantine"] = "quarantine"
    pii_action: Literal["allow", "flag", "redact", "block"] = "flag"
    document_ttl_days: int | None = None
    max_document_chars: int = 5_000_000


class ModelTierSettings(_Section):
    provider: str
    name: str
    version: str = "v1"
    base_url: str | None = None
    api_key_env: str | None = None
    max_context_tokens: int = 128_000
    max_output_tokens: int = 4_096
    price_per_1k_input_usd: float = 0.0
    price_per_1k_output_usd: float = 0.0


class RoutingSettings(_Section):
    default_tier: str = "standard"
    canary_tier: str | None = None
    canary_percent: int = Field(default=0, ge=0, le=100)
    allowed_tiers: list[str] | None = None


class ModelsSettings(_Section):
    routing: RoutingSettings = RoutingSettings()
    tiers: dict[str, ModelTierSettings] = Field(
        default_factory=lambda: {"standard": ModelTierSettings(provider="fake", name="deterministic-chat")}
    )
    fallbacks: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _references(self) -> ModelsSettings:
        tiers = set(self.tiers)
        refs = {self.routing.default_tier, *(self.routing.allowed_tiers or [])}
        if self.routing.canary_tier:
            refs.add(self.routing.canary_tier)
        for src, dsts in self.fallbacks.items():
            refs.update([src, *dsts])
        unknown = refs - tiers
        if unknown:
            raise ValueError(f"models: unknown tiers referenced: {sorted(unknown)}")
        return self


class RetrievalSettings(_Section):
    mode: RetrievalMode = RetrievalMode.HYBRID
    top_k: int = 6
    candidate_k: int = 20
    dense_weight: float = Field(default=0.5, ge=0)
    lexical_weight: float = Field(default=0.5, ge=0)
    rrf_k: int = 60


class ChunkingSettings(_Section):
    strategy: Literal["fixed", "token", "recursive", "sentence", "structure", "semantic", "parent_child", "page"] = (
        "recursive"
    )
    size: int = 800
    overlap: int = 100
    max_tokens: int = 256
    overlap_tokens: int = 32
    semantic_percentile: float = Field(default=90.0, gt=0, lt=100)
    parent_strategy: str = "structure"
    parent_size: int = 1500
    include_headings: bool = True


class RerankerSettings(_Section):
    enabled: bool = False
    top_n: int = 6
    timeout_seconds: float = 2.0


class AclSettings(_Section):
    mode: Literal["strict", "tenant"] = "strict"


class CitationSettings(_Section):
    required: bool = True
    min_citations: int = 1


class RagSettings(_Section):
    retrieval: RetrievalSettings = RetrievalSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    reranker: RerankerSettings = RerankerSettings()
    acl: AclSettings = AclSettings()
    citations: CitationSettings = CitationSettings()
    retrieval_share: float = 0.6
    max_output_tokens: int = 512
    system_prompt_name: str | None = "rag.answer"
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    semantic_cache_enabled: bool = False
    semantic_threshold: float = 0.95
    expand_parents: bool = False
    drop_injected_context: bool = True

    @model_validator(mode="after")
    def _weights(self) -> RagSettings:
        r = self.retrieval
        if r.mode is RetrievalMode.HYBRID and r.dense_weight + r.lexical_weight <= 0:
            raise ValueError("rag.retrieval: hybrid mode needs a positive dense_weight + lexical_weight")
        if self.chunking.overlap >= self.chunking.size:
            raise ValueError("rag.chunking.overlap must be smaller than size")
        return self


class EvalThresholds(_Section):
    recall_at_k: float = 0.8
    mrr: float = 0.7
    ndcg: float = 0.7
    acl_leaks: int = 0
    faithfulness: float = 0.8
    contextual_precision: float = 0.7
    contextual_recall: float = 0.7
    answer_relevancy: float = 0.7
    agent_guard_pass_rate: float = 1.0
    max_cost_usd: float = 1.0
    max_p95_latency_ms: float = 5000.0


class EvalSettings(_Section):
    k: int = 5
    thresholds: EvalThresholds = EvalThresholds()
    judge_model: str = "gpt-4o-mini"
    datasets_dir: str = "evals/datasets"
    reports_dir: str = "evals/reports"
    suites: list[str] = Field(default_factory=lambda: ["retrieval_only", "agent_guards"])
    store_path: str = "evals/store/evals.db"  # SQLite (works offline); adapters.eval_store=postgres to share
    label: str = "main"
    regression_tolerance: float = 0.02
    latency_regression_factor: float = 1.5


class TenantSettings(_Section):
    tenant_id: str
    tier: str = "standard"
    rpm: int = 120
    tpm: int = 120_000
    max_concurrency: int = 8
    budget_usd: float = 100.0
    allowed_providers: list[str] | None = None  # data-residency / vendor allowlist
    data_region: str | None = None
    legal_hold: bool = False


class ChatSettings(_Section):
    system_prompt_name: str | None = "chat.system"
    allow_client_system_messages: bool = False


class StagePolicySettings(_Section):
    detectors: list[str] = Field(default_factory=list)
    actions: dict[str, Literal["allow", "flag", "redact", "block"]] = Field(default_factory=dict)
    block_min_severity: Literal["low", "medium", "high", "critical"] | None = "high"


class DetectorSettings(_Section):
    pii_types: list[str] | None = None
    pii_custom: dict[str, str] = Field(default_factory=dict)
    injection_threshold: float = 1.0
    injection_extra_rules: dict[str, str] = Field(default_factory=dict)
    exfiltration_allowed_domains: list[str] = Field(default_factory=list)
    topics_allowed: dict[str, list[str]] = Field(default_factory=dict)
    topics_denied: dict[str, list[str]] = Field(default_factory=dict)
    scope_topics: dict[str, str] = Field(default_factory=dict)  # embedding scope: name -> description
    scope_threshold: float = 0.35
    blocklist: dict[str, list[str]] | None = None
    leakage_ngram: int = 10
    style_banned_phrases: list[str] = Field(default_factory=list)
    style_max_chars: int | None = None
    style_max_exclamations: int | None = 3
    style_max_upper_ratio: float | None = 0.6
    external: list[Literal["openai_moderation", "presidio"]] = Field(default_factory=list)


GuardStageName = Literal["input", "context", "tool_args", "tool_result", "output", "ingest"]


class GuardrailSettings(_Section):
    enabled: bool = True
    fail_closed: bool = True
    detector_timeout_seconds: float = 2.0
    max_input_chars: int = 32_000
    pseudonymize_pii: bool = True
    restore_pii_in_output: bool = True
    canary: bool = True
    disclaimer: str | None = None
    detectors: DetectorSettings = DetectorSettings()
    stages: dict[GuardStageName, StagePolicySettings] = Field(default_factory=dict)
    tenants: dict[str, dict[GuardStageName, StagePolicySettings]] = Field(default_factory=dict)


class PromptDefinitionSettings(_Section):
    template: str
    description: str = ""
    model_tier: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    labels: list[str] = Field(default_factory=lambda: ["production"])


class PromptSettings(_Section):
    seed: bool = True  # publish configs/prompts.yaml definitions at startup (idempotent)
    promote_changes: bool = True  # move "production" to a changed seed version (GitOps)
    canary_percent: int = Field(default=0, ge=0, le=100)
    cache_ttl_seconds: float = 30.0
    definitions: dict[str, PromptDefinitionSettings] = Field(default_factory=dict)


class ToolSettings(_Section):
    deny_unknown: bool = True
    builtin: list[str] = Field(default_factory=lambda: ["search_knowledge", "calculator", "notify_team"])
    # Per-tool policy overrides (any ToolPolicy field): roles, approval, limits, timeouts...
    policies: dict[str, dict[str, Any]] = Field(default_factory=dict)


class AgentDefinitionSettings(_Section):
    prompt: str
    tools: list[str] = Field(default_factory=list)
    handoffs: list[str] = Field(default_factory=list)


class FeedbackSettings(_Section):
    enabled: bool = True
    record_responses: bool = True
    reviewer_roles: list[str] = Field(default_factory=lambda: ["admin", "reviewer"])


DataClassName = Literal["documents", "feedback", "responses", "approvals", "audit", "episodic"]


class ComplianceSettings(_Section):
    retention_days: dict[DataClassName, int | None] = Field(
        default_factory=lambda: {  # type: ignore[arg-type]
            "documents": None,
            "feedback": 365,
            "responses": 90,
            "approvals": 365,
            "audit": 2555,
            "episodic": 180,
        }
    )
    tenant_retention_days: dict[str, dict[DataClassName, int | None]] = Field(default_factory=dict)
    retention_interval_seconds: float = 3600.0


MemoryKindName = Literal["semantic", "episodic", "procedural", "profile", "summary"]


class MemorySettings(_Section):
    enabled: bool = True
    half_life_days: dict[MemoryKindName, float] = Field(default_factory=dict)  # merged over code defaults
    ttl_days: dict[MemoryKindName, int | None] = Field(default_factory=dict)
    forget_threshold: float = Field(default=0.05, ge=0, le=1)
    max_items_per_namespace: int = Field(default=2000, gt=0)
    dedupe_threshold: float = Field(default=0.92, gt=0, le=1)
    relevance_weight: float = Field(default=0.7, ge=0, le=1)
    min_relevance: float = Field(default=0.15, ge=0, le=1)
    recall_limit: int = Field(default=8, gt=0, le=50)
    pii_policy: Literal["allow", "redact", "block"] = "redact"
    admin_roles: list[str] = Field(default_factory=lambda: ["admin", "memory_admin"])
    shared_namespaces: list[str] = Field(default_factory=lambda: ["tenant"])
    profile_keys: list[str] | None = None
    window_tokens: int = 2000
    summarize_after_messages: int = 30
    keep_recent_messages: int = 10
    summarizer: Literal["extractive", "llm"] = "extractive"
    extraction: Literal["off", "heuristic", "llm", "both"] = "heuristic"
    max_extracted_per_turn: int = 5
    associative: bool = True
    model_tier: str | None = None  # tier for summaries/extraction (cheap model)
    tools: list[str] = Field(
        default_factory=lambda: ["memory_save", "memory_search", "memory_forget", "profile_get", "profile_update"]
    )
    chat_integration: bool = False  # inject memory context into /v1/chat and learn from turns
    forget_interval_seconds: float = 3600.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GENAI__", env_nested_delimiter="__", extra="forbid", frozen=True)

    app: AppSettings = AppSettings()
    auth: AuthSettings = AuthSettings()
    adapters: AdapterSelection = AdapterSelection()
    redis: RedisSettings = RedisSettings()
    postgres: PostgresSettings = PostgresSettings()
    timeouts: TimeoutSettings = TimeoutSettings()
    leases: LeaseSettings = LeaseSettings()
    agent: AgentLoopSettings = AgentLoopSettings()
    resilience: ResilienceSettings = ResilienceSettings()
    cache: CacheSettings = CacheSettings()
    redaction: RedactionSettings = RedactionSettings()
    telemetry: TelemetrySettings = TelemetrySettings()
    ingest: IngestSettings = IngestSettings()
    models: ModelsSettings = ModelsSettings()
    rag: RagSettings = RagSettings()
    evals: EvalSettings = EvalSettings()
    tenants: dict[str, TenantSettings] = Field(default_factory=dict)
    http: HttpSecuritySettings = HttpSecuritySettings()
    chat: ChatSettings = ChatSettings()
    guardrails: GuardrailSettings = GuardrailSettings()
    prompts: PromptSettings = PromptSettings()
    tools: ToolSettings = ToolSettings()
    agents: dict[str, AgentDefinitionSettings] = Field(default_factory=dict)
    feedback: FeedbackSettings = FeedbackSettings()
    compliance: ComplianceSettings = ComplianceSettings()
    memory: MemorySettings = MemorySettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment variables override YAML (passed as init kwargs).
        return env_settings, init_settings, file_secret_settings

    @model_validator(mode="after")
    def _cross_checks(self) -> Settings:
        if self.app.drain_buffer_seconds >= self.app.termination_grace_seconds:
            raise ValueError("app.drain_buffer_seconds must be < termination_grace_seconds")
        for t in self.tenants.values():
            if t.tier not in self.models.tiers:
                raise ValueError(f"tenant {t.tenant_id!r} uses unknown tier {t.tier!r}")
        if self.is_production:
            if self.auth.mode == "headers" and not self.auth.allow_header_auth_in_production:
                raise ValueError(
                    "auth.mode=headers in production: use auth.mode=jwt, or set "
                    "auth.allow_header_auth_in_production=true behind an authenticating gateway"
                )
            if self.auth.jwt.hs256_secret_env:
                raise ValueError("auth.jwt.hs256_secret_env (symmetric JWT) is not allowed in production")
            if "local-only" in self.postgres.dsn.get_secret_value() and needs_real_postgres(self):
                raise ValueError("postgres.dsn still has the local default password in production")
            if self.http.expose_docs:
                raise ValueError("http.expose_docs must be false in production")
        for name, agent in self.agents.items():
            unknown = set(agent.handoffs) - set(self.agents)
            if unknown:
                raise ValueError(f"agents.{name}.handoffs: unknown agents {sorted(unknown)}")
        return self

    @property
    def is_production(self) -> bool:
        return self.app.environment in ("prod", "production")


def needs_real_postgres(settings: Settings) -> bool:
    a = settings.adapters
    return "pgvector" in (a.vector,) or "postgres" in (
        a.lexical,
        a.episodic,
        a.outbox,
        a.ledger,
        a.reconciliation,
        a.documents,
        a.prompts,
        a.feedback,
        a.approvals,
        a.eval_store,
        a.audit,
        a.long_term_memory,
    )


def deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; lists and scalars in ``override`` replace those in ``base``."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return data


def default_config_dir() -> Path:
    env = os.environ.get("GENAI_CONFIG_DIR")
    if env:
        return Path(env)
    for candidate in (Path.cwd() / "configs", Path(__file__).resolve().parents[3] / "configs"):
        if candidate.is_dir():
            return candidate
    return Path.cwd() / "configs"


def load_raw_config(
    config_dir: Path | None = None, env: str | None = None, *, include_overrides: bool = True
) -> dict[str, Any]:
    root = config_dir or default_config_dir()
    env = env or os.environ.get("GENAI_ENV", "local")
    merged: dict[str, Any] = {}
    for name in (
        "base.yaml",
        "models.yaml",
        "rag.yaml",
        "evals.yaml",
        "guardrails.yaml",
        "prompts.yaml",
        "tools.yaml",
        "memory.yaml",
    ):
        merged = deep_merge(merged, _read_yaml(root / name))
    tenants: dict[str, Any] = {}
    for path in sorted((root / "tenants").glob("*.yaml")):
        t = _read_yaml(path)
        tenants[t["tenant_id"]] = t
    merged["tenants"] = deep_merge(tenants, merged.get("tenants", {}))
    env_file = root / "environments" / f"{env}.yaml"
    if env != "local" and not env_file.exists():
        raise FileNotFoundError(f"no environment overlay {env_file}")
    merged = deep_merge(merged, _read_yaml(env_file))
    # Rollback overlay written by `genai-eval config rollback` (delete the file to undo).
    if include_overrides:
        merged = deep_merge(merged, _read_yaml(root / "overrides" / f"{env}.yaml"))
    merged.setdefault("app", {})["environment"] = env
    return merged


def load_settings(
    config_dir: Path | None = None, env: str | None = None, overrides: Mapping[str, Any] | None = None
) -> Settings:
    raw = load_raw_config(config_dir, env)
    if overrides:
        raw = deep_merge(raw, overrides)
    return Settings(**raw)
