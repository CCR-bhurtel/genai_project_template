"""Builds every port from config and wires the use cases. The only module that knows both
``application`` and ``adapters`` (composition root)."""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from genai_platform.application.agents_catalog import AgentCatalog, AgentDefinition
from genai_platform.application.compliance import ComplianceService, RetentionPolicy
from genai_platform.application.context.packer import ContextPacker
from genai_platform.application.evals.registry import EvalRegistry
from genai_platform.application.feedback import FeedbackService
from genai_platform.application.guards.acl_guard import AclMode
from genai_platform.application.guards.deadline import DeadlinePolicy
from genai_platform.application.ingestion.chunking import build_chunker
from genai_platform.application.memory import (
    AssociativeMemory,
    ExtractiveSummarizer,
    ForgettingService,
    HeuristicExtractor,
    LLMExtractor,
    LLMSummarizer,
    MemoryConfig,
    MemoryCore,
    MemoryManager,
    NoExtractor,
    SummaryMemory,
    WorkingMemory,
    register_memory_tools,
)
from genai_platform.application.memory.config import DEFAULT_HALF_LIFE_DAYS, DEFAULT_TTL_DAYS
from genai_platform.application.memory.extraction import Extractor, combine
from genai_platform.application.memory.llm import MeteredCompletion
from genai_platform.application.prompts.registry import PromptDefinition, PromptRegistry
from genai_platform.application.reconciliation.billing_audit import BillingAudit
from genai_platform.application.reconciliation.lease_reaper import LeaseReaper
from genai_platform.application.reconciliation.settle_usage import UsageMeter
from genai_platform.application.resilience.bulkhead import BulkheadRegistry
from genai_platform.application.resilience.circuit_breaker import BreakerConfig, CircuitBreakerRegistry
from genai_platform.application.resilience.llm_gateway import LLMGateway, ModelProfile, RoutingConfig
from genai_platform.application.resilience.retry_jitter import RetryPolicy
from genai_platform.application.security.guardrails import GuardrailService
from genai_platform.application.tenancy import TenantDirectory
from genai_platform.application.tools.approvals import ApprovalService
from genai_platform.application.tools.builtin import register_builtin_tools
from genai_platform.application.tools.gate import ToolGate
from genai_platform.application.tools.registry import ToolRegistry
from genai_platform.application.use_cases.agent_supervisor import AgentConfig, AgentSupervisor
from genai_platform.application.use_cases.chat_stream import ChatConfig, ChatService
from genai_platform.application.use_cases.ingest_pipeline import IngestConfig, IngestPipeline, ParserRouter
from genai_platform.application.use_cases.rag_answer import RagAnswerUseCase, RagConfig
from genai_platform.application.use_cases.retrieval import RetrievalConfig, Retriever
from genai_platform.bootstrap import registry
from genai_platform.bootstrap.ai_security import build_guardrails
from genai_platform.bootstrap.registry import BuildContext
from genai_platform.bootstrap.settings import Settings
from genai_platform.domain.errors import ConfigurationError
from genai_platform.domain.models.budgets import RunBudget
from genai_platform.domain.models.compliance import DataClass
from genai_platform.domain.models.documents import IndexProfile
from genai_platform.domain.models.memory import MemoryKind
from genai_platform.domain.models.tenancy import TenantPolicy
from genai_platform.domain.policies.loop_policy import LoopPolicy
from genai_platform.domain.policies.pricing import ModelPricing
from genai_platform.domain.policies.routing import ModelTarget
from genai_platform.domain.ports.approvals import ApprovalStorePort
from genai_platform.domain.ports.clock import Clock, SystemClock
from genai_platform.domain.ports.documents import DocumentParserPort, DocumentRegistryPort
from genai_platform.domain.ports.evals import EvalStorePort
from genai_platform.domain.ports.feedback import FeedbackStorePort
from genai_platform.domain.ports.identity import IdentityPort
from genai_platform.domain.ports.lease import LeasePort
from genai_platform.domain.ports.llm import EmbeddingPort, LLMPort, RerankerPort
from genai_platform.domain.ports.memory import LongTermMemoryPort
from genai_platform.domain.ports.prompts import PromptStorePort
from genai_platform.domain.ports.queue import DeadLetterPort, OutboxPort, QueuePort
from genai_platform.domain.ports.telemetry import AuditLogPort, MetricsPort, TracerPort

ReadinessCheck = Callable[[], Awaitable[bool]]


@dataclass
class Ports:
    llms: dict[str, LLMPort]
    embeddings: EmbeddingPort
    reranker: RerankerPort
    vector: Any
    lexical: Any
    stm: Any
    episodic: Any
    graph: Any
    exact_cache: Any
    semantic_cache: Any
    rate_limiter: Any
    lease: LeasePort
    queue: QueuePort
    dlq: DeadLetterPort
    outbox: OutboxPort
    ledger: Any
    reconciliation: Any
    tracer: TracerPort
    metrics: MetricsPort
    audit: AuditLogPort
    identity: IdentityPort
    documents: DocumentRegistryPort
    prompt_store: PromptStorePort
    feedback: FeedbackStorePort
    approvals: ApprovalStorePort
    eval_store: EvalStorePort
    long_term_memory: LongTermMemoryPort


@dataclass
class Container:
    settings: Settings
    clock: Clock
    ports: Ports
    tenants: TenantDirectory
    breakers: CircuitBreakerRegistry
    gateway: LLMGateway
    meter: UsageMeter
    chat: ChatService
    retriever: Retriever
    rag: RagAnswerUseCase
    ingest: IngestPipeline
    agents: AgentSupervisor
    reaper: LeaseReaper
    billing_audit: BillingAudit
    context: BuildContext
    guardrails: GuardrailService
    prompts: PromptRegistry
    tools: ToolRegistry
    tool_gate: ToolGate
    approvals: ApprovalService
    catalog: AgentCatalog
    feedback: FeedbackService
    compliance: ComplianceService
    evals: EvalRegistry
    parsers: ParserRouter
    memory: MemoryManager
    readiness_checks: dict[str, ReadinessCheck] = field(default_factory=dict)

    async def agent_specs(self, principal: Any, run_id: str) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Agents for this caller: the configured catalog (versioned prompts + permitted tools),
        or the built-in pair when no catalog is configured."""
        if self.catalog.definitions:
            return await self.catalog.build(principal, run_id)
        from genai_platform.application.use_cases.builtin_tools import default_agents

        return dict(default_agents(self.rag, principal)), ()

    async def readiness(self) -> dict[str, bool]:
        results: dict[str, bool] = {}
        for name, check in self.readiness_checks.items():
            try:
                results[name] = bool(await check())
            except Exception:
                results[name] = False
        return results

    async def aclose(self) -> None:
        for llm in self.ports.llms.values():
            closer = getattr(llm, "aclose", None)
            if closer is not None:
                with contextlib.suppress(Exception):
                    await closer()
        for close in reversed(self.context.closers):
            with contextlib.suppress(Exception):
                result = close()
                if inspect.isawaitable(result):
                    await result


def _tracer(ctx: BuildContext) -> TracerPort:
    names = ctx.settings.adapters.tracer
    tracers = [registry.build("tracer", ctx, n) for n in names]
    if len(tracers) == 1:
        return tracers[0]  # type: ignore[no-any-return]
    from genai_platform.adapters.outbound.telemetry.fanout import FanoutTracer

    return FanoutTracer(tracers)


def _memory(
    s: Settings,
    *,
    ports: Ports,
    clock: Clock,
    guardrails: GuardrailService,
    gateway: LLMGateway,
    meter: UsageMeter,
    tenants: TenantDirectory,
) -> MemoryManager:
    m = s.memory
    config = MemoryConfig(
        enabled=m.enabled,
        half_life_days={**DEFAULT_HALF_LIFE_DAYS, **{MemoryKind(k): v for k, v in m.half_life_days.items()}},
        ttl_days={**DEFAULT_TTL_DAYS, **{MemoryKind(k): v for k, v in m.ttl_days.items()}},
        forget_threshold=m.forget_threshold,
        max_items_per_namespace=m.max_items_per_namespace,
        dedupe_threshold=m.dedupe_threshold,
        relevance_weight=m.relevance_weight,
        min_relevance=m.min_relevance,
        recall_limit=m.recall_limit,
        pii_policy=m.pii_policy,
        admin_roles=frozenset(m.admin_roles),
        shared_namespaces=tuple(m.shared_namespaces),
        profile_keys=frozenset(m.profile_keys) if m.profile_keys is not None else None,
        window_tokens=m.window_tokens,
        summarize_after_messages=m.summarize_after_messages,
        keep_recent_messages=m.keep_recent_messages,
        extraction="llm" if m.extraction == "both" else m.extraction,
        max_extracted_per_turn=m.max_extracted_per_turn,
        associative=m.associative,
    )
    core = MemoryCore(
        store=ports.long_term_memory,
        clock=clock,
        metrics=ports.metrics,
        config=config,
        embedder=ports.embeddings,
        guardrails=guardrails,
        graph=ports.graph if m.associative else None,
    )
    complete = MeteredCompletion(gateway=gateway, meter=meter, tenants=tenants, model_tier=m.model_tier)
    working = WorkingMemory(ports.stm)
    summarizer = LLMSummarizer(complete) if m.summarizer == "llm" else ExtractiveSummarizer()
    extractors: list[Extractor] = []
    if m.extraction in ("heuristic", "both"):
        extractors.append(HeuristicExtractor(max_candidates=m.max_extracted_per_turn))
    if m.extraction in ("llm", "both"):
        extractors.append(LLMExtractor(complete, max_candidates=m.max_extracted_per_turn))
    extractor: Extractor = combine(extractors) if extractors else NoExtractor()
    return MemoryManager(
        core=core,
        working=working,
        summaries=SummaryMemory(core, working, summarizer),
        extractor=extractor,
        associative=AssociativeMemory(core, ports.graph) if m.associative else None,
        forgetting=ForgettingService(core, audit=ports.audit),
    )


def _parsers(settings: Settings) -> list[DocumentParserPort]:
    from genai_platform.adapters.outbound.parsers.basic import HtmlParser, MarkdownParser, PlainTextParser

    out: list[DocumentParserPort] = []
    for name in settings.ingest.parsers:
        if name == "docling":
            from genai_platform.adapters.outbound.parsers.docling import DoclingParser

            dl = settings.ingest.docling
            out.append(DoclingParser(do_ocr=dl.do_ocr, do_table_structure=dl.do_table_structure, formats=dl.formats))
        elif name == "pdf":
            from genai_platform.adapters.outbound.parsers.pdf import PdfParser

            out.append(PdfParser())
        elif name == "html":
            out.append(HtmlParser())
        elif name == "markdown":
            out.append(MarkdownParser())
        else:
            out.append(PlainTextParser())
    return out


async def build_container(
    settings: Settings,
    *,
    clock: Clock | None = None,
    overrides: Mapping[str, Any] | None = None,
    extra_tools: Callable[[ToolRegistry], None] | None = None,
) -> Container:
    """``overrides`` replaces individual ports by capability name (``"llm:<tier>"`` for models).
    ``extra_tools`` registers application-specific tools (see ``application/tools/registry.py``).

    Used by tests/evals to inject scripted LLMs or recording telemetry without editing YAML.
    """
    if settings.is_production and any(t.provider == "fake" for t in settings.models.tiers.values()):
        raise ConfigurationError("configure real providers for every production model tier before startup")
    errors = registry.validate(settings)
    if errors:
        raise ConfigurationError("; ".join(errors))
    overrides = dict(overrides or {})
    clock = clock or SystemClock()
    ctx = BuildContext(settings=settings, clock=clock)
    if registry.needs_postgres(settings):
        from genai_platform.adapters.outbound._postgres import create_pool

        pg = settings.postgres
        ctx.pg_pool = await create_pool(pg.dsn.get_secret_value(), min_size=pg.pool_min, max_size=pg.pool_max)
        ctx.closers.append(ctx.pg_pool.close)
        if pg.schema_management == "auto":
            # Dev/tests only. Production runs `genai-platform migrate` (Alembic) as a deploy step.
            from genai_platform.adapters.outbound._postgres import apply_schema

            await apply_schema(ctx.pg_pool, embedding_dims=pg.embedding_dimensions)

    def get(cap: str) -> Any:
        return overrides[cap] if cap in overrides else registry.build(cap, ctx)

    llms: dict[str, LLMPort] = {
        tier: overrides.get(f"llm:{tier}") or registry.build_llm(ctx, spec)
        for tier, spec in settings.models.tiers.items()
    }
    ports = Ports(
        llms=llms,
        embeddings=get("embeddings"),
        reranker=get("reranker"),
        vector=get("vector"),
        lexical=get("lexical"),
        stm=get("stm"),
        episodic=get("episodic"),
        graph=get("graph"),
        exact_cache=get("exact_cache"),
        semantic_cache=get("semantic_cache"),
        rate_limiter=get("rate_limiter"),
        lease=get("lease"),
        queue=get("queue"),
        dlq=get("dlq"),
        outbox=get("outbox"),
        ledger=get("ledger"),
        reconciliation=get("reconciliation"),
        tracer=overrides["tracer"] if "tracer" in overrides else _tracer(ctx),
        metrics=get("metrics"),
        audit=get("audit"),
        identity=get("identity"),
        documents=get("documents"),
        prompt_store=get("prompts"),
        feedback=get("feedback"),
        approvals=get("approvals"),
        eval_store=get("eval_store"),
        long_term_memory=get("long_term_memory"),
    )

    s = settings
    tenants = TenantDirectory(
        {
            tid: TenantPolicy(
                **{
                    **t.model_dump(),
                    "allowed_providers": tuple(t.allowed_providers) if t.allowed_providers is not None else None,
                }
            )
            for tid, t in s.tenants.items()
        },
        default_tenant=s.auth.default_tenant,
    )
    profiles = {
        tier: ModelProfile(
            target=ModelTarget(tier=tier, provider=spec.provider, model=spec.name, version=spec.version),
            pricing=ModelPricing(
                input_per_1k_usd=spec.price_per_1k_input_usd, output_per_1k_usd=spec.price_per_1k_output_usd
            ),
            max_context_tokens=spec.max_context_tokens,
            max_output_tokens=spec.max_output_tokens,
        )
        for tier, spec in s.models.tiers.items()
    }
    rs = s.resilience
    breakers = CircuitBreakerRegistry(
        BreakerConfig(
            failure_threshold=rs.circuit_breaker.failure_threshold,
            recovery_seconds=rs.circuit_breaker.recovery_seconds,
            half_open_max_calls=rs.circuit_breaker.half_open_max_calls,
        ),
        clock=clock,
    )
    gateway = LLMGateway(
        profiles=profiles,
        adapters=llms,
        fallbacks=s.models.fallbacks,
        breakers=breakers,
        bulkheads=BulkheadRegistry(
            max_concurrent=rs.bulkhead.max_concurrent, max_wait_seconds=rs.bulkhead.max_wait_seconds
        ),
        retry_policy=RetryPolicy(
            max_attempts=rs.retry.max_attempts,
            base_delay_seconds=rs.retry.base_delay_seconds,
            max_delay_seconds=rs.retry.max_delay_seconds,
            strategy=rs.retry.strategy,
            max_retry_after_seconds=rs.retry.max_retry_after_seconds,
        ),
        deadline_policy=DeadlinePolicy(
            connect_seconds=s.timeouts.connect_seconds,
            ttft_seconds=s.timeouts.ttft_seconds,
            read_seconds=s.timeouts.read_seconds,
            total_seconds=s.timeouts.total_seconds,
        ),
        routing=RoutingConfig(
            default_tier=s.models.routing.default_tier,
            canary_tier=s.models.routing.canary_tier,
            canary_percent=s.models.routing.canary_percent,
            allowed_tiers=tuple(s.models.routing.allowed_tiers) if s.models.routing.allowed_tiers else None,
        ),
        clock=clock,
        metrics=ports.metrics,
    )
    meter = UsageMeter(
        limiter=ports.rate_limiter,
        ledger=ports.ledger,
        tenants=tenants,
        clock=clock,
        metrics=ports.metrics,
        reservation_ttl_seconds=s.leases.reservation_ttl_seconds,
    )
    guardrails = build_guardrails(s, embedder=ports.embeddings, metrics=ports.metrics, audit=ports.audit)
    prompts = PromptRegistry(
        ports.prompt_store,
        clock=clock,
        audit=ports.audit,
        canary_percent=s.prompts.canary_percent,
        cache_ttl_seconds=s.prompts.cache_ttl_seconds,
    )
    if s.prompts.seed and s.prompts.definitions:
        await prompts.seed(
            [
                PromptDefinition(
                    name=name,
                    template=d.template,
                    description=d.description,
                    model_tier=d.model_tier,
                    temperature=d.temperature,
                    max_output_tokens=d.max_output_tokens,
                    labels=tuple(d.labels),
                )
                for name, d in s.prompts.definitions.items()
            ],
            promote_changes=s.prompts.promote_changes,
        )
    memory = _memory(s, ports=ports, clock=clock, guardrails=guardrails, gateway=gateway, meter=meter, tenants=tenants)
    chat = ChatService(
        gateway=gateway,
        meter=meter,
        cache=ports.exact_cache,
        tenants=tenants,
        tracer=ports.tracer,
        metrics=ports.metrics,
        config=ChatConfig(
            exact_cache_ttl_seconds=s.cache.exact_ttl_seconds,
            cacheable_temperature_max=s.cache.cacheable_temperature_max,
            system_prompt_name=s.chat.system_prompt_name,
            allow_client_system_messages=s.chat.allow_client_system_messages,
            memory_enabled=s.memory.enabled and s.memory.chat_integration,
        ),
        prompts=prompts,
        guardrails=guardrails,
        memory=memory,
    )
    r = s.rag
    ch = r.chunking
    chunker = build_chunker(
        ch.strategy,
        size=ch.size,
        overlap=ch.overlap,
        max_tokens=ch.max_tokens,
        overlap_tokens=ch.overlap_tokens,
        semantic_percentile=ch.semantic_percentile,
        parent_strategy=ch.parent_strategy,
        parent_size=ch.parent_size,
        include_headings=ch.include_headings,
        embedder=ports.embeddings,
    )
    index_profile = IndexProfile(
        embedding_model=ports.embeddings.model_version,  # same key the ingest pipeline stamps on chunks
        chunker=chunker.fingerprint,
    ).key
    retriever = Retriever(
        embedder=ports.embeddings,
        vector=ports.vector,
        lexical=ports.lexical,
        metrics=ports.metrics,
        config=RetrievalConfig(
            mode=r.retrieval.mode,
            candidate_k=r.retrieval.candidate_k,
            dense_weight=r.retrieval.dense_weight,
            lexical_weight=r.retrieval.lexical_weight,
            rrf_k=r.retrieval.rrf_k,
            index_profile=index_profile,
        ),
    )
    rag = RagAnswerUseCase(
        retriever=retriever,
        reranker=ports.reranker,
        gateway=gateway,
        meter=meter,
        tenants=tenants,
        tracer=ports.tracer,
        metrics=ports.metrics,
        config=RagConfig(
            top_k=r.retrieval.top_k,
            rerank_enabled=r.reranker.enabled,
            rerank_top_n=r.reranker.top_n,
            rerank_timeout_seconds=r.reranker.timeout_seconds,
            acl_mode=AclMode(r.acl.mode),
            citations_required=r.citations.required,
            min_citations=r.citations.min_citations,
            retrieval_share=r.retrieval_share,
            max_output_tokens=r.max_output_tokens,
            system_prompt_name=r.system_prompt_name,
            cache_enabled=r.cache_enabled,
            cache_ttl_seconds=r.cache_ttl_seconds,
            semantic_cache_enabled=r.semantic_cache_enabled,
            semantic_threshold=r.semantic_threshold,
            expand_parents=r.expand_parents,
            drop_injected_context=r.drop_injected_context,
        ),
        prompts=prompts,
        guardrails=guardrails,
        exact_cache=ports.exact_cache,
        semantic_cache=ports.semantic_cache,
        embedder=ports.embeddings,
        documents=ports.documents,
        index_profile=index_profile,
    )
    parsers = ParserRouter(_parsers(s), max_bytes=s.http.max_upload_bytes)
    ig = s.ingest
    ingest = IngestPipeline(
        leases=ports.lease,
        embedder=ports.embeddings,
        vector=ports.vector,
        lexical=ports.lexical,
        outbox=ports.outbox,
        clock=clock,
        config=IngestConfig(
            chunk_size=ch.size,
            chunk_overlap=ch.overlap,
            embed_batch_size=ig.embed_batch_size,
            injection_action=ig.injection_action,
            pii_action=ig.pii_action,
            document_ttl_days=ig.document_ttl_days,
            max_document_chars=ig.max_document_chars,
        ),
        registry=ports.documents,
        chunker=chunker,
        parsers=parsers,
        guardrails=guardrails,
        metrics=ports.metrics,
    )

    # --- tools, approvals, agents --------------------------------------------------------------
    tools = ToolRegistry(overrides=s.tools.policies, deny_unknown=s.tools.deny_unknown)
    register_builtin_tools(tools, s.tools.builtin, search=rag.retrieve_visible, outbox=ports.outbox, clock=clock)
    if s.memory.enabled and s.memory.tools:
        register_memory_tools(tools, memory, tuple(s.memory.tools))
    if extra_tools is not None:
        extra_tools(tools)
    unknown_policies = set(s.tools.policies) - set(tools.names())
    if unknown_policies:
        raise ConfigurationError(f"tools.policies: no registered tool named {sorted(unknown_policies)}")
    approvals = ApprovalService(
        store=ports.approvals,
        policies=tools.policy,
        clock=clock,
        outbox=ports.outbox,
        queue=ports.queue,
        audit=ports.audit,
        metrics=ports.metrics,
    )
    tool_gate = ToolGate(registry=tools, metrics=ports.metrics, approvals=approvals, guardrails=guardrails)
    catalog = AgentCatalog(
        {
            name: AgentDefinition(name=name, prompt=d.prompt, tools=tuple(d.tools), handoffs=tuple(d.handoffs))
            for name, d in s.agents.items()
        },
        prompts=prompts,
        tools=tools,
    )
    a = s.agent
    agents = AgentSupervisor(
        gateway=gateway,
        meter=meter,
        memory=ports.stm,
        tenants=tenants,
        clock=clock,
        tracer=ports.tracer,
        metrics=ports.metrics,
        policy=LoopPolicy(
            budget=RunBudget(
                max_steps=a.max_steps,
                max_tool_calls=a.max_tool_calls,
                wall_clock_deadline_ms=a.wall_clock_deadline_ms,
                max_cost_usd=a.max_cost_usd,
            ),
            repeated_call_limit=a.repeated_call_limit,
            ping_pong_cycles=a.ping_pong_cycles,
            stall_window=a.stall_window,
            stall_min_token_delta=a.stall_min_token_delta,
        ),
        config=AgentConfig(max_output_tokens=a.max_output_tokens, tool_timeout_seconds=a.tool_timeout_seconds),
        tool_gate=tool_gate,
        guardrails=guardrails,
    )
    feedback = FeedbackService(
        store=ports.feedback,
        clock=clock,
        metrics=ports.metrics,
        guardrails=guardrails,
        enabled=s.feedback.enabled,
        record_responses=s.feedback.record_responses,
        reviewer_roles=frozenset(s.feedback.reviewer_roles),
    )
    c = s.compliance
    compliance = ComplianceService(
        clock=clock,
        tenants=tenants,
        policy=RetentionPolicy(
            days={DataClass(k): v for k, v in c.retention_days.items()},
            tenant_overrides={t: {DataClass(k): v for k, v in o.items()} for t, o in c.tenant_retention_days.items()},
        ),
        documents=ports.documents,
        ingest=ingest,
        feedback=ports.feedback,
        approvals=ports.approvals,
        episodic=ports.episodic,
        exact_cache=ports.exact_cache,
        semantic_cache=ports.semantic_cache,
        audit=ports.audit,
        metrics=ports.metrics,
        memory=memory,
    )
    evals = EvalRegistry(ports.eval_store, clock=clock)
    reaper = LeaseReaper(
        ledger=ports.ledger, limiter=ports.rate_limiter, outbox=ports.outbox, clock=clock, metrics=ports.metrics
    )
    audit = BillingAudit(ledger=ports.ledger, store=ports.reconciliation)

    checks: dict[str, ReadinessCheck] = {}
    if ctx.redis is not None:
        redis_client = ctx.redis

        async def redis_ping() -> bool:
            return bool(await redis_client.ping())

        checks["redis"] = redis_ping
    if ctx.pg_pool is not None:
        pool = ctx.pg_pool

        async def pg_ping() -> bool:
            async with pool.acquire() as conn:
                return bool(await conn.fetchval("SELECT 1") == 1)

        checks["postgres"] = pg_ping

    async def breakers_ok() -> bool:
        # Ready unless *every* default-tier breaker is open (then no request can succeed).
        snap = breakers.snapshot()
        return not snap or any(state != "open" for state in snap.values())

    checks["circuit_breakers"] = breakers_ok
    _ = ContextPacker  # re-exported for type discovery by tooling
    return Container(
        settings=s,
        clock=clock,
        ports=ports,
        tenants=tenants,
        breakers=breakers,
        gateway=gateway,
        meter=meter,
        chat=chat,
        retriever=retriever,
        rag=rag,
        ingest=ingest,
        agents=agents,
        reaper=reaper,
        billing_audit=audit,
        context=ctx,
        readiness_checks=checks,
        guardrails=guardrails,
        prompts=prompts,
        tools=tools,
        tool_gate=tool_gate,
        approvals=approvals,
        catalog=catalog,
        feedback=feedback,
        compliance=compliance,
        evals=evals,
        parsers=parsers,
        memory=memory,
    )
