"""Citation-grounded RAG answering.

Pipeline: retrieve (dense|lexical|hybrid) -> **ACL filter** -> rerank (timeout => fallback to
fused order) -> token-exact packing with pinned ``[n]`` markers -> LLM -> citation validation.

Citation validation: every ``[n]`` in the answer must refer to a packed source. Unknown markers
are stripped and the answer is flagged ungrounded. With ``citations_required`` and no visible
sources, the LLM is not called at all (no cost, no hallucination).

Security: INPUT guardrails on the question (the model sees a PII-pseudonymized question; retrieval
uses the original, ACL-scoped), CONTEXT guardrails drop retrieved chunks carrying injected
instructions, OUTPUT guardrails (canary/system-prompt leakage, secrets, PII, tone) run on the answer.

Caching and invalidation:

* exact cache (post-retrieval): key = question + the *content-addressed* ids of the chunks the
  caller can see + model params, partitioned by tenant, ACL hash, model version, index profile
  and prompt version. A changed document produces new chunk ids, a changed ACL changes the
  visible set, a new prompt version or embedding model changes the partition: a stale answer can
  never be served, without any explicit purge.
* semantic cache (pre-retrieval, optional): partition includes the tenant's index *generation*,
  bumped on every document change, so all its entries are invalidated by any change.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from genai_platform.application.context.packer import ContextPacker
from genai_platform.application.guards.acl_guard import AclMode, filter_hits
from genai_platform.application.prompts.registry import PromptRegistry
from genai_platform.application.reconciliation.settle_usage import UsageMeter
from genai_platform.application.resilience.llm_gateway import LLMGateway
from genai_platform.application.security.guardrails import GuardrailService, PiiVault
from genai_platform.application.security.spotlight import UNTRUSTED_DATA_POLICY
from genai_platform.application.tenancy import TenantDirectory
from genai_platform.application.use_cases.chat_stream import estimate_prompt_tokens
from genai_platform.application.use_cases.retrieval import Retriever
from genai_platform.domain.errors import DomainError
from genai_platform.domain.models.messages import Citation, FinishReason, LLMRequest, Message, TokenUsage
from genai_platform.domain.models.rag import RagAnswer, RetrievalHit
from genai_platform.domain.models.security import GuardAction, GuardContext, GuardStage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.policies.context_budget import allocate_context
from genai_platform.domain.ports.cache import CacheScope, ExactCachePort, SemanticCachePort
from genai_platform.domain.ports.documents import DocumentRegistryPort
from genai_platform.domain.ports.llm import EmbeddingPort, RerankerPort
from genai_platform.domain.ports.telemetry import GenAI, MetricsPort, TracerPort

CITATION_RE = re.compile(r"\[(\d+)\]")
NO_CONTEXT_ANSWER = "I couldn't find information you have access to that answers this question."
DEFAULT_SYSTEM_PROMPT = "You are a precise assistant that answers strictly from provided sources."
BLOCKED_ANSWER = "I can't provide that response."


@dataclass(frozen=True)
class RagConfig:
    top_k: int = 6
    rerank_enabled: bool = False
    rerank_top_n: int = 6
    rerank_timeout_seconds: float = 2.0
    acl_mode: AclMode = AclMode.STRICT
    citations_required: bool = True
    min_citations: int = 1
    retrieval_share: float = 0.6
    max_output_tokens: int = 512
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    system_prompt_name: str | None = None  # versioned prompt in the registry (overrides system_prompt)
    cache_enabled: bool = False
    cache_ttl_seconds: int = 3600
    semantic_cache_enabled: bool = False
    semantic_threshold: float = 0.95
    expand_parents: bool = False
    drop_injected_context: bool = True


@dataclass(frozen=True)
class VisibleHits:
    hits: list[RetrievalHit]
    denied: int
    reranked: bool
    rerank_fallback: bool


def extract_citations(answer: str, citation_map: dict[int, RetrievalHit]) -> tuple[str, list[Citation], int]:
    """Return (answer with invalid markers stripped, valid citations in first-use order, #invalid)."""
    seen: dict[int, Citation] = {}
    invalid = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal invalid
        n = int(m.group(1))
        hit = citation_map.get(n)
        if hit is None:
            invalid += 1
            return ""
        if n not in seen:
            c = hit.chunk
            seen[n] = Citation(
                marker=n, document_id=c.document_id, chunk_id=c.chunk_id, quote=c.text[:200], source=c.source
            )
        return m.group(0)

    cleaned = CITATION_RE.sub(repl, answer)
    return cleaned, list(seen.values()), invalid


class RagAnswerUseCase:
    def __init__(
        self,
        *,
        retriever: Retriever,
        reranker: RerankerPort | None,
        gateway: LLMGateway,
        meter: UsageMeter,
        tenants: TenantDirectory,
        tracer: TracerPort,
        metrics: MetricsPort,
        config: RagConfig,
        prompts: PromptRegistry | None = None,
        guardrails: GuardrailService | None = None,
        exact_cache: ExactCachePort | None = None,
        semantic_cache: SemanticCachePort | None = None,
        embedder: EmbeddingPort | None = None,
        documents: DocumentRegistryPort | None = None,
        index_profile: str = "-",
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._gateway = gateway
        self._meter = meter
        self._tenants = tenants
        self._tracer = tracer
        self._metrics = metrics
        self.config = config
        self._prompts = prompts
        self._guardrails = guardrails
        self._exact = exact_cache
        self._semantic = semantic_cache
        self._embedder = embedder
        self._documents = documents
        self.index_profile = index_profile

    async def retrieve_visible(self, principal: Principal, query: str) -> VisibleHits:
        cfg = self.config
        candidates = await self._retriever.retrieve(principal.tenant_id, query)
        decision = filter_hits(candidates, principal, cfg.acl_mode)
        if decision.denied:
            self._metrics.increment("rag.acl_denied", float(len(decision.denied)), tags={"tenant": principal.tenant_id})
        hits = decision.allowed
        reranked = fallback = False
        if cfg.rerank_enabled and self._reranker is not None and hits:
            try:
                hits = await asyncio.wait_for(
                    self._reranker.rerank(query, hits, top_n=cfg.rerank_top_n),
                    timeout=cfg.rerank_timeout_seconds,
                )
                reranked = True
                # Defense in depth: a reranker must never introduce new (unfiltered) chunks.
                hits = filter_hits(hits, principal, cfg.acl_mode).allowed
            except (TimeoutError, DomainError):
                fallback = True
                self._metrics.increment("rag.rerank_fallback")
        hits = hits[: cfg.top_k]
        if cfg.expand_parents:
            hits = _expand_parents(hits)
        return VisibleHits(hits=hits, denied=len(decision.denied), reranked=reranked, rerank_fallback=fallback)

    async def _screen_context(self, principal: Principal, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        if self._guardrails is None or not self.config.drop_injected_context:
            return hits
        kept = []
        for h in hits:
            ctx = GuardContext(tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.CONTEXT)
            result = await self._guardrails.check(GuardStage.CONTEXT, h.chunk.text, ctx)
            if result.blocked:
                self._metrics.increment("rag.context_dropped", tags={"tenant": principal.tenant_id})
                continue
            if result.action is GuardAction.REDACT:
                h = h.model_copy(update={"chunk": h.chunk.model_copy(update={"text": result.text})})
            kept.append(h)
        return kept

    async def _system_prompt(self, principal: Principal) -> tuple[str, tuple[str, ...]]:
        cfg = self.config
        if self._prompts is not None and cfg.system_prompt_name:
            rendered = await self._prompts.render(
                cfg.system_prompt_name, tenant_id=principal.tenant_id, routing_key=principal.user_id
            )
            return rendered.text, (rendered.ref,)
        return cfg.system_prompt, ()

    async def answer(
        self, principal: Principal, question: str, *, model_tier: str | None = None, history: Sequence[Message] = ()
    ) -> RagAnswer:
        cfg = self.config
        with self._tracer.span(
            "rag.answer", {GenAI.OPERATION_NAME: "chat", GenAI.TENANT_ID: principal.tenant_id}
        ) as span:
            vault = PiiVault()
            model_question = question
            guard_cats: set[str] = set()
            if self._guardrails is not None:
                checked = await self._guardrails.check(
                    GuardStage.INPUT,
                    question,
                    GuardContext(tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.INPUT),
                    vault=vault,
                )
                GuardrailService.enforce(checked)
                model_question = checked.text
                guard_cats.update(checked.categories)

            system_prompt, prompt_refs = await self._system_prompt(principal)
            for ref in prompt_refs:
                span.set_attribute(GenAI.PROMPT_REF, ref)
            tenant = self._tenants.get(principal.tenant_id)
            llm = self._gateway.resolve(
                requested_tier=model_tier,
                tenant_tier=tenant.tier,
                routing_key=principal.user_id,
                allowed_providers=tenant.allowed_providers,
            )
            profile = llm.primary
            prompt_key = ",".join(prompt_refs) or "default"
            cacheable = cfg.cache_enabled and not history
            semantic_scope: CacheScope | None = None
            q_vec: list[float] | None = None
            if cacheable and cfg.semantic_cache_enabled and self._semantic and self._embedder and self._documents:
                generation = await self._documents.generation(principal.tenant_id)
                semantic_scope = self._scope(
                    principal, profile.model_version, f"{self.index_profile}.g{generation}.{prompt_key}"
                )
                [q_vec] = await self._embedder.embed([question])
                hit = await self._semantic.lookup(semantic_scope, q_vec, threshold=cfg.semantic_threshold)
                if hit is not None:
                    self._metrics.increment("rag.cache.semantic_hit", tags={"tenant": principal.tenant_id})
                    return RagAnswer.model_validate_json(hit).model_copy(update={"cached": True, "usage": TokenUsage()})

            visible = await self.retrieve_visible(principal, question)
            hits = await self._screen_context(principal, visible.hits)
            if not hits and cfg.citations_required:
                span.set_attribute("rag.no_context", True)
                return RagAnswer(
                    answer=NO_CONTEXT_ANSWER,
                    citations=(),
                    hits=(),
                    grounded=False,
                    reranked=visible.reranked,
                    rerank_fallback=visible.rerank_fallback,
                    acl_denied=visible.denied,
                    prompt_refs=prompt_refs,
                )

            max_out = min(cfg.max_output_tokens, profile.max_output_tokens)
            exact_scope = self._scope(principal, profile.model_version, f"{self.index_profile}.{prompt_key}")
            material = json.dumps(
                {"q": question, "chunks": [h.chunk.chunk_id for h in hits], "max_out": max_out, "tier": model_tier}
            )
            if cacheable and self._exact is not None:
                cached = await self._exact.get(exact_scope, material)
                if cached is not None:
                    self._metrics.increment("rag.cache.exact_hit", tags={"tenant": principal.tenant_id})
                    span.set_attribute(GenAI.CACHE_HIT, True)
                    return RagAnswer.model_validate_json(cached).model_copy(
                        update={"cached": True, "usage": TokenUsage()}
                    )

            canary = self._guardrails.new_canary() if self._guardrails is not None else ""
            full_system = system_prompt
            if self._guardrails is not None:
                full_system = self._guardrails.protect_system_prompt(
                    f"{system_prompt}\n\n{UNTRUSTED_DATA_POLICY}", canary
                )
            packer = ContextPacker(llm.count_tokens)
            allocation = allocate_context(
                profile.max_context_tokens,
                system_tokens=llm.count_tokens(full_system) + 4,
                reserved_output_tokens=max_out,
                retrieval_share=cfg.retrieval_share,
            )
            packed = packer.pack(
                system_prompt=full_system,
                question=model_question,
                allocation=allocation,
                history=history,
                hits=hits,
            )
            prompt_tokens = estimate_prompt_tokens(llm, packed.messages)
            reservation = await self._meter.reserve(
                principal,
                limiter_key=f"{profile.target.provider}:{profile.target.model}",
                estimated_tokens=prompt_tokens + max_out,
            )
            try:
                result = await llm.complete(
                    LLMRequest(
                        messages=packed.messages,
                        model=profile.target.model,
                        temperature=0.0,
                        max_output_tokens=max_out,
                        metadata={"tenant_id": principal.tenant_id},
                    )
                )
            except BaseException:
                await asyncio.shield(self._meter.release(reservation))
                raise
            served = llm.served or profile
            await asyncio.shield(
                self._meter.settle(
                    reservation,
                    usage=result.usage,
                    provider=served.target.provider,
                    model=served.target.model,
                    pricing=served.pricing,
                )
            )
            text, citations, invalid = extract_citations(result.text, packed.citation_map)
            if invalid:
                self._metrics.increment("rag.invalid_citations", float(invalid))
            grounded = (
                result.finish_reason is FinishReason.STOP and invalid == 0 and len(citations) >= cfg.min_citations
            )
            blocked = False
            if self._guardrails is not None:
                out = await self._guardrails.check(
                    GuardStage.OUTPUT,
                    text,
                    GuardContext(
                        tenant_id=principal.tenant_id,
                        user_id=principal.user_id,
                        stage=GuardStage.OUTPUT,
                        system_prompt=system_prompt,
                        canary=canary,
                    ),
                )
                guard_cats.update(out.categories)
                if out.blocked:
                    blocked = True
                    text, citations, grounded = BLOCKED_ANSWER, [], False
                else:
                    if out.action is GuardAction.REDACT:
                        text = out.text
                    text = self._guardrails.finalize_output(text, vault)
            span.set_attribute(GenAI.USAGE_INPUT_TOKENS, result.usage.input_tokens)
            span.set_attribute(GenAI.USAGE_OUTPUT_TOKENS, result.usage.output_tokens)
            span.set_attribute("rag.grounded", grounded)
            answer = RagAnswer(
                answer=text.strip(),
                citations=tuple(citations),
                hits=tuple(packed.citation_map[i] for i in sorted(packed.citation_map)),
                grounded=grounded,
                usage=result.usage if isinstance(result.usage, TokenUsage) else TokenUsage(),
                reranked=visible.reranked,
                rerank_fallback=visible.rerank_fallback,
                acl_denied=visible.denied,
                prompt_refs=prompt_refs,
                guardrail_categories=tuple(sorted(guard_cats)),
            )
            if cacheable and grounded and not blocked and served is profile:
                payload = answer.model_dump_json()
                if self._exact is not None:
                    await self._exact.set(exact_scope, material, payload, ttl_seconds=cfg.cache_ttl_seconds)
                if semantic_scope is not None and q_vec is not None and self._semantic is not None:
                    await self._semantic.store(semantic_scope, q_vec, payload, ttl_seconds=cfg.cache_ttl_seconds)
            return answer

    @staticmethod
    def _scope(principal: Principal, model_version: str, index_version: str) -> CacheScope:
        return CacheScope(
            tenant_id=principal.tenant_id,
            acl_hash=principal.acl_hash,
            model_version=model_version,
            temperature_policy="t0",
            index_version=index_version,
        )


def _expand_parents(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Small-to-big: swap child text for its parent window, keeping the first hit per parent."""
    out: list[RetrievalHit] = []
    seen: set[str] = set()
    for h in hits:
        pid = h.chunk.metadata.get("parent_id")
        parent = h.chunk.metadata.get("parent_text")
        if pid and parent:
            if pid in seen:
                continue
            seen.add(pid)
            h = h.model_copy(update={"chunk": h.chunk.model_copy(update={"text": parent})})
        out.append(h)
    return out
