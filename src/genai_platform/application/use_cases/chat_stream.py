"""Streaming chat with exact billing under client disconnects.

Guarantees:

* Exactly one settlement per reservation, even when the client disconnects mid-stream: the
  ``finally`` block runs on ``GeneratorExit``/``CancelledError`` and settlement is shielded
  from further cancellation.
* Partial usage = prompt tokens + tokenizer count of the text actually generated so far
  (providers do not send a usage block for aborted streams).
* Incomplete responses (disconnect, error, ``length`` truncation) are never cached.
* Only responses from the *primary* model are cached under the primary's ``model_version``;
  a fallback model's answer must not be served from the primary's cache partition.
* The cache partition includes the system-prompt version, so promoting a prompt invalidates it.
* Guardrails: INPUT on user messages (PII pseudonymized before the model sees it), OUTPUT on the
  stream through a hold-back window; a block mid-stream ends with ``content_filter``, settles the
  tokens actually generated and is never cached.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from genai_platform.application._aio import closing_iter
from genai_platform.application.memory.manager import MemoryManager
from genai_platform.application.prompts.registry import PromptRegistry
from genai_platform.application.reconciliation.settle_usage import UsageMeter
from genai_platform.application.resilience.llm_gateway import LLMGateway, ModelProfile, RoutedLLM
from genai_platform.application.security.guardrails import GuardrailService, PiiVault, StreamingOutputGuard
from genai_platform.application.tenancy import TenantDirectory
from genai_platform.domain.errors import ContextWindowExceeded, DomainError, GuardrailBlocked
from genai_platform.domain.models.budgets import canonical_json
from genai_platform.domain.models.leases import Reservation
from genai_platform.domain.models.messages import (
    ChatRequest,
    ChatResponse,
    FinishReason,
    LLMRequest,
    Message,
    StreamEvent,
    StreamEventKind,
    TokenUsage,
)
from genai_platform.domain.models.security import GuardContext, GuardStage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.cache import CacheScope, ExactCachePort, is_cacheable, temperature_policy
from genai_platform.domain.ports.telemetry import AttrValue, GenAI, MetricsPort, SpanPort, TracerPort

MESSAGE_OVERHEAD_TOKENS = 4


@dataclass(frozen=True)
class ChatConfig:
    exact_cache_ttl_seconds: int = 3600
    cacheable_temperature_max: float = 0.0
    system_prompt_name: str | None = None
    allow_client_system_messages: bool = True
    memory_enabled: bool = False  # inject memory context + learn from turns (needs session_id)
    memory_timeout_seconds: float = 2.0


@dataclass
class _StreamState:
    parts: list[str] = field(default_factory=list)
    provider_usage: TokenUsage | None = None
    finish: FinishReason | None = None
    completed: bool = False
    errored: bool = False
    filtered: bool = False
    generated: list[str] = field(default_factory=list)  # raw model output (billing), incl. held-back text
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0


def estimate_prompt_tokens(llm: RoutedLLM, messages: tuple[Message, ...]) -> int:
    return sum(llm.count_tokens(m.content) + MESSAGE_OVERHEAD_TOKENS for m in messages)


class ChatService:
    def __init__(
        self,
        *,
        gateway: LLMGateway,
        meter: UsageMeter,
        cache: ExactCachePort,
        tenants: TenantDirectory,
        tracer: TracerPort,
        metrics: MetricsPort,
        config: ChatConfig | None = None,
        prompts: PromptRegistry | None = None,
        guardrails: GuardrailService | None = None,
        memory: MemoryManager | None = None,
    ) -> None:
        self._memory = memory
        self._prompts = prompts
        self._guardrails = guardrails
        self._gateway = gateway
        self._meter = meter
        self._cache = cache
        self._tenants = tenants
        self._tracer = tracer
        self._metrics = metrics
        self._config = config or ChatConfig()

    # -- public API -------------------------------------------------------------------------

    async def stream(self, principal: Principal, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Event stream for SSE. Domain errors become a terminal ``error`` event."""
        try:
            # aclosing: when the consumer stops early, close _run *now* so its finally settles usage
            async with closing_iter(self._run(principal, request)) as events:
                async for event in events:
                    yield event
        except DomainError as exc:
            yield StreamEvent(
                kind=StreamEventKind.ERROR,
                data={"code": exc.code, "retryable": exc.retryable, "message": str(exc)},
            )

    async def complete(self, principal: Principal, request: ChatRequest) -> ChatResponse:
        parts: list[str] = []
        usage = TokenUsage()
        finish = FinishReason.STOP
        model = ""
        cached = False
        prompt_refs: tuple[str, ...] = ()
        async with closing_iter(self._run(principal, request)) as events:
            async for ev in events:
                if ev.kind is StreamEventKind.DELTA:
                    parts.append(str(ev.data.get("text", "")))
                elif ev.kind is StreamEventKind.USAGE:
                    usage = TokenUsage(
                        input_tokens=int(ev.data["input_tokens"]), output_tokens=int(ev.data["output_tokens"])
                    )
                elif ev.kind is StreamEventKind.DONE:
                    finish = FinishReason(ev.data["finish_reason"])
                    model = str(ev.data.get("model", ""))
                    cached = bool(ev.data.get("cached", False))
                    prompt_refs = tuple(ev.data.get("prompt_refs", ()))
        return ChatResponse(
            text="".join(parts), usage=usage, model=model, finish_reason=finish, cached=cached, prompt_refs=prompt_refs
        )

    async def _prepare(
        self, principal: Principal, request: ChatRequest, vault: PiiVault
    ) -> tuple[tuple[Message, ...], tuple[str, ...], str, str]:
        """Policy + guardrails + versioned system prompt. Returns (messages, refs, system, canary)."""
        cfg = self._config
        if not cfg.allow_client_system_messages and any(m.role in ("system", "tool") for m in request.messages):
            raise GuardrailBlocked(stage="input", categories=("policy:client_system_message",))
        messages = list(request.messages)
        if self._guardrails is not None:
            for i, m in enumerate(messages):
                if m.role != "user":
                    continue
                checked = await self._guardrails.check(
                    GuardStage.INPUT,
                    m.content,
                    GuardContext(tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.INPUT),
                    vault=vault,
                )
                GuardrailService.enforce(checked)
                if checked.text != m.content:
                    messages[i] = m.model_copy(update={"content": checked.text})
        refs: tuple[str, ...] = ()
        system = ""
        canary = ""
        if self._prompts is not None and cfg.system_prompt_name:
            rendered = await self._prompts.render(
                cfg.system_prompt_name,
                tenant_id=principal.tenant_id,
                routing_key=request.session_id or principal.user_id,
            )
            refs = (rendered.ref,)
            system = rendered.text
            content = system
            if self._guardrails is not None:
                canary = self._guardrails.new_canary()
                content = self._guardrails.protect_system_prompt(system, canary)
            messages.insert(0, Message(role="system", content=content))
        if self._memory_on(request):
            assert self._memory is not None
            question = next((m.content for m in reversed(messages) if m.role == "user"), None)
            try:
                async with asyncio.timeout(cfg.memory_timeout_seconds):
                    mem = await self._memory.context_for(principal, query=question, session_id=request.session_id)
                if not mem.empty:
                    at = 1 if messages and messages[0].role == "system" else 0
                    messages.insert(at, Message(role="system", content=mem.render()))
            except Exception:  # memory is an enhancement: never fail the request because of it
                self._metrics.increment("memory.context_error")
        return tuple(messages), refs, system, canary

    def _memory_on(self, request: ChatRequest) -> bool:
        return bool(self._config.memory_enabled and self._memory is not None and request.session_id)

    async def _learn(self, principal: Principal, request: ChatRequest, answer: str) -> None:
        assert self._memory is not None
        question = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        try:
            async with asyncio.timeout(self._config.memory_timeout_seconds):
                await self._memory.observe_turn(
                    principal, session_id=request.session_id, user_message=question, assistant_message=answer
                )
        except Exception:
            self._metrics.increment("memory.observe_error")

    # -- core -------------------------------------------------------------------------------

    async def _run(self, principal: Principal, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        tenant = self._tenants.get(principal.tenant_id)
        llm = self._gateway.resolve(
            requested_tier=request.model_tier,
            tenant_tier=tenant.tier,
            routing_key=request.session_id or principal.user_id,
            allowed_providers=tenant.allowed_providers,
        )
        profile = llm.primary
        vault = PiiVault()
        llm_messages, prompt_refs, system_text, canary = await self._prepare(principal, request, vault)
        scope = CacheScope(
            tenant_id=principal.tenant_id,
            acl_hash=principal.acl_hash,
            model_version=profile.model_version,
            temperature_policy=temperature_policy(
                request.temperature, cacheable_max=self._config.cacheable_temperature_max
            ),
            index_version=",".join(prompt_refs) or "-",
        )
        max_out = min(request.max_output_tokens, profile.max_output_tokens)
        material = canonical_json(
            {"messages": [m.model_dump(mode="json") for m in request.messages], "max_output_tokens": max_out}
        )

        if is_cacheable(scope):
            hit = await self._cache.get(scope, material)
            if hit is not None:
                self._metrics.increment("cache.exact.hit", tags={"tenant": principal.tenant_id})
                yield StreamEvent(kind=StreamEventKind.DELTA, data={"text": hit})
                yield StreamEvent(
                    kind=StreamEventKind.USAGE, data={"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
                )
                yield StreamEvent(
                    kind=StreamEventKind.DONE,
                    data={
                        "finish_reason": "stop",
                        "model": profile.model_version,
                        "cached": True,
                        "prompt_refs": list(prompt_refs),
                    },
                )
                return
            self._metrics.increment("cache.exact.miss", tags={"tenant": principal.tenant_id})

        prompt_tokens = estimate_prompt_tokens(llm, llm_messages)
        if prompt_tokens + max_out > profile.max_context_tokens:
            raise ContextWindowExceeded(
                f"{prompt_tokens} prompt + {max_out} output tokens exceed {profile.max_context_tokens}"
            )
        reservation = await self._meter.reserve(
            principal,
            limiter_key=f"{profile.target.provider}:{profile.target.model}",
            estimated_tokens=prompt_tokens + max_out,
        )
        llm_request = LLMRequest(
            messages=llm_messages,
            model=profile.target.model,
            temperature=request.temperature,
            max_output_tokens=max_out,
            metadata={"tenant_id": principal.tenant_id},
        )
        state = _StreamState()
        out_guard = (
            StreamingOutputGuard(
                self._guardrails,
                GuardContext(
                    tenant_id=principal.tenant_id,
                    user_id=principal.user_id,
                    stage=GuardStage.OUTPUT,
                    system_prompt=system_text,
                    canary=canary,
                ),
                vault=vault,
            )
            if self._guardrails is not None
            and self._guardrails.config.enabled
            and (
                self._guardrails.policy(GuardStage.OUTPUT, principal.tenant_id).detectors
                or (vault is not None and len(vault))
            )
            else None
        )
        attrs: dict[str, AttrValue] = {
            GenAI.OPERATION_NAME: "chat",
            GenAI.PROVIDER_NAME: profile.target.provider,
            GenAI.REQUEST_MODEL: profile.target.model,
            GenAI.REQUEST_TEMPERATURE: request.temperature,
            GenAI.REQUEST_MAX_TOKENS: max_out,
            GenAI.TENANT_ID: principal.tenant_id,
        }
        with self._tracer.span("chat", attrs) as span:
            try:
                async with closing_iter(llm.stream(llm_request)) as chunks:
                    async for chunk in chunks:
                        if chunk.delta:
                            state.generated.append(chunk.delta)
                            safe = chunk.delta if out_guard is None else await out_guard.feed(chunk.delta)
                            if safe:
                                state.parts.append(safe)
                                yield StreamEvent(kind=StreamEventKind.DELTA, data={"text": safe})
                        if chunk.usage is not None:
                            state.provider_usage = chunk.usage
                        if chunk.finish_reason is not None:
                            state.finish = chunk.finish_reason
                if out_guard is not None:
                    tail = await out_guard.finish()
                    if tail:
                        state.parts.append(tail)
                        yield StreamEvent(kind=StreamEventKind.DELTA, data={"text": tail})
                state.completed = True
            except GuardrailBlocked as exc:
                state.filtered = True
                span.record_exception(exc)
                raise
            except DomainError as exc:
                state.errored = True
                span.record_exception(exc)
                raise
            finally:
                # Runs on success, error, GeneratorExit (aclose) and CancelledError (disconnect).
                await asyncio.shield(
                    self._finalize(principal, llm, reservation, scope, material, prompt_tokens, state, span)
                )
        yield StreamEvent(
            kind=StreamEventKind.USAGE,
            data={
                "input_tokens": state.usage.input_tokens,
                "output_tokens": state.usage.output_tokens,
                "cost_usd": state.cost_usd,
            },
        )
        served = llm.served or profile
        if state.completed and self._memory_on(request):
            await self._learn(principal, request, "".join(state.parts))
        yield StreamEvent(
            kind=StreamEventKind.DONE,
            data={
                "finish_reason": (state.finish or FinishReason.STOP).value,
                "model": served.model_version,
                "cached": False,
                "prompt_refs": list(prompt_refs),
            },
        )

    async def _finalize(
        self,
        principal: Principal,
        llm: RoutedLLM,
        reservation: Reservation,
        scope: CacheScope,
        material: str,
        prompt_tokens: int,
        state: _StreamState,
        span: SpanPort,
    ) -> None:
        served: ModelProfile = llm.served or llm.primary
        text = "".join(state.parts)
        generated = "".join(state.generated)
        if state.filtered:
            state.finish = FinishReason.CONTENT_FILTER
        elif state.completed:
            state.finish = state.finish or FinishReason.STOP
        elif state.errored:
            state.finish = FinishReason.ERROR
        else:
            state.finish = FinishReason.CLIENT_DISCONNECT
        partial = not state.completed
        if state.provider_usage is not None and (state.completed or state.filtered):
            state.usage = state.provider_usage
        else:
            state.usage = TokenUsage(
                input_tokens=prompt_tokens, output_tokens=llm.count_tokens(generated) if generated else 0
            )
        try:
            if state.errored and not generated:
                await self._meter.release(reservation)  # failed before any output: refund all
            else:
                entry = await self._meter.settle(
                    reservation,
                    usage=state.usage,
                    provider=served.target.provider,
                    model=served.target.model,
                    pricing=served.pricing,
                    partial=partial,
                )
                state.cost_usd = entry.cost_usd if entry else 0.0
        except Exception as exc:  # never mask the stream outcome; the reaper will recover
            self._metrics.increment("usage.settlement_failed", tags={"tenant": principal.tenant_id})
            span.record_exception(exc)

        if (
            state.completed
            and state.finish is FinishReason.STOP
            and is_cacheable(scope)
            and served is llm.primary
            and text
        ):
            await self._cache.set(scope, material, text, ttl_seconds=self._config.exact_cache_ttl_seconds)
        if state.finish is FinishReason.CLIENT_DISCONNECT:
            self._metrics.increment("chat.client_disconnect", tags={"tenant": principal.tenant_id})
        span.set_attribute(GenAI.RESPONSE_MODEL, served.target.model)
        span.set_attribute(GenAI.USAGE_INPUT_TOKENS, state.usage.input_tokens)
        span.set_attribute(GenAI.USAGE_OUTPUT_TOKENS, state.usage.output_tokens)
        span.set_attribute(GenAI.RESPONSE_FINISH_REASONS, state.finish.value)
        span.set_attribute(GenAI.COST_USD, state.cost_usd)
