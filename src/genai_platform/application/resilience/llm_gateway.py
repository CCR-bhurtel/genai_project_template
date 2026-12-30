"""Model gateway: routing + fallback chain over resilient per-target LLM wrappers.

Call path for one request::

    RoutedLLM (tier selection, fallback chain)
      -> ResilientLLM[(tenant_tier, provider, model)]
           bulkhead slot -> retry w/ jitter -> circuit breaker -> deadline guard -> adapter

Retries and fallbacks happen only *before the first streamed token*; once a token has been sent
to the client, a mid-stream failure is surfaced (replaying would duplicate output).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass

from genai_platform.application._aio import closing_iter
from genai_platform.application.guards.deadline import Deadline, DeadlinePolicy, guard_stream
from genai_platform.application.resilience.bulkhead import BulkheadRegistry
from genai_platform.application.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerRegistry
from genai_platform.application.resilience.retry_jitter import Retrier, RetryPolicy
from genai_platform.domain.errors import (
    AccessDenied,
    ConfigurationError,
    DeadlineExceeded,
    DomainError,
    ReadTimeout,
)
from genai_platform.domain.models.messages import LLMChunk, LLMRequest, LLMResult
from genai_platform.domain.policies.pricing import ModelPricing
from genai_platform.domain.policies.routing import ModelTarget, fallback_chain, select_tier
from genai_platform.domain.ports.clock import Clock, SystemClock
from genai_platform.domain.ports.llm import LLMPort
from genai_platform.domain.ports.telemetry import MetricsPort


@dataclass(frozen=True)
class ModelProfile:
    target: ModelTarget
    pricing: ModelPricing
    max_context_tokens: int = 128_000
    max_output_tokens: int = 4_096

    @property
    def model_version(self) -> str:
        t = self.target
        return f"{t.provider}/{t.model}@{t.version}"


class ResilientLLM:
    """One ``(tenant_tier, provider, model)`` target wrapped with all resilience controls."""

    def __init__(
        self,
        inner: LLMPort,
        profile: ModelProfile,
        *,
        breaker: CircuitBreaker,
        bulkhead_key: str,
        bulkheads: BulkheadRegistry,
        retry_policy: RetryPolicy,
        deadline_policy: DeadlinePolicy,
        clock: Clock,
        rng: random.Random | None = None,
    ) -> None:
        self._inner = inner
        self.profile = profile
        self._breaker = breaker
        self._bulkhead = bulkheads.get(bulkhead_key)
        self._retrier = Retrier(retry_policy, rng=rng)
        self._policy = deadline_policy
        self._clock = clock

    @property
    def provider(self) -> str:
        return self._inner.provider

    def count_tokens(self, text: str) -> int:
        return self._inner.count_tokens(text)

    def _prepare(self, request: LLMRequest) -> LLMRequest:
        return request.model_copy(update={"model": self.profile.target.model})

    async def complete(self, request: LLMRequest) -> LLMResult:
        req = self._prepare(request)
        deadline = Deadline(self._policy.total_seconds, clock=self._clock)

        async def attempt() -> LLMResult:
            async def guarded() -> LLMResult:
                timeout = deadline.bound(self._policy.ttft_seconds + self._policy.read_seconds)
                try:
                    return await asyncio.wait_for(self._inner.complete(req), timeout=timeout)
                except TimeoutError as exc:
                    if deadline.expired():
                        raise DeadlineExceeded("request deadline exceeded") from exc
                    raise ReadTimeout("completion read timeout") from exc

            return await self._breaker.call(guarded)

        async with self._bulkhead.slot():
            return await self._retrier.call(attempt, deadline=deadline)

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        req = self._prepare(request)
        deadline = Deadline(self._policy.total_seconds, clock=self._clock)
        attempt = 0
        previous_delay = 0.0
        async with self._bulkhead.slot():
            while True:
                self._breaker.before_call()
                emitted = False
                try:
                    async with closing_iter(guard_stream(self._inner.stream(req), self._policy, deadline)) as chunks:
                        async for chunk in chunks:
                            emitted = True
                            yield chunk
                except DomainError as exc:
                    self._breaker.on_failure(exc)
                    if emitted or not self._retrier.should_retry(exc, attempt):
                        raise
                    delay = self._retrier.compute_delay(exc, attempt, previous_delay)
                    if delay >= deadline.remaining():
                        raise
                    await asyncio.sleep(delay)
                    previous_delay = delay
                    attempt += 1
                    continue
                except BaseException:
                    self._breaker.on_cancel()  # consumer went away (GeneratorExit / cancel)
                    raise
                self._breaker.on_success()
                return


class RoutedLLM:
    """Per-request LLM handle. ``served`` records which profile actually answered."""

    def __init__(self, chain: Sequence[ResilientLLM], *, metrics: MetricsPort | None = None) -> None:
        if not chain:
            raise ConfigurationError("empty model chain")
        self._chain = list(chain)
        self.primary = chain[0].profile
        self.served: ModelProfile | None = None
        self._metrics = metrics

    def _record(self, profile: ModelProfile, outcome: str) -> None:
        """``llm.requests{provider,model,outcome}``: outcome is ``ok``, ``fallback`` (answered by a
        non-primary tier) or the error class (``CircuitOpen``, ``RateLimited``, ``ReadTimeout`` ...)."""
        if self._metrics is not None:
            t = profile.target
            self._metrics.increment("llm.requests", tags={"provider": t.provider, "model": t.model, "outcome": outcome})

    def _ok(self, profile: ModelProfile) -> None:
        self._record(profile, "ok" if profile is self.primary else "fallback")

    @property
    def provider(self) -> str:
        return self._chain[0].provider

    def count_tokens(self, text: str) -> int:
        return self._chain[0].count_tokens(text)

    async def complete(self, request: LLMRequest) -> LLMResult:
        last: DomainError | None = None
        for llm in self._chain:
            try:
                result = await llm.complete(request)
            except DomainError as exc:
                self._record(llm.profile, type(exc).__name__)
                if not exc.retryable:
                    raise
                last = exc
                continue
            self.served = llm.profile
            self._ok(llm.profile)
            return result
        assert last is not None
        raise last

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        last: DomainError | None = None
        for llm in self._chain:
            emitted = False
            try:
                async with closing_iter(llm.stream(request)) as chunks:
                    async for chunk in chunks:
                        if not emitted:
                            emitted = True
                            self.served = llm.profile
                        yield chunk
                self._ok(llm.profile)
                return
            except DomainError as exc:
                self._record(llm.profile, type(exc).__name__)
                if emitted or not exc.retryable:
                    raise
                last = exc
        assert last is not None
        raise last


@dataclass(frozen=True)
class RoutingConfig:
    default_tier: str = "standard"
    canary_tier: str | None = None
    canary_percent: int = 0
    allowed_tiers: tuple[str, ...] | None = None


class LLMGateway:
    def __init__(
        self,
        *,
        profiles: Mapping[str, ModelProfile],
        adapters: Mapping[str, LLMPort],
        fallbacks: Mapping[str, Sequence[str]],
        breakers: CircuitBreakerRegistry,
        bulkheads: BulkheadRegistry,
        retry_policy: RetryPolicy,
        deadline_policy: DeadlinePolicy,
        routing: RoutingConfig,
        clock: Clock | None = None,
        metrics: MetricsPort | None = None,
    ) -> None:
        missing = set(profiles) - set(adapters)
        if missing:
            raise ConfigurationError(f"no LLM adapter for tiers {sorted(missing)}")
        self._profiles = dict(profiles)
        self._adapters = dict(adapters)
        self._fallbacks = {k: list(v) for k, v in fallbacks.items()}
        self.breakers = breakers
        self._bulkheads = bulkheads
        self._retry = retry_policy
        self._deadlines = deadline_policy
        self._routing = routing
        self._clock = clock or SystemClock()
        self._metrics = metrics
        self._cache: dict[tuple[str, str], ResilientLLM] = {}

    def profile(self, tier: str) -> ModelProfile:
        try:
            return self._profiles[tier]
        except KeyError as exc:
            raise ConfigurationError(f"unknown model tier {tier!r}") from exc

    def _resilient(self, tier: str, tenant_tier: str) -> ResilientLLM:
        key = (tier, tenant_tier)
        llm = self._cache.get(key)
        if llm is None:
            profile = self.profile(tier)
            t = profile.target
            llm = ResilientLLM(
                self._adapters[tier],
                profile,
                breaker=self.breakers.get(tenant_tier, t.provider, t.model),
                bulkhead_key=f"{tenant_tier}:{t.provider}:{t.model}",
                bulkheads=self._bulkheads,
                retry_policy=self._retry,
                deadline_policy=self._deadlines,
                clock=self._clock,
            )
            self._cache[key] = llm
        return llm

    def resolve(
        self,
        *,
        requested_tier: str | None,
        tenant_tier: str,
        routing_key: str,
        allowed_providers: tuple[str, ...] | None = None,
    ) -> RoutedLLM:
        """``allowed_providers`` (tenant data-processing allowlist) removes every tier whose
        provider is not allowed, *including fallbacks*: a vendor outage must never route a
        tenant's data to a provider it has not approved."""
        r = self._routing
        tier = select_tier(
            requested_tier,
            tenant_tier if tenant_tier in self._profiles else r.default_tier,
            routing_key=routing_key,
            canary_tier=r.canary_tier,
            canary_percent=r.canary_percent,
            allowed_tiers=r.allowed_tiers,
        )
        chain = [t for t in fallback_chain(tier, self._fallbacks) if t in self._profiles]
        if allowed_providers is not None:
            chain = [t for t in chain if self._profiles[t].target.provider in allowed_providers]
            if not chain:
                raise AccessDenied(f"no model tier allowed for this tenant (providers {sorted(allowed_providers)})")
        return RoutedLLM([self._resilient(t, tenant_tier) for t in chain], metrics=self._metrics)
