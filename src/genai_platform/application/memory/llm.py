"""Metered, quota-checked single LLM call for memory jobs (summaries, extraction)."""

from __future__ import annotations

import asyncio

from genai_platform.application.reconciliation.settle_usage import UsageMeter
from genai_platform.application.resilience.llm_gateway import LLMGateway
from genai_platform.application.tenancy import TenantDirectory
from genai_platform.domain.models.messages import LLMRequest, Message
from genai_platform.domain.models.tenancy import Principal


class MeteredCompletion:
    def __init__(
        self, *, gateway: LLMGateway, meter: UsageMeter, tenants: TenantDirectory, model_tier: str | None = None
    ) -> None:
        self._gateway = gateway
        self._meter = meter
        self._tenants = tenants
        self._tier = model_tier

    async def __call__(self, principal: Principal, system: str, user: str, *, max_output_tokens: int = 400) -> str:
        tenant = self._tenants.get(principal.tenant_id)
        llm = self._gateway.resolve(
            requested_tier=self._tier,
            tenant_tier=tenant.tier,
            routing_key=principal.user_id,
            allowed_providers=tenant.allowed_providers,
        )
        profile = llm.primary
        messages = (Message(role="system", content=system), Message(role="user", content=user))
        estimate = llm.count_tokens(system) + llm.count_tokens(user) + max_output_tokens + 8
        reservation = await self._meter.reserve(
            principal, limiter_key=f"{profile.target.provider}:{profile.target.model}", estimated_tokens=estimate
        )
        try:
            result = await llm.complete(
                LLMRequest(
                    messages=messages,
                    model=profile.target.model,
                    temperature=0.0,
                    max_output_tokens=max_output_tokens,
                    metadata={"tenant_id": principal.tenant_id, "purpose": "memory"},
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
        return result.text
