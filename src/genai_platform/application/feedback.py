"""Feedback capture (optional): provenance of served responses + user ratings and corrections.

Responses are recorded *without content* (ids, model, prompt versions), so feedback can be tied
to the exact prompt/model that produced an answer without the store becoming a transcript archive.
Free-text comments/corrections are PII-redacted before storage. ``export_eval_cases`` turns
negative feedback with corrections into eval-dataset rows (closing the loop into CI).
"""

from __future__ import annotations

import builtins
import uuid
from datetime import datetime
from typing import Any, Literal

from genai_platform.application.security.guardrails import GuardrailService, apply_redactions
from genai_platform.domain.errors import AccessDenied, ConfigurationError, NotFound
from genai_platform.domain.models.feedback import Feedback, ResponseKind, ResponseRecord
from genai_platform.domain.models.security import GuardContext, GuardStage
from genai_platform.domain.models.tenancy import Principal
from genai_platform.domain.ports.clock import Clock
from genai_platform.domain.ports.feedback import FeedbackStorePort
from genai_platform.domain.ports.telemetry import MetricsPort


class FeedbackService:
    def __init__(
        self,
        *,
        store: FeedbackStorePort,
        clock: Clock,
        metrics: MetricsPort,
        guardrails: GuardrailService | None = None,
        enabled: bool = True,
        record_responses: bool = True,
        reviewer_roles: frozenset[str] = frozenset({"admin", "reviewer"}),
    ) -> None:
        self._store = store
        self._clock = clock
        self._metrics = metrics
        self._guardrails = guardrails
        self.enabled = enabled
        self._record = record_responses
        self._reviewers = reviewer_roles

    async def record_response(
        self,
        principal: Principal,
        *,
        kind: ResponseKind,
        model: str = "",
        prompt_refs: tuple[str, ...] = (),
        response_id: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        rid = response_id or uuid.uuid4().hex
        if self.enabled and self._record:
            await self._store.record_response(
                ResponseRecord(
                    response_id=rid,
                    tenant_id=principal.tenant_id,
                    user_id=principal.user_id,
                    kind=kind,
                    model=model,
                    prompt_refs=prompt_refs,
                    created_at=self._clock.now(),
                    metadata=metadata or {},
                )
            )
        return rid

    async def _redact(self, principal: Principal, text: str) -> str:
        if not text or self._guardrails is None:
            return text
        ctx = GuardContext(tenant_id=principal.tenant_id, user_id=principal.user_id, stage=GuardStage.INPUT)
        result = await self._guardrails.check(GuardStage.INPUT, text, ctx)
        spans = [f for f in result.findings if f.family in ("pii", "secret") and f.start is not None]
        return apply_redactions(text, spans) if spans else text

    async def submit(
        self,
        principal: Principal,
        *,
        response_id: str,
        thumbs: Literal["up", "down"] | None = None,
        stars: int | None = None,
        labels: tuple[str, ...] = (),
        comment: str = "",
        correction: str = "",
    ) -> Feedback:
        if not self.enabled:
            raise ConfigurationError("feedback capture is disabled")
        record = await self._store.get_response(principal.tenant_id, response_id)
        if record is None and self._record:
            raise NotFound("unknown response_id")
        if record is not None and record.user_id != principal.user_id and principal.roles.isdisjoint(self._reviewers):
            raise AccessDenied("feedback can only be given on your own responses")
        fb = Feedback(
            feedback_id=uuid.uuid4().hex,
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            response_id=response_id,
            kind=record.kind if record else None,
            thumbs=thumbs,
            stars=stars,
            labels=labels,
            comment=await self._redact(principal, comment),
            correction=await self._redact(principal, correction),
            prompt_refs=record.prompt_refs if record else (),
            model=record.model if record else "",
            created_at=self._clock.now(),
        )
        await self._store.submit(fb)
        self._metrics.increment(
            "feedback.submitted",
            tags={"tenant": principal.tenant_id, "negative": str(fb.negative).lower(), "kind": fb.kind or "unknown"},
        )
        return fb

    async def list(
        self, principal: Principal, *, since: datetime | None = None, mine: bool = False, limit: int = 500
    ) -> list[Feedback]:
        if not mine and principal.roles.isdisjoint(self._reviewers):
            raise AccessDenied("reviewer role required")
        return await self._store.list(
            principal.tenant_id, since=since, user_id=principal.user_id if mine else None, limit=limit
        )

    async def export_eval_cases(
        self, principal: Principal, *, since: datetime | None = None
    ) -> builtins.list[dict[str, Any]]:
        """Negative feedback with a correction -> candidate golden rows for human curation."""
        rows = []
        for fb in await self.list(principal, since=since):
            if fb.negative and fb.correction:
                rows.append(
                    {
                        "case_id": f"fb-{fb.feedback_id[:12]}",
                        "source": "feedback",
                        "response_id": fb.response_id,
                        "prompt_refs": list(fb.prompt_refs),
                        "model": fb.model,
                        "labels": list(fb.labels),
                        "ground_truth": fb.correction,
                        "comment": fb.comment,
                    }
                )
        return rows
