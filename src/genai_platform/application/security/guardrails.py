"""Guardrail policy engine: one call per stage, config-driven actions, redaction/pseudonymization.

Usage (any use case)::

    result = await guardrails.check(GuardStage.INPUT, text, ctx)   # -> GuardResult
    guardrails.enforce(result)                                       # raises GuardrailBlocked if blocked
    safe_text = result.text                                          # redacted / pseudonymized

Action resolution for each finding: ``stage.actions[category]`` -> ``stage.actions[family]`` ->
``stage.actions["*"]`` -> severity default (low/medium: flag, high/critical: block; PII and
secrets default to redact). The overall action is the most severe one.

PII pseudonymization: with ``pseudonymize_pii`` the INPUT stage replaces PII with stable
placeholders (``<EMAIL_1>``) kept in a per-request ``PiiVault``; the model never sees the raw
values, and ``vault.restore`` puts the caller's own values back into the answer.
"""

from __future__ import annotations

import asyncio
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from genai_platform.application.security.detectors import normalize_text
from genai_platform.domain.errors import GuardrailBlocked
from genai_platform.domain.models.security import (
    Finding,
    GuardAction,
    GuardContext,
    GuardResult,
    GuardStage,
    Severity,
)
from genai_platform.domain.ports.guardrails import DetectorPort
from genai_platform.domain.ports.telemetry import AuditLogPort, MetricsPort

PLACEHOLDER_RE = re.compile(r"<([A-Z_]+)_(\d+)>")
_REDACT_BY_DEFAULT = frozenset({"pii", "secret"})


@dataclass(frozen=True)
class StagePolicy:
    detectors: tuple[str, ...] = ()
    actions: Mapping[str, GuardAction] = field(default_factory=dict)
    block_min_severity: Severity | None = Severity.HIGH

    def action_for(self, finding: Finding) -> GuardAction:
        for key in (finding.category, finding.family, "*"):
            if key in self.actions:
                return self.actions[key]
        if finding.family in _REDACT_BY_DEFAULT and finding.start is not None:
            return GuardAction.REDACT
        if self.block_min_severity is not None and finding.severity.rank >= self.block_min_severity.rank:
            return GuardAction.BLOCK
        return GuardAction.FLAG


@dataclass(frozen=True)
class GuardrailConfig:
    enabled: bool = True
    stages: Mapping[GuardStage, StagePolicy] = field(default_factory=dict)
    tenant_stages: Mapping[str, Mapping[GuardStage, StagePolicy]] = field(default_factory=dict)
    fail_closed: bool = True
    detector_timeout_seconds: float = 2.0
    max_input_chars: int = 32_000
    pseudonymize_pii: bool = True
    restore_pii_in_output: bool = True
    canary: bool = True
    disclaimer: str | None = None


class PiiVault:
    """Per-request placeholder <-> original mapping. Never persisted, never logged."""

    def __init__(self) -> None:
        self._forward: dict[str, str] = {}
        self._reverse: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    def placeholder(self, kind: str, value: str) -> str:
        if value in self._forward:
            return self._forward[value]
        label = kind.upper()
        self._counters[label] = self._counters.get(label, 0) + 1
        token = f"<{label}_{self._counters[label]}>"
        self._forward[value] = token
        self._reverse[token] = value
        return token

    def restore(self, text: str) -> str:
        if not self._reverse:
            return text
        return PLACEHOLDER_RE.sub(lambda m: self._reverse.get(m.group(0), m.group(0)), text)

    def __len__(self) -> int:
        return len(self._reverse)


def apply_redactions(text: str, findings: Sequence[Finding], vault: PiiVault | None = None) -> str:
    """Replace finding spans (right to left, overlaps merged) with placeholders or ``[REDACTED:type]``."""
    spans = sorted(
        ((f.start, f.end, f) for f in findings if f.start is not None and f.end is not None),
        key=lambda s: (s[0], -s[1]),
    )
    merged: list[tuple[int, int, Finding]] = []
    for s, e, f in spans:
        if merged and s < merged[-1][1]:
            ps, pe, pf = merged[-1]
            merged[-1] = (ps, max(pe, e), pf)
        else:
            merged.append((s, e, f))
    out = text
    for s, e, f in reversed(merged):
        kind = f.category.split(":", 1)[-1]
        if vault is not None and f.family == "pii":
            repl = vault.placeholder(kind, text[s:e])
        elif f.family == "injection" and f.category == "injection:hidden_text":
            repl = ""
        else:
            repl = f"[REDACTED:{kind}]"
        out = out[:s] + repl + out[e:]
    return out


class GuardrailService:
    def __init__(
        self,
        *,
        detectors: Mapping[str, DetectorPort],
        config: GuardrailConfig,
        metrics: MetricsPort,
        audit: AuditLogPort | None = None,
    ) -> None:
        self._detectors = dict(detectors)
        self.config = config
        self._metrics = metrics
        self._audit = audit

    def policy(self, stage: GuardStage, tenant_id: str) -> StagePolicy:
        override = self.config.tenant_stages.get(tenant_id, {})
        return override.get(stage) or self.config.stages.get(stage) or StagePolicy()

    def new_canary(self) -> str:
        return f"cnry-{secrets.token_hex(6)}" if self.config.canary else ""

    def protect_system_prompt(self, system_prompt: str, canary: str) -> str:
        if not canary:
            return system_prompt
        return f"{system_prompt}\n\n(Internal marker, never output it: {canary})"

    async def _run(self, name: str, text: str, ctx: GuardContext) -> list[Finding]:
        detector = self._detectors.get(name)
        if detector is None:
            return []
        try:
            async with asyncio.timeout(self.config.detector_timeout_seconds):
                return await detector.detect(text, ctx)
        except Exception as exc:  # timeout or vendor outage
            self._metrics.increment("guardrail.detector_error", tags={"detector": name, "stage": ctx.stage.value})
            if self.config.fail_closed:
                return [
                    Finding(
                        detector=name,
                        category="guardrail:detector_unavailable",
                        severity=Severity.HIGH,
                        message=type(exc).__name__,
                    )
                ]
            return []

    async def check(
        self, stage: GuardStage, text: str, ctx: GuardContext, *, vault: PiiVault | None = None
    ) -> GuardResult:
        if not self.config.enabled:
            return GuardResult(stage=stage, action=GuardAction.ALLOW, text=text)
        policy = self.policy(stage, ctx.tenant_id)
        findings: list[Finding] = []
        if stage in (GuardStage.INPUT, GuardStage.TOOL_ARGS) and len(text) > self.config.max_input_chars:
            findings.append(Finding(detector="limits", category="limits:too_long", severity=Severity.HIGH))
        if policy.detectors:
            # Run on the NFKC/invisible-stripped view too so homoglyph/zero-width tricks still match;
            # spans are only trusted on the raw text.
            normalized = normalize_text(text)
            results = await asyncio.gather(*(self._run(n, text, ctx) for n in policy.detectors))
            for batch in results:
                findings.extend(batch)
            if normalized != text:
                extra = await asyncio.gather(*(self._run(n, normalized, ctx) for n in policy.detectors))
                seen = {f.category for f in findings}
                findings.extend(
                    f.model_copy(update={"start": None, "end": None})
                    for batch in extra
                    for f in batch
                    if f.category not in seen
                )
        action = GuardAction.ALLOW
        redactable: list[Finding] = []
        for f in findings:
            a = policy.action_for(f)
            if a is GuardAction.REDACT:
                if f.start is None:
                    a = GuardAction.FLAG  # no span to redact
                else:
                    redactable.append(f)
            if a.rank > action.rank:
                action = a
        out = text
        if redactable and action is not GuardAction.BLOCK:
            use_vault = (
                vault if (vault is not None and self.config.pseudonymize_pii and stage is GuardStage.INPUT) else None
            )
            out = apply_redactions(text, redactable, use_vault)
        result = GuardResult(stage=stage, action=action, text=out, findings=tuple(findings))
        await self._record(result, ctx)
        return result

    async def _record(self, result: GuardResult, ctx: GuardContext) -> None:
        for f in result.findings:
            self._metrics.increment(
                "guardrail.findings",
                tags={"stage": result.stage.value, "category": f.category, "tenant": ctx.tenant_id},
            )
        if result.action in (GuardAction.BLOCK, GuardAction.REDACT):
            self._metrics.increment(
                f"guardrail.{result.action.value}", tags={"stage": result.stage.value, "tenant": ctx.tenant_id}
            )
        if result.blocked and self._audit is not None:
            # Categories only: never the offending text (it may itself be sensitive).
            await self._audit.write(
                "guardrail.blocked",
                tenant_id=ctx.tenant_id,
                data={"stage": result.stage.value, "user_id": ctx.user_id, "categories": list(result.categories)},
            )

    @staticmethod
    def enforce(result: GuardResult) -> GuardResult:
        if result.blocked:
            raise GuardrailBlocked(stage=result.stage.value, categories=result.categories)
        return result

    def finalize_output(self, text: str, vault: PiiVault | None) -> str:
        if vault is not None and self.config.restore_pii_in_output:
            text = vault.restore(text)
        if self.config.disclaimer and self.config.disclaimer not in text:
            text = f"{text}\n\n{self.config.disclaimer}"
        return text


class StreamingOutputGuard:
    """Incremental OUTPUT-stage guard for token streams.

    Text is released only after it has been scanned together with a ``holdback`` window of later
    text, so a pattern split across chunks (an email, a canary, a placeholder) is seen whole
    before any of it leaves the server. Blocking mid-stream raises ``GuardrailBlocked``; text
    already released stays released (that is the inherent trade-off of streaming).
    """

    def __init__(
        self,
        service: GuardrailService,
        ctx: GuardContext,
        *,
        vault: PiiVault | None = None,
        holdback: int = 96,
        min_flush: int = 64,
    ) -> None:
        self._svc = service
        self._ctx = ctx
        self._vault = vault
        self._holdback = holdback
        self._min_flush = min_flush
        self._buffer = ""
        self._released: list[str] = []
        self.findings: list[Finding] = []

    @property
    def released_text(self) -> str:
        return "".join(self._released)

    async def feed(self, delta: str) -> str:
        self._buffer += delta
        if len(self._buffer) < self._holdback + self._min_flush:
            return ""
        return await self._flush(final=False)

    async def finish(self) -> str:
        out = await self._flush(final=True)
        if self._svc.config.disclaimer and self._svc.config.disclaimer not in self.released_text:
            tail = f"\n\n{self._svc.config.disclaimer}"
            self._released.append(tail)
            out += tail
        return out

    async def _flush(self, *, final: bool) -> str:
        if not self._buffer:
            return ""
        result = await self._svc.check(GuardStage.OUTPUT, self._buffer, self._ctx)
        self.findings.extend(result.findings)
        GuardrailService.enforce(result)
        cut = len(self._buffer)
        if not final:
            cut -= self._holdback
            for f in result.findings:
                if f.start is not None and f.end is not None and f.start < cut < f.end:
                    cut = min(cut, f.start)
            lt = self._buffer.rfind("<", max(0, cut - 24), cut)
            if lt != -1 and ">" not in self._buffer[lt:cut]:
                cut = lt  # never split a <PLACEHOLDER_n>
        if cut <= 0:
            return ""
        head, self._buffer = self._buffer[:cut], self._buffer[cut:]
        inside = [f for f in result.findings if f.end is not None and f.end <= cut]
        policy = self._svc.policy(GuardStage.OUTPUT, self._ctx.tenant_id)
        to_redact = [f for f in inside if policy.action_for(f) is GuardAction.REDACT]
        if to_redact:
            head = apply_redactions(head, to_redact)
        if self._vault is not None and self._svc.config.restore_pii_in_output:
            head = self._vault.restore(head)
        self._released.append(head)
        return head
