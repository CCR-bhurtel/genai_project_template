"""Builds the guardrail service from ``configs/guardrails.yaml``.

Per stage you pick detectors and (optionally) per-category actions; everything else falls back
to: PII/secrets -> redact, severity >= ``block_min_severity`` -> block, otherwise flag. Tenants
can override any stage (``guardrails.tenants.<id>.<stage>``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from genai_platform.application.security.detectors import (
    BlocklistDetector,
    EmbeddingScopeDetector,
    ExfiltrationDetector,
    InvisibleTextDetector,
    LeakageDetector,
    PiiDetector,
    PromptInjectionDetector,
    SecretsDetector,
    StyleDetector,
    TopicScopeDetector,
)
from genai_platform.application.security.guardrails import GuardrailConfig, GuardrailService, StagePolicy
from genai_platform.bootstrap.settings import GuardStageName, Settings, StagePolicySettings
from genai_platform.domain.errors import ConfigurationError
from genai_platform.domain.models.security import GuardAction, GuardStage, Severity
from genai_platform.domain.ports.guardrails import DetectorPort
from genai_platform.domain.ports.llm import EmbeddingPort
from genai_platform.domain.ports.telemetry import AuditLogPort, MetricsPort

# Sensible defaults when a stage is not configured at all.
DEFAULT_STAGES: dict[GuardStageName, StagePolicySettings] = {
    "input": StagePolicySettings(
        detectors=[
            "pii",
            "secrets",
            "prompt_injection",
            "invisible_text",
            "blocklist",
            "topic_scope",
            "embedding_scope",
        ]
    ),
    "context": StagePolicySettings(
        detectors=["prompt_injection", "invisible_text", "exfiltration"],
        actions={"injection": "block", "exfil": "redact"},
    ),
    "tool_args": StagePolicySettings(detectors=["pii", "secrets", "exfiltration"]),
    "tool_result": StagePolicySettings(
        detectors=["prompt_injection", "invisible_text", "secrets"], actions={"injection": "block"}
    ),
    "output": StagePolicySettings(
        detectors=["secrets", "leakage", "exfiltration", "blocklist", "style"],
        actions={"style": "flag", "pii": "flag"},
    ),
    "ingest": StagePolicySettings(detectors=["prompt_injection", "invisible_text", "pii", "secrets"]),
}


def _stage(policy: StagePolicySettings) -> StagePolicy:
    return StagePolicy(
        detectors=tuple(policy.detectors),
        actions={k: GuardAction(v) for k, v in policy.actions.items()},
        block_min_severity=Severity(policy.block_min_severity) if policy.block_min_severity else None,
    )


def build_detectors(settings: Settings, embedder: EmbeddingPort | None) -> dict[str, DetectorPort]:
    d = settings.guardrails.detectors
    detectors: list[Any] = [
        PiiDetector(types=d.pii_types, custom=d.pii_custom),
        SecretsDetector(),
        PromptInjectionDetector(threshold=d.injection_threshold, extra_rules=d.injection_extra_rules),
        InvisibleTextDetector(),
        ExfiltrationDetector(allowed_domains=d.exfiltration_allowed_domains),
        BlocklistDetector(d.blocklist) if d.blocklist is not None else BlocklistDetector(),
        LeakageDetector(ngram=d.leakage_ngram),
        StyleDetector(
            banned_phrases=d.style_banned_phrases,
            max_chars=d.style_max_chars,
            max_exclamations=d.style_max_exclamations,
            max_upper_ratio=d.style_max_upper_ratio,
        ),
    ]
    if d.topics_allowed or d.topics_denied:
        detectors.append(TopicScopeDetector(allowed=d.topics_allowed, denied=d.topics_denied))
    if d.scope_topics and embedder is not None:
        detectors.append(EmbeddingScopeDetector(embedder=embedder, topics=d.scope_topics, threshold=d.scope_threshold))
    for name in d.external:
        if name == "openai_moderation":
            from genai_platform.adapters.outbound.security.external import OpenAIModerationDetector

            detectors.append(OpenAIModerationDetector())
        elif name == "presidio":
            from genai_platform.adapters.outbound.security.external import PresidioPiiDetector

            detectors.append(PresidioPiiDetector())
    return {det.name: det for det in detectors}


def build_guardrails(
    settings: Settings, *, embedder: EmbeddingPort | None, metrics: MetricsPort, audit: AuditLogPort | None
) -> GuardrailService:
    g = settings.guardrails
    detectors = build_detectors(settings, embedder)
    configured: dict[GuardStageName, StagePolicySettings] = {**DEFAULT_STAGES, **g.stages}
    # Detectors that need explicit configuration (scope) are silently skipped when absent;
    # a *typo* in a detector name is a startup error.
    optional = {"topic_scope", "embedding_scope", "openai_moderation", "presidio"}
    scopes: list[tuple[str, Mapping[GuardStageName, StagePolicySettings]]] = [
        ("guardrails.stages", configured),
        *((f"guardrails.tenants.{t}", s) for t, s in g.tenants.items()),
    ]
    for scope, stages in scopes:
        for stage_name, policy in stages.items():
            unknown = set(policy.detectors) - set(detectors) - optional
            if unknown:
                raise ConfigurationError(f"{scope}.{stage_name}: unknown detectors {sorted(unknown)}")
    config = GuardrailConfig(
        enabled=g.enabled,
        stages={GuardStage(k): _stage(v) for k, v in configured.items()},
        tenant_stages={t: {GuardStage(k): _stage(v) for k, v in s.items()} for t, s in g.tenants.items()},
        fail_closed=g.fail_closed,
        detector_timeout_seconds=g.detector_timeout_seconds,
        max_input_chars=g.max_input_chars,
        pseudonymize_pii=g.pseudonymize_pii,
        restore_pii_in_output=g.restore_pii_in_output,
        canary=g.canary,
        disclaimer=g.disclaimer,
    )
    return GuardrailService(detectors=detectors, config=config, metrics=metrics, audit=audit)
