"""Pluggable guardrail detectors (PII, prompt injection, moderation, topic scope, leakage, style...).

Built-in deterministic detectors live in ``application.security``; vendor classifiers (OpenAI
moderation, Presidio, Llama Guard, Lakera, Bedrock Guardrails, Azure Content Safety) are
outbound adapters implementing the same port and are selected in ``configs/guardrails.yaml``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from genai_platform.domain.models.security import Finding, GuardContext


@runtime_checkable
class DetectorPort(Protocol):
    @property
    def name(self) -> str: ...

    async def detect(self, text: str, ctx: GuardContext) -> list[Finding]: ...
