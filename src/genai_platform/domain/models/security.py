"""AI-security guardrail value objects shared by detectors, the guardrail service and adapters."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class GuardStage(StrEnum):
    INPUT = "input"  # user prompt / task
    CONTEXT = "context"  # retrieved chunks (indirect prompt injection)
    TOOL_ARGS = "tool_args"  # arguments the model wants to send to a tool
    TOOL_RESULT = "tool_result"  # data returned by a tool (untrusted)
    OUTPUT = "output"  # model answer before it reaches the user
    INGEST = "ingest"  # documents entering the index


class GuardAction(StrEnum):
    ALLOW = "allow"
    FLAG = "flag"  # allow, but record + metric
    REDACT = "redact"  # replace the offending span(s)
    BLOCK = "block"

    @property
    def rank(self) -> int:
        return ["allow", "flag", "redact", "block"].index(self.value)


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["low", "medium", "high", "critical"].index(self.value)


class Finding(BaseModel):
    """One detector hit. ``category`` is ``<family>:<type>`` e.g. ``pii:email``, ``injection:override``."""

    model_config = ConfigDict(frozen=True)

    detector: str
    category: str
    severity: Severity = Severity.MEDIUM
    message: str = ""
    start: int | None = None
    end: int | None = None
    score: float = 1.0

    @property
    def family(self) -> str:
        return self.category.split(":", 1)[0]


class GuardContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    user_id: str = "anonymous"
    stage: GuardStage
    system_prompt: str = ""
    canary: str = ""
    tool: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class GuardResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    stage: GuardStage
    action: GuardAction
    text: str  # possibly redacted / pseudonymized
    findings: tuple[Finding, ...] = ()

    @property
    def blocked(self) -> bool:
        return self.action is GuardAction.BLOCK

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({f.category for f in self.findings}))
