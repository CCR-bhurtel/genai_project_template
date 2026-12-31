"""Agent run budgets, loop fingerprints, checkpoints and spend ledger entries."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from genai_platform.domain.models.messages import Message, TokenUsage


class RunBudget(BaseModel):
    """Hard caps for a single agent run. Any cap tripping yields a PARTIAL_STOPPED result."""

    model_config = ConfigDict(frozen=True)

    max_steps: int = Field(default=12, gt=0)
    max_tool_calls: int = Field(default=20, gt=0)
    wall_clock_deadline_ms: int = Field(default=120_000, gt=0)
    max_cost_usd: float = Field(default=2.0, gt=0)


def canonical_json(value: Any) -> str:
    """Stable JSON: sorted keys, no whitespace, whitespace-normalized strings."""

    def norm(v: Any) -> Any:
        if isinstance(v, dict):
            return {str(k): norm(v[k]) for k in sorted(v, key=str)}
        if isinstance(v, list | tuple):
            return [norm(x) for x in v]
        if isinstance(v, str):
            return " ".join(v.split()).lower()
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    return json.dumps(norm(value), separators=(",", ":"), sort_keys=True, default=str)


class LoopSignature(BaseModel):
    """Fingerprint of one action: ``(actor, tool, canonical_args, state_bucket)``."""

    model_config = ConfigDict(frozen=True)

    actor: str = "agent"
    tool: str
    canonical_args: str
    state_bucket: str = "default"

    @classmethod
    def of(
        cls, tool: str, args: dict[str, Any], *, actor: str = "agent", state_bucket: str = "default"
    ) -> LoopSignature:
        return cls(actor=actor, tool=tool, canonical_args=canonical_json(args), state_bucket=state_bucket)

    @property
    def digest(self) -> str:
        raw = f"{self.tool}\x1f{self.canonical_args}\x1f{self.state_bucket}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


class StopReason(StrEnum):
    MAX_STEPS = "max_steps"
    MAX_TOOL_CALLS = "max_tool_calls"
    WALL_CLOCK_DEADLINE = "wall_clock_deadline"
    MAX_COST = "max_cost"
    REPEATED_CALL = "repeated_call"
    PING_PONG = "ping_pong"
    STALL = "stall"
    CANCELLED = "cancelled"
    LEASE_LOST = "lease_lost"
    AWAITING_APPROVAL = "awaiting_approval"
    GUARDRAIL = "guardrail"


class RunStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL_STOPPED = "partial_stopped"
    AWAITING_APPROVAL = "awaiting_approval"
    FAILED = "failed"


class AgentCheckpoint(BaseModel):
    """Last valid state of a run, persisted so it can be resumed or inspected."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    tenant_id: str
    step: int
    active_agent: str
    messages: tuple[Message, ...]
    tool_counts: dict[str, int] = Field(default_factory=dict)
    tool_calls_made: int
    cost_usd: float
    usage: TokenUsage = TokenUsage()
    created_at: datetime


class AgentRunResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    status: RunStatus
    output: str
    steps: int
    tool_calls: int
    cost_usd: float
    usage: TokenUsage
    reason_code: StopReason | None = None
    detail: str = ""
    checkpoint_saved: bool = False
    trajectory: tuple[str, ...] = ()
    pending_approvals: tuple[str, ...] = ()
    prompt_refs: tuple[str, ...] = ()


class SpendLedgerEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    entry_id: str
    tenant_id: str
    reservation_id: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    created_at: datetime
    fencing_token: int | None = None
    partial: bool = False
