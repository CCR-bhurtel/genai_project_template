"""Agent loop thresholds and escalation decisions."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from genai_platform.domain.models.budgets import RunBudget, StopReason


class LoopPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    budget: RunBudget = RunBudget()
    repeated_call_limit: int = Field(default=3, ge=2)
    ping_pong_cycles: int = Field(default=3, ge=2)
    stall_window: int = Field(default=3, ge=2)
    stall_min_token_delta: int = Field(default=5, ge=0)


class Escalation(StrEnum):
    RETURN_PARTIAL = "return_partial"
    HUMAN_REVIEW = "human_review"
    DEAD_LETTER = "dead_letter"


def escalation_for(reason: StopReason) -> Escalation:
    """Behavioural loops need a human; budget trips just return partial output."""
    if reason in {StopReason.REPEATED_CALL, StopReason.PING_PONG, StopReason.STALL}:
        return Escalation.HUMAN_REVIEW
    if reason is StopReason.LEASE_LOST:
        return Escalation.DEAD_LETTER
    return Escalation.RETURN_PARTIAL


def default_loop_policy() -> LoopPolicy:
    return LoopPolicy()
