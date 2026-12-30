"""Context-window token allocation and eviction priority."""

from __future__ import annotations

from enum import IntEnum

from pydantic import BaseModel, ConfigDict


class EvictionPriority(IntEnum):
    """Lower value = evicted first."""

    TOOL_OUTPUT = 10
    OLD_HISTORY = 20
    LOW_SCORE_RETRIEVAL = 30
    RECENT_HISTORY = 40
    RETRIEVAL = 50
    LATEST_USER = 90
    SYSTEM = 100  # never evicted


class ContextAllocation(BaseModel):
    model_config = ConfigDict(frozen=True)

    system: int
    history: int
    retrieval: int
    output: int

    @property
    def input_total(self) -> int:
        return self.system + self.history + self.retrieval


def allocate_context(
    max_context_tokens: int,
    *,
    system_tokens: int,
    reserved_output_tokens: int,
    retrieval_share: float = 0.6,
) -> ContextAllocation:
    """Split the remaining window between retrieval and history.

    Output tokens are reserved first (a truncated answer is worse than less context), then the
    system prompt, then ``retrieval_share`` of the remainder goes to retrieved chunks.
    """
    if min(max_context_tokens, system_tokens, reserved_output_tokens) < 0:
        raise ValueError("token counts cannot be negative")
    if not 0.0 <= retrieval_share <= 1.0:
        raise ValueError("retrieval_share must be within [0, 1]")
    remaining = max_context_tokens - system_tokens - reserved_output_tokens
    if remaining < 0:
        raise ValueError("system prompt + reserved output exceed the model context window")
    retrieval = int(remaining * retrieval_share)
    return ContextAllocation(
        system=system_tokens,
        history=remaining - retrieval,
        retrieval=retrieval,
        output=reserved_output_tokens,
    )
