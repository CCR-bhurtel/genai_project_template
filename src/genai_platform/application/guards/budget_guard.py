"""Hard caps on steps, tool calls, wall clock and USD spend for a single agent run."""

from __future__ import annotations

from genai_platform.domain.models.budgets import RunBudget, StopReason
from genai_platform.domain.ports.clock import Clock, SystemClock


class BudgetGuard:
    def __init__(self, budget: RunBudget, *, clock: Clock | None = None) -> None:
        self.budget = budget
        self._clock = clock or SystemClock()
        self._started = self._clock.monotonic()
        self.steps = 0
        self.tool_calls = 0
        self.cost_usd = 0.0

    def restore(self, *, steps: int, tool_calls: int, cost_usd: float) -> None:
        """Resume counters from a checkpoint so resuming never resets the caps."""
        self.steps, self.tool_calls, self.cost_usd = steps, tool_calls, cost_usd

    @property
    def elapsed_seconds(self) -> float:
        return self._clock.monotonic() - self._started

    def remaining_seconds(self) -> float:
        return max(0.0, self.budget.wall_clock_deadline_ms / 1000 - self.elapsed_seconds)

    @property
    def burn_rate_usd_per_second(self) -> float:
        return self.cost_usd / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0

    def record_step(self) -> None:
        self.steps += 1

    def add_cost(self, usd: float) -> None:
        self.cost_usd += usd

    def check_before_step(self, *, estimated_step_cost_usd: float = 0.0) -> StopReason | None:
        """Called before starting step N+1. Order matters: time, money, then counts."""
        if self.remaining_seconds() <= 0:
            return StopReason.WALL_CLOCK_DEADLINE
        if self.cost_usd >= self.budget.max_cost_usd or (
            self.cost_usd + estimated_step_cost_usd > self.budget.max_cost_usd
        ):
            return StopReason.MAX_COST
        if self.steps >= self.budget.max_steps:
            return StopReason.MAX_STEPS
        return None

    def check_tool_calls(self, pending: int) -> StopReason | None:
        if self.tool_calls + pending > self.budget.max_tool_calls:
            return StopReason.MAX_TOOL_CALLS
        return None

    def record_tool_calls(self, n: int) -> None:
        self.tool_calls += n
