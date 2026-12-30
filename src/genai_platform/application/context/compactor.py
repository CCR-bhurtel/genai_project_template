"""History compaction: prune bulky tool outputs, then summarize older turns into one message."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from genai_platform.domain.models.messages import Message

TokenCounter = Callable[[str], int]
Summarizer = Callable[[Sequence[Message]], Awaitable[str]]


@dataclass(frozen=True)
class CompactionResult:
    messages: list[Message]
    summary: str | None
    pruned_tool_outputs: int


async def extractive_summary(messages: Sequence[Message]) -> str:
    """Deterministic fallback summarizer: first sentence of each turn, role-tagged."""
    lines = []
    for m in messages:
        first = m.content.strip().split(". ")[0][:200]
        if first:
            lines.append(f"- {m.role}: {first}")
    return "\n".join(lines)


class Compactor:
    def __init__(
        self,
        count_tokens: TokenCounter,
        *,
        max_tool_output_tokens: int = 512,
        keep_recent: int = 6,
        summarizer: Summarizer | None = None,
    ) -> None:
        self._count = count_tokens
        self._max_tool = max_tool_output_tokens
        self._keep_recent = keep_recent
        self._summarize = summarizer or extractive_summary

    def prune_tool_output(self, m: Message) -> Message:
        if m.role != "tool":
            return m
        tokens = self._count(m.content)
        if tokens <= self._max_tool:
            return m
        words = m.content.split()
        # Token ~ word upper bound for truncation; recount to stay exact.
        head = words[: self._max_tool]
        while head and self._count(" ".join(head)) > self._max_tool:
            head = head[: int(len(head) * 0.9)]
        content = " ".join(head) + f" …[truncated {tokens - self._count(' '.join(head))} tokens]"
        return m.model_copy(update={"content": content})

    def total_tokens(self, messages: Sequence[Message]) -> int:
        return sum(self._count(m.content) for m in messages)

    async def compact(self, messages: Sequence[Message], *, budget_tokens: int) -> CompactionResult:
        pruned = [self.prune_tool_output(m) for m in messages]
        n_pruned = sum(1 for a, b in zip(messages, pruned, strict=True) if a is not b)
        if self.total_tokens(pruned) <= budget_tokens:
            return CompactionResult(pruned, None, n_pruned)
        system = [m for m in pruned if m.role == "system"]
        rest = [m for m in pruned if m.role != "system"]
        older, recent = rest[: -self._keep_recent], rest[-self._keep_recent :]
        if not older:
            return CompactionResult(pruned, None, n_pruned)
        summary = await self._summarize(older)
        summary_msg = Message(role="system", content=f"Summary of earlier conversation:\n{summary}")
        return CompactionResult([*system, summary_msg, *recent], summary, n_pruned)
