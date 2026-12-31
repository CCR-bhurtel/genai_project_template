"""Budgeted context packing with pinned citation markers.

* Token counts come from the model adapter's tokenizer (``LLMPort.count_tokens``), which may be approximate.
* Retrieved chunks are numbered ``[1]..[n]`` *after* selection, so markers are contiguous and
  each marker maps to exactly one chunk in ``citation_map`` (used to validate the answer).
* Eviction order follows ``domain.policies.context_budget.EvictionPriority``: system prompt and
  the latest user message are never dropped; low-score chunks and old history go first.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from genai_platform.application.security.spotlight import wrap_untrusted
from genai_platform.domain.models.messages import Message
from genai_platform.domain.models.rag import RetrievalHit
from genai_platform.domain.policies.context_budget import ContextAllocation

TokenCounter = Callable[[str], int]
MESSAGE_OVERHEAD_TOKENS = 4

GROUNDING_INSTRUCTIONS = (
    "Answer using ONLY the numbered sources below. Cite every claim inline as [n] using the "
    "source numbers. If the sources do not contain the answer, say you don't know."
)


@dataclass(frozen=True)
class PackedContext:
    messages: tuple[Message, ...]
    citation_map: dict[int, RetrievalHit] = field(default_factory=dict)
    input_tokens: int = 0
    dropped_hits: int = 0
    dropped_messages: int = 0


def format_source(marker: int, hit: RetrievalHit) -> str:
    c = hit.chunk
    block = f"[{marker}] (source: {c.document_id}#{c.chunk_id})\n{c.text.strip()}"
    return wrap_untrusted(block, source=str(marker))


class ContextPacker:
    def __init__(self, count_tokens: TokenCounter) -> None:
        self._count = count_tokens

    def _msg_tokens(self, m: Message) -> int:
        return self._count(m.content) + MESSAGE_OVERHEAD_TOKENS

    def pack(
        self,
        *,
        system_prompt: str,
        question: str,
        allocation: ContextAllocation,
        history: Sequence[Message] = (),
        hits: Sequence[RetrievalHit] = (),
    ) -> PackedContext:
        system = Message(role="system", content=system_prompt)
        user = Message(role="user", content=question)
        fixed = self._msg_tokens(system) + self._msg_tokens(user)

        # 1) Retrieval: best-first, skip chunks that don't fit (a smaller one later may).
        selected: list[RetrievalHit] = []
        budget = allocation.retrieval
        header_cost = self._count(GROUNDING_INSTRUCTIONS) + MESSAGE_OVERHEAD_TOKENS if hits else 0
        used = header_cost
        for hit in sorted(hits, key=lambda h: h.score, reverse=True):
            cost = self._count(format_source(len(selected) + 1, hit)) + 2
            if used + cost <= budget:
                selected.append(hit)
                used += cost
        retrieval_used = used if selected else 0

        # 2) History: newest-first into its budget plus whatever retrieval left unused.
        history_budget = allocation.history + (allocation.retrieval - retrieval_used)
        kept: list[Message] = []
        h_used = 0
        for m in reversed(history):
            cost = self._msg_tokens(m)
            if h_used + cost > history_budget:
                break
            kept.append(m)
            h_used += cost
        kept.reverse()

        messages: list[Message] = [system]
        citation_map: dict[int, RetrievalHit] = {}
        if selected:
            blocks = []
            for i, hit in enumerate(selected, start=1):
                citation_map[i] = hit
                blocks.append(format_source(i, hit))
            messages.append(Message(role="system", content=GROUNDING_INSTRUCTIONS + "\n\n" + "\n\n".join(blocks)))
        messages.extend(kept)
        messages.append(user)
        return PackedContext(
            messages=tuple(messages),
            citation_map=citation_map,
            input_tokens=fixed + retrieval_used + h_used,
            dropped_hits=len(hits) - len(selected),
            dropped_messages=len(history) - len(kept),
        )
