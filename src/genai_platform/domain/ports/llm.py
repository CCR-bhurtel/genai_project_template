"""Model ports: chat/completion, embeddings, reranking."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Protocol, runtime_checkable

from genai_platform.domain.models.messages import LLMChunk, LLMRequest, LLMResult
from genai_platform.domain.models.rag import RetrievalHit


@runtime_checkable
class LLMPort(Protocol):
    """A chat model. Adapters MUST translate vendor errors into ``domain.errors`` types.

    ``stream`` MUST yield a final chunk carrying ``usage`` and ``finish_reason`` when the
    provider completes. If the consumer stops early (client disconnect), the adapter MUST
    close the upstream connection when the async generator is closed.
    """

    @property
    def provider(self) -> str: ...

    async def complete(self, request: LLMRequest) -> LLMResult: ...

    def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]: ...

    def count_tokens(self, text: str) -> int:
        """Exact (tokenizer-backed) or conservative upper-bound token count."""
        ...


@runtime_checkable
class EmbeddingPort(Protocol):
    @property
    def dimensions(self) -> int: ...

    @property
    def model_version(self) -> str: ...

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class RerankerPort(Protocol):
    async def rerank(self, query: str, hits: Sequence[RetrievalHit], *, top_n: int) -> list[RetrievalHit]:
        """Return at most ``top_n`` hits, re-scored, best first."""
        ...
