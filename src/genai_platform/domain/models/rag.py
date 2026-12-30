"""Retrieval, document, and offline evaluation models."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from genai_platform.domain.models.messages import Citation, TokenUsage


class RetrievalMode(StrEnum):
    DENSE = "dense"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_id: str
    tenant_id: str
    text: str
    acl: frozenset[str] = frozenset()
    source: str | None = None
    owner_id: str | None = None
    title: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable unit. ``acl`` entries are matched against ``Principal.acl_principals``."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_id: str
    tenant_id: str
    text: str
    ordinal: int = 0
    acl: frozenset[str] = frozenset()
    source: str | None = None
    embedding: tuple[float, ...] | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class RetrievalHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
    source: str = "dense"


class RagAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    answer: str
    citations: tuple[Citation, ...]
    hits: tuple[RetrievalHit, ...]
    grounded: bool
    usage: TokenUsage = TokenUsage()
    reranked: bool = False
    rerank_fallback: bool = False
    acl_denied: int = 0
    cached: bool = False
    prompt_refs: tuple[str, ...] = ()
    guardrail_categories: tuple[str, ...] = ()


class EvalCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    query: str
    tenant_id: str = "default"
    acl_scope: frozenset[str] = frozenset()
    expected_documents: tuple[str, ...] = ()
    forbidden_documents: tuple[str, ...] = ()
    ground_truth: str = ""
