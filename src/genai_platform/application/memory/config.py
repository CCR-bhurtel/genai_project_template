"""Memory policy knobs (built from ``configs/memory.yaml`` by the container)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from genai_platform.domain.models.memory import MemoryKind

DEFAULT_HALF_LIFE_DAYS: dict[MemoryKind, float] = {
    MemoryKind.SEMANTIC: 180.0,
    MemoryKind.EPISODIC: 30.0,
    MemoryKind.PROCEDURAL: 365.0,
    MemoryKind.PROFILE: 365.0,
    MemoryKind.SUMMARY: 14.0,
}
DEFAULT_TTL_DAYS: dict[MemoryKind, int | None] = {
    MemoryKind.SEMANTIC: None,
    MemoryKind.EPISODIC: 365,
    MemoryKind.PROCEDURAL: None,
    MemoryKind.PROFILE: None,
    MemoryKind.SUMMARY: 90,
}


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = True
    half_life_days: Mapping[MemoryKind, float] = field(default_factory=lambda: dict(DEFAULT_HALF_LIFE_DAYS))
    ttl_days: Mapping[MemoryKind, int | None] = field(default_factory=lambda: dict(DEFAULT_TTL_DAYS))
    forget_threshold: float = 0.05  # retention strength below which unpinned items are forgotten
    max_items_per_namespace: int = 2_000  # capacity: weakest items are evicted beyond this
    dedupe_threshold: float = 0.92  # cosine above which a new memory reinforces an existing one
    relevance_weight: float = 0.7  # recall score = w * relevance + (1 - w) * retention strength
    min_relevance: float = 0.15
    recall_limit: int = 8
    max_content_chars: int = 4_000
    pii_policy: Literal["allow", "redact", "block"] = "redact"  # inferred memories; explicit profile keeps PII
    admin_roles: frozenset[str] = frozenset({"admin", "memory_admin"})  # may write shared namespaces
    shared_namespaces: tuple[str, ...] = ("tenant",)  # readable by every user of the tenant
    profile_keys: frozenset[str] | None = None  # allowed profile attributes (None = any valid key)
    # working memory / summaries
    window_tokens: int = 2_000
    summarize_after_messages: int = 30
    keep_recent_messages: int = 10
    # extraction
    extraction: Literal["off", "heuristic", "llm"] = "heuristic"
    max_extracted_per_turn: int = 5
    associative: bool = True

    def half_life(self, kind: MemoryKind) -> float:
        return self.half_life_days.get(kind, DEFAULT_HALF_LIFE_DAYS[kind])
