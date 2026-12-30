"""Long-term memory model.

One record type (``MemoryItem``) covers every durable memory kind so a single store, index and
forgetting policy serves them all:

========== ============================================================ =========================
kind       what it holds                                                example
========== ============================================================ =========================
semantic   facts about the world / the user ("knows that")             "Acme's fiscal year ends in June"
episodic   things that happened, with outcome ("remembers when")       "2026-03-02: deploy failed, rolled back"
procedural how to act ("knows how"): rules, preferences for behaviour  "Always answer this user in German"
profile    one attribute of a user profile (``key`` = attribute name)  language=de, role=SRE
summary    compressed conversation / session history                   "Session 42: user debugged Redis leases"
========== ============================================================ =========================

Short-term (working) memory is the conversation window (``ShortTermMemoryPort``); associative
memory is the link graph between items/entities (``GraphMemoryPort``).

Items live in a *namespace* — ``user:<id>``, ``agent:<name>``, ``session:<id>`` or ``tenant`` —
always inside one tenant. A caller only ever reads its own user namespace plus shared ones.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MemoryKind(StrEnum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"
    PROFILE = "profile"
    SUMMARY = "summary"


class MemorySource(StrEnum):
    EXPLICIT = "explicit"  # the user asked to remember / set it (highest trust)
    INFERRED = "inferred"  # extracted by the model from conversation
    SYSTEM = "system"  # written by the platform / an operator


def user_namespace(user_id: str) -> str:
    return f"user:{user_id}"


def agent_namespace(agent: str) -> str:
    return f"agent:{agent}"


def session_namespace(session_id: str) -> str:
    return f"session:{session_id}"


TENANT_NAMESPACE = "tenant"


class MemoryItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    memory_id: str
    tenant_id: str
    namespace: str
    kind: MemoryKind
    content: str = Field(min_length=1, max_length=8_000)
    key: str | None = None  # stable slot: profile attribute, procedure name, fact id (upsert target)
    tags: tuple[str, ...] = ()
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source: MemorySource = MemorySource.INFERRED
    origin: str | None = None  # session/run id it came from (provenance)
    embedding: tuple[float, ...] | None = None
    pinned: bool = False  # never forgotten by decay/capacity (explicit deletion still works)
    sensitivity: tuple[str, ...] = ()  # e.g. ("pii:email",) — set by the guardrail screen
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime | None = None
    access_count: int = 0
    expires_at: datetime | None = None
    supersedes: str | None = None  # memory_id this one replaced (contradiction resolution)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        """Exact-duplicate detection: same namespace/kind/normalised content."""
        norm = " ".join(self.content.lower().split())
        return hashlib.sha256(f"{self.namespace}|{self.kind}|{norm}".encode()).hexdigest()[:24]


class MemoryQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    namespaces: tuple[str, ...]
    kinds: tuple[MemoryKind, ...] = ()  # empty = all
    text: str | None = None
    embedding: tuple[float, ...] | None = None
    tags: tuple[str, ...] = ()
    key: str | None = None
    limit: int = Field(default=10, ge=1, le=500)
    min_score: float = 0.0
    now: datetime | None = None  # excludes expired items when set


class ScoredMemory(BaseModel):
    model_config = ConfigDict(frozen=True)

    item: MemoryItem
    score: float  # blended: relevance x retention strength
    relevance: float = 0.0


class ProfileAttribute(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: str
    confidence: float
    source: MemorySource
    updated_at: datetime


class UserProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: str
    user_id: str
    attributes: dict[str, ProfileAttribute] = Field(default_factory=dict)

    def get(self, key: str, default: str | None = None) -> str | None:
        attr = self.attributes.get(key)
        return attr.value if attr else default


def retention_strength(item: MemoryItem, now: datetime, *, half_life_days: float, access_boost: float = 0.15) -> float:
    """Ebbinghaus-style decay: ``importance * 0.5^(age/half_life)``, refreshed by use.

    Age counts from the last access (recall = rehearsal). Each access adds a diminishing boost.
    Pinned items and explicit user memories decay at a quarter of the rate.
    """
    if item.pinned:
        return 1.0
    anchor = item.last_accessed_at or item.updated_at
    age_days = max(0.0, (now - anchor).total_seconds() / 86_400)
    half_life = half_life_days * (4 if item.source is MemorySource.EXPLICIT else 1)
    decay = 0.5 ** (age_days / half_life) if half_life > 0 else 1.0
    boost = access_boost * math.log1p(item.access_count)
    return min(1.0, item.importance * decay + boost)
