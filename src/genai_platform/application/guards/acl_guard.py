"""Post-retrieval ACL enforcement.

Runs on every hit *after* the store returns and *before* reranking, packing, caching or the
LLM. Cross-tenant hits are always dropped regardless of mode.

Modes:
* ``strict``: a chunk is visible only if its ACL intersects the caller's principals. Chunks
  with an empty ACL are **denied** (fail closed: missing metadata is not permission).
* ``tenant``: an empty ACL means tenant-wide; non-empty ACLs must intersect.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from genai_platform.domain.models.rag import Chunk, RetrievalHit
from genai_platform.domain.models.tenancy import Principal


class AclMode(StrEnum):
    STRICT = "strict"
    TENANT = "tenant"


def is_visible(chunk: Chunk, principal: Principal, mode: AclMode) -> bool:
    if chunk.tenant_id != principal.tenant_id:
        return False
    if not chunk.acl:
        return mode is AclMode.TENANT
    return not chunk.acl.isdisjoint(principal.acl_principals)


@dataclass(frozen=True)
class AclDecision:
    allowed: list[RetrievalHit] = field(default_factory=list)
    denied: list[RetrievalHit] = field(default_factory=list)


def filter_hits(hits: Sequence[RetrievalHit], principal: Principal, mode: AclMode) -> AclDecision:
    allowed: list[RetrievalHit] = []
    denied: list[RetrievalHit] = []
    for hit in hits:
        (allowed if is_visible(hit.chunk, principal, mode) else denied).append(hit)
    return AclDecision(allowed=allowed, denied=denied)
