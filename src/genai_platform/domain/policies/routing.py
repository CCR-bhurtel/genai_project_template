"""Model tier selection, deterministic canary splits, and fallback chains."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict


class ModelTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    tier: str
    provider: str
    model: str
    version: str


def stable_bucket(key: str, buckets: int = 100) -> int:
    """Hash-based bucket so a given request/session always lands in the same cohort."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % buckets


def select_tier(
    requested_tier: str | None,
    tenant_tier: str,
    *,
    routing_key: str,
    canary_tier: str | None = None,
    canary_percent: int = 0,
    allowed_tiers: Sequence[str] | None = None,
) -> str:
    """Pick the tier: explicit request (if allowed) > canary cohort > tenant default.

    Tenants can never request a tier outside ``allowed_tiers`` (privilege escalation guard).
    """
    if not 0 <= canary_percent <= 100:
        raise ValueError("canary_percent must be between 0 and 100")
    if requested_tier and (allowed_tiers is None or requested_tier in allowed_tiers):
        return requested_tier
    if canary_tier and stable_bucket(routing_key) < canary_percent:
        return canary_tier
    return tenant_tier


def fallback_chain(tier: str, fallbacks: Mapping[str, Sequence[str]], *, max_depth: int = 3) -> list[str]:
    """Ordered list ``[tier, fallback1, ...]`` with cycle protection."""
    chain: list[str] = [tier]
    frontier = list(fallbacks.get(tier, ()))
    while frontier and len(chain) <= max_depth:
        nxt = frontier.pop(0)
        if nxt in chain:
            continue
        chain.append(nxt)
        frontier.extend(fallbacks.get(nxt, ()))
    return chain[: max_depth + 1]
