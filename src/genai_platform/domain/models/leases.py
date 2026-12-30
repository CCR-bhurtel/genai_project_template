"""Lease, fencing and quota-reservation value objects."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class FencingToken(BaseModel):
    """Monotonically increasing per-resource epoch. Higher always wins."""

    model_config = ConfigDict(frozen=True)

    resource_id: str
    value: int

    def supersedes(self, other: int) -> bool:
        return self.value >= other


class LeaseToken(BaseModel):
    """Proof of ownership of ``resource_id`` until ``expires_at``.

    ``lease_id`` is a random per-acquisition id used for compare-and-delete / compare-and-renew,
    so a resurrected slow worker can never release or extend a newer owner's lease.
    """

    model_config = ConfigDict(frozen=True)

    resource_id: str
    lease_id: str
    owner_id: str
    fencing_token: FencingToken
    expires_at: datetime
    ttl_seconds: float


class ReservationStatus(StrEnum):
    PENDING = "pending"
    SETTLED = "settled"
    REFUNDED = "refunded"
    EXPIRED = "expired"


class Reservation(BaseModel):
    """Reserve-then-settle token budget: prompt tokens + max output tokens held up front."""

    model_config = ConfigDict(frozen=True)

    reservation_id: str
    tenant_id: str
    limiter_key: str
    reserved_tokens: int
    created_at: datetime
    expires_at: datetime
    status: ReservationStatus = ReservationStatus.PENDING
    settled_tokens: int | None = None
    job_id: str | None = None


class RateDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    allowed: bool
    reservation: Reservation | None = None
    retry_after_seconds: float = 0.0
    remaining_requests: int = 0
    remaining_tokens: int = 0
    reason: str = ""
