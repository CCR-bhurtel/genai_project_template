"""In-memory dual RPM/TPM sliding-window-counter limiter with reserve-then-settle.

Mirrors ``ratelimit/redis/scripts/dual_rpm_tpm.lua`` exactly (same estimate formula and state
machine) so the contract suite can run identical assertions against both.

Sliding window counter: ``estimate = prev_window * (1 - elapsed_fraction) + current_window``.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import timedelta

from genai_platform.domain.models.leases import RateDecision, Reservation
from genai_platform.domain.ports.clock import Clock, SystemClock


@dataclass
class _Res:
    tokens: int
    window: int
    key: str
    state: str = "pending"


class InMemoryRateLimiter:
    def __init__(self, *, clock: Clock | None = None, window_seconds: float = 60.0) -> None:
        self._clock = clock or SystemClock()
        self._window = window_seconds
        self._rpm: dict[tuple[str, int], int] = {}
        self._tpm: dict[tuple[str, int], int] = {}
        self._res: dict[str, _Res] = {}

    def _window_of(self) -> tuple[int, float]:
        t = self._clock.now().timestamp()
        idx = int(t // self._window)
        return idx, (t - idx * self._window) / self._window

    async def reserve(
        self,
        *,
        tenant_id: str,
        limiter_key: str,
        estimated_tokens: int,
        rpm_limit: int,
        tpm_limit: int,
        reservation_ttl_seconds: float,
        job_id: str | None = None,
    ) -> RateDecision:
        key = f"{tenant_id}:{limiter_key}"
        if estimated_tokens > tpm_limit:
            return RateDecision(allowed=False, reason="tpm_request_too_large", retry_after_seconds=0.0)
        idx, frac = self._window_of()
        weight = 1.0 - frac
        rpm_est = math.floor(self._rpm.get((key, idx - 1), 0) * weight) + self._rpm.get((key, idx), 0)
        tpm_est = math.floor(self._tpm.get((key, idx - 1), 0) * weight) + self._tpm.get((key, idx), 0)
        retry = round((1.0 - frac) * self._window, 3)
        if rpm_est + 1 > rpm_limit:
            return RateDecision(
                allowed=False,
                reason="rpm",
                retry_after_seconds=retry,
                remaining_requests=0,
                remaining_tokens=max(0, tpm_limit - tpm_est),
            )
        if tpm_est + estimated_tokens > tpm_limit:
            return RateDecision(
                allowed=False,
                reason="tpm",
                retry_after_seconds=retry,
                remaining_requests=max(0, rpm_limit - rpm_est),
                remaining_tokens=max(0, tpm_limit - tpm_est),
            )
        self._rpm[(key, idx)] = self._rpm.get((key, idx), 0) + 1
        self._tpm[(key, idx)] = self._tpm.get((key, idx), 0) + estimated_tokens
        rid = uuid.uuid4().hex
        self._res[rid] = _Res(tokens=estimated_tokens, window=idx, key=key)
        now = self._clock.now()
        reservation = Reservation(
            reservation_id=rid,
            tenant_id=tenant_id,
            limiter_key=limiter_key,
            reserved_tokens=estimated_tokens,
            created_at=now,
            expires_at=now + timedelta(seconds=reservation_ttl_seconds),
            job_id=job_id,
        )
        return RateDecision(
            allowed=True,
            reservation=reservation,
            remaining_requests=rpm_limit - rpm_est - 1,
            remaining_tokens=tpm_limit - tpm_est - estimated_tokens,
        )

    def _give_back(self, r: _Res, tokens: int) -> int:
        k = (r.key, r.window)
        if k not in self._tpm or tokens <= 0:
            return 0
        give = min(tokens, self._tpm[k])
        self._tpm[k] -= give
        return give

    async def settle(self, reservation: Reservation, *, actual_tokens: int) -> int:
        r = self._res.get(reservation.reservation_id)
        if r is None or r.state != "pending":
            return 0
        r.state = "settled"
        if actual_tokens > r.tokens:  # overrun: charge the extra so the window stays honest
            k = (r.key, r.window)
            self._tpm[k] = self._tpm.get(k, 0) + (actual_tokens - r.tokens)
            return 0
        return self._give_back(r, r.tokens - actual_tokens)

    async def refund(self, reservation: Reservation) -> int:
        r = self._res.get(reservation.reservation_id)
        if r is None or r.state != "pending":
            return 0
        r.state = "refunded"
        return self._give_back(r, r.tokens)

    async def current_tokens(self, tenant_id: str, limiter_key: str) -> int:
        """Test/ops helper: tokens counted in the current window."""
        idx, _ = self._window_of()
        return self._tpm.get((f"{tenant_id}:{limiter_key}", idx), 0)
