"""Redis dual RPM/TPM limiter (Lua, atomic) with reserve-then-settle.

The reservation id encodes the window index it was charged to (``{window}.{uuid}``) so settle
and refund can pass every key they touch in ``KEYS`` (Redis Cluster correct), and all keys for
a limiter share the hash tag ``{tenant:limiter_key}``.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

from genai_platform.adapters.outbound._redis import RedisClient, load_lua, s
from genai_platform.domain.models.leases import RateDecision, Reservation
from genai_platform.domain.ports.clock import Clock, SystemClock


class RedisRateLimiter:
    def __init__(
        self, redis: RedisClient, *, clock: Clock | None = None, window_seconds: float = 60.0, prefix: str = "rl"
    ) -> None:
        self._r = redis
        self._clock = clock or SystemClock()
        self._window = window_seconds
        self._prefix = prefix
        self._reserve = redis.register_script(load_lua(__file__, "dual_rpm_tpm.lua"))
        self._settle = redis.register_script(load_lua(__file__, "settle.lua"))
        self._refund = redis.register_script(load_lua(__file__, "refund.lua"))

    def _base(self, tenant_id: str, limiter_key: str) -> str:
        return f"{self._prefix}:{{{tenant_id}:{limiter_key}}}"

    def _res_keys(self, reservation: Reservation) -> list[str]:
        base = self._base(reservation.tenant_id, reservation.limiter_key)
        window = reservation.reservation_id.split(".", 1)[0]
        return [f"{base}:res:{reservation.reservation_id}", f"{base}:tpm:{window}"]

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
        base = self._base(tenant_id, limiter_key)
        t = self._clock.now().timestamp()
        idx = int(t // self._window)
        frac = (t - idx * self._window) / self._window
        rid = f"{idx}.{uuid.uuid4().hex}"
        window_ttl_ms = int(self._window * 2 * 1000)
        res_ttl_ms = int((reservation_ttl_seconds + self._window * 2) * 1000)
        retry_ms = int((1.0 - frac) * self._window * 1000)
        raw = await self._reserve(
            keys=[
                f"{base}:rpm:{idx}",
                f"{base}:rpm:{idx - 1}",
                f"{base}:tpm:{idx}",
                f"{base}:tpm:{idx - 1}",
                f"{base}:res:{rid}",
            ],
            args=[rpm_limit, tpm_limit, estimated_tokens, f"{1.0 - frac:.6f}", window_ttl_ms, res_ttl_ms, retry_ms],
        )
        allowed, reason, retry_after_ms, rem_rpm, rem_tpm = (
            int(raw[0]),
            s(raw[1]),
            int(raw[2]),
            int(raw[3]),
            int(raw[4]),
        )
        if not allowed:
            return RateDecision(
                allowed=False,
                reason=reason,
                retry_after_seconds=retry_after_ms / 1000,
                remaining_requests=rem_rpm,
                remaining_tokens=rem_tpm,
            )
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
        return RateDecision(allowed=True, reservation=reservation, remaining_requests=rem_rpm, remaining_tokens=rem_tpm)

    async def settle(self, reservation: Reservation, *, actual_tokens: int) -> int:
        return max(0, int(await self._settle(keys=self._res_keys(reservation), args=[actual_tokens])))

    async def refund(self, reservation: Reservation) -> int:
        return int(await self._refund(keys=self._res_keys(reservation), args=[]))

    async def current_tokens(self, tenant_id: str, limiter_key: str) -> int:
        idx = int(self._clock.now().timestamp() // self._window)
        return int(await self._r.get(f"{self._base(tenant_id, limiter_key)}:tpm:{idx}") or 0)
