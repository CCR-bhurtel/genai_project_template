"""Reusable port-compliance suites.

Subclass a suite and provide ``port`` (the adapter under test) and ``advance`` (an async callable
moving time forward by N seconds: ``ManualClock.advance`` for fakes, real sleep for Redis TTLs).
The same suites run in ``tests/contract`` (fakes + fakeredis) and ``tests/integration`` (real
Redis/Postgres), so every adapter is held to identical semantics.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from genai_platform.domain.errors import LeaseLost, StaleFencingToken
from genai_platform.domain.models.budgets import AgentCheckpoint, SpendLedgerEntry
from genai_platform.domain.models.leases import Reservation, ReservationStatus
from genai_platform.domain.models.messages import Message
from genai_platform.domain.models.rag import Chunk
from genai_platform.domain.ports.cache import CacheScope, ExactCachePort, SemanticCachePort
from genai_platform.domain.ports.lease import LeaseHeartbeat, LeasePort
from genai_platform.domain.ports.ledger import UsageLedgerPort
from genai_platform.domain.ports.memory import ShortTermMemoryPort
from genai_platform.domain.ports.queue import DeadLetterPort, Job, QueuePort
from genai_platform.domain.ports.quota import RateLimiterPort
from genai_platform.domain.ports.vector import LexicalStorePort, VectorStorePort

Advance = Callable[[float], Awaitable[None]]
TTL = 0.3  # small enough for real-Redis expiry in tests


class LeaseContract:
    async def test_is_lease_port(self, port: Any) -> None:
        assert isinstance(port, LeasePort)

    async def test_exclusive_acquire_and_monotonic_fence(self, port: LeasePort, advance: Advance) -> None:
        a = await port.acquire("r1", "w1", ttl_seconds=TTL)
        assert a is not None
        assert await port.acquire("r1", "w2", ttl_seconds=TTL) is None
        await advance(TTL + 0.15)
        b = await port.acquire("r1", "w2", ttl_seconds=TTL)
        assert b is not None
        assert b.fencing_token.value > a.fencing_token.value
        assert await port.validate_fence("r1", b.fencing_token.value)
        assert not await port.validate_fence("r1", a.fencing_token.value)

    async def test_stale_owner_cannot_renew_or_release(self, port: LeasePort, advance: Advance) -> None:
        a = await port.acquire("r2", "w1", ttl_seconds=TTL)
        assert a is not None
        await advance(TTL + 0.15)
        b = await port.acquire("r2", "w2", ttl_seconds=TTL)
        assert b is not None
        with pytest.raises(LeaseLost):
            await port.renew(a, ttl_seconds=TTL)
        assert await port.release(a) is False  # compare-and-delete protects the new owner
        assert await port.acquire("r2", "w3", ttl_seconds=TTL) is None
        assert await port.release(b) is True
        assert await port.acquire("r2", "w3", ttl_seconds=TTL) is not None

    async def test_renew_extends(self, port: LeasePort, advance: Advance) -> None:
        a = await port.acquire("r3", "w1", ttl_seconds=TTL)
        assert a is not None
        await advance(TTL * 0.6)
        a = await port.renew(a, ttl_seconds=TTL)
        await advance(TTL * 0.6)
        assert await port.acquire("r3", "w2", ttl_seconds=TTL) is None

    async def test_fence_survives_release(self, port: LeasePort) -> None:
        a = await port.acquire("r4", "w1", ttl_seconds=TTL)
        assert a is not None
        await port.release(a)
        b = await port.acquire("r4", "w1", ttl_seconds=TTL)
        assert b is not None and b.fencing_token.value == a.fencing_token.value + 1
        assert await port.current_fence("r4") == b.fencing_token.value


class HeartbeatContract:
    """Needs real time: the heartbeat task sleeps on the event loop."""

    async def test_heartbeat_keeps_lease_alive(self, port: LeasePort) -> None:
        lease = await port.acquire("hb", "w1", ttl_seconds=0.3)
        assert lease is not None
        async with LeaseHeartbeat(port, lease, interval_seconds=0.1, ttl_seconds=0.3) as hb:
            await asyncio.sleep(0.5)
            assert hb.beats >= 3
            assert await port.acquire("hb", "w2", ttl_seconds=0.3) is None
        await port.release(hb.lease)


class RateLimiterContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, RateLimiterPort)

    async def _reserve(
        self, port: RateLimiterPort, tokens: int, *, rpm: int = 100, tpm: int = 1000, key: str = "m"
    ) -> Any:
        return await port.reserve(
            tenant_id="t",
            limiter_key=key,
            estimated_tokens=tokens,
            rpm_limit=rpm,
            tpm_limit=tpm,
            reservation_ttl_seconds=60,
        )

    async def test_tpm_admission_and_settle_refund(self, port: RateLimiterPort) -> None:
        d1 = await self._reserve(port, 600)
        assert d1.allowed and d1.reservation is not None
        assert d1.remaining_tokens == 400
        d2 = await self._reserve(port, 600)
        assert not d2.allowed and d2.reason == "tpm" and d2.retry_after_seconds > 0
        refunded = await port.settle(d1.reservation, actual_tokens=100)
        assert refunded == 500
        assert (await self._reserve(port, 600)).allowed

    async def test_rpm_limit(self, port: RateLimiterPort) -> None:
        assert (await self._reserve(port, 1, rpm=2, key="rpm")).allowed
        assert (await self._reserve(port, 1, rpm=2, key="rpm")).allowed
        d = await self._reserve(port, 1, rpm=2, key="rpm")
        assert not d.allowed and d.reason == "rpm"

    async def test_oversized_request_rejected_permanently(self, port: RateLimiterPort) -> None:
        d = await self._reserve(port, 5000, key="big")
        assert not d.allowed and d.reason == "tpm_request_too_large"

    async def test_refund_is_idempotent_and_exclusive_with_settle(self, port: RateLimiterPort) -> None:
        d = await self._reserve(port, 700, key="idem")
        assert d.reservation is not None
        assert await port.refund(d.reservation) == 700
        assert await port.refund(d.reservation) == 0
        assert await port.settle(d.reservation, actual_tokens=10) == 0
        assert (await self._reserve(port, 1000, key="idem")).allowed

    async def test_rejection_consumes_nothing(self, port: RateLimiterPort) -> None:
        d = await self._reserve(port, 900, rpm=100, key="rej2")
        assert d.allowed
        assert not (await self._reserve(port, 200, key="rej2")).allowed
        assert (await self._reserve(port, 100, key="rej2")).allowed


SCOPE = CacheScope(tenant_id="t1", acl_hash="aaa", model_version="fake/m@v1", temperature_policy="t0")


class ExactCacheContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, ExactCachePort)

    async def test_roundtrip_and_scope_isolation(self, port: ExactCachePort) -> None:
        await port.set(SCOPE, "q", "answer", ttl_seconds=60)
        assert await port.get(SCOPE, "q") == "answer"
        for change in (
            {"tenant_id": "t2"},
            {"acl_hash": "bbb"},
            {"model_version": "fake/m@v2"},
            {"temperature_policy": "t0.5"},
        ):
            assert await port.get(SCOPE.model_copy(update=change), "q") is None, change

    async def test_nocache_policy_never_stores(self, port: ExactCachePort) -> None:
        scope = SCOPE.model_copy(update={"temperature_policy": "nocache"})
        await port.set(scope, "q2", "x", ttl_seconds=60)
        assert await port.get(scope, "q2") is None


class SemanticCacheContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, SemanticCachePort)

    async def test_threshold_and_partition(self, port: SemanticCachePort) -> None:
        await port.store(SCOPE, [1.0, 0.0, 0.0], "near", ttl_seconds=60)
        assert await port.lookup(SCOPE, [0.99, 0.05, 0.0], threshold=0.95) == "near"
        assert await port.lookup(SCOPE, [0.0, 1.0, 0.0], threshold=0.95) is None
        other_acl = SCOPE.model_copy(update={"acl_hash": "zzz"})
        assert await port.lookup(other_acl, [1.0, 0.0, 0.0], threshold=0.95) is None


def chunk(cid: str, doc: str, text: str, tenant: str = "t1", emb: tuple[float, ...] | None = None) -> Chunk:
    return Chunk(chunk_id=cid, document_id=doc, tenant_id=tenant, text=text, acl=frozenset({"eng"}), embedding=emb)


class VectorStoreContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, VectorStorePort)

    async def test_search_order_tenant_isolation_upsert_delete(self, port: VectorStorePort) -> None:
        await port.upsert(
            [
                chunk("a", "d1", "x", emb=(1.0, 0.0)),
                chunk("b", "d1", "y", emb=(0.0, 1.0)),
                chunk("c", "d2", "z", tenant="t2", emb=(1.0, 0.0)),
            ]
        )
        hits = await port.search("t1", [0.9, 0.1], top_k=5)
        assert [h.chunk.chunk_id for h in hits] == ["a", "b"]
        await port.upsert([chunk("a", "d1", "x2", emb=(0.0, 1.0))])  # idempotent overwrite
        hits = await port.search("t1", [0.0, 1.0], top_k=1)
        assert hits[0].chunk.chunk_id in {"a", "b"}
        assert await port.delete_document("t1", "d1") == 2
        assert await port.search("t1", [1.0, 0.0], top_k=5) == []
        assert len(await port.search("t2", [1.0, 0.0], top_k=5)) == 1


class LexicalStoreContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, LexicalStorePort)

    async def test_bm25_ranking_and_isolation(self, port: LexicalStorePort) -> None:
        await port.index(
            [
                chunk("a", "d1", "redis lease fencing token"),
                chunk("b", "d2", "holiday calendar office"),
                chunk("c", "d3", "redis lease", tenant="t2"),
            ]
        )
        hits = await port.search("t1", "redis fencing", top_k=5)
        assert [h.chunk.chunk_id for h in hits] == ["a"]
        assert await port.delete_document("t1", "d1") == 1
        assert await port.search("t1", "redis", top_k=5) == []


class ShortTermMemoryContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, ShortTermMemoryPort)

    async def test_history_append_and_limit(self, port: ShortTermMemoryPort) -> None:
        for i in range(5):
            await port.append("s1", Message(role="user", content=f"m{i}"))
        assert [m.content for m in await port.history("s1", limit=2)] == ["m3", "m4"]

    async def test_checkpoint_fencing(self, port: ShortTermMemoryPort) -> None:
        def cp(step: int) -> AgentCheckpoint:
            return AgentCheckpoint(
                run_id="run1",
                tenant_id="t",
                step=step,
                active_agent="a",
                messages=(Message(role="user", content="hi"),),
                tool_calls_made=0,
                cost_usd=0.0,
                created_at=datetime(2026, 1, 1, tzinfo=UTC),
            )

        await port.save_checkpoint(cp(1), fencing_token=5)
        await port.save_checkpoint(cp(2), fencing_token=5)  # same owner may write repeatedly
        await port.save_checkpoint(cp(3), fencing_token=7)
        with pytest.raises(StaleFencingToken):
            await port.save_checkpoint(cp(99), fencing_token=6)
        loaded = await port.load_checkpoint("run1")
        assert loaded is not None and loaded.step == 3


class QueueContract:
    """``advance`` must move the clock the queue was built with."""

    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, QueuePort)

    async def test_fifo_visibility_ack_nack(self, port: QueuePort, advance: Advance) -> None:
        assert await port.enqueue(Job(job_id="j1", kind="k", tenant_id="t"))
        assert await port.enqueue(Job(job_id="j2", kind="k", tenant_id="t"))
        first = await port.dequeue(visibility_timeout_seconds=10)
        assert first is not None and first.job_id == "j1"
        second = await port.dequeue(visibility_timeout_seconds=10)
        assert second is not None and second.job_id == "j2"
        assert await port.dequeue(visibility_timeout_seconds=10) is None
        await advance(11)  # worker died without ack: redelivered
        again = await port.dequeue(visibility_timeout_seconds=10)
        assert again is not None and again.job_id == "j1"
        await port.ack("j1")
        await port.nack(second, delay_seconds=5)
        await advance(11)
        retried = await port.dequeue(visibility_timeout_seconds=10)
        assert retried is not None and retried.job_id == "j2" and retried.attempts == 1

    async def test_idempotency_key_dedupes(self, port: QueuePort) -> None:
        assert await port.enqueue(Job(job_id="a", kind="k", tenant_id="t", idempotency_key="same"))
        assert not await port.enqueue(Job(job_id="b", kind="k", tenant_id="t", idempotency_key="same"))


class DeadLetterContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, DeadLetterPort)

    async def test_send_list_remove(self, port: DeadLetterPort) -> None:
        await port.send(Job(job_id="x", kind="k", tenant_id="t"), "boom")
        items = await port.list()
        assert [(d.job.job_id, d.reason) for d in items] == [("x", "boom")]
        await port.remove("x")
        assert await port.list() == []


def reservation(rid: str, *, job_id: str | None = None, expires: datetime | None = None) -> Reservation:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return Reservation(
        reservation_id=rid,
        tenant_id="t",
        limiter_key="m",
        reserved_tokens=100,
        created_at=now,
        expires_at=expires or now,
        job_id=job_id,
    )


def entry(rid: str, fence: int | None = None) -> SpendLedgerEntry:
    return SpendLedgerEntry(
        entry_id=f"e-{rid}-{fence}",
        tenant_id="t",
        reservation_id=rid,
        provider="p",
        model="m",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.01,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        fencing_token=fence,
    )


class UsageLedgerContract:
    async def test_is_port(self, port: Any) -> None:
        assert isinstance(port, UsageLedgerPort)

    async def test_exactly_once_settle(self, port: UsageLedgerPort) -> None:
        await port.record_reservation(reservation("r1"))
        assert await port.settle("r1", entry("r1")) is ReservationStatus.PENDING
        assert await port.settle("r1", entry("r1")) is None
        assert len(await port.entries("t")) == 1

    async def test_expired_then_late_settle(self, port: UsageLedgerPort) -> None:
        await port.record_reservation(reservation("r2"))
        expired = await port.list_expired_pending(datetime(2026, 1, 2, tzinfo=UTC))
        assert [r.reservation_id for r in expired] == ["r2"]
        assert await port.mark("r2", ReservationStatus.EXPIRED)
        assert not await port.mark("r2", ReservationStatus.EXPIRED)
        assert await port.settle("r2", entry("r2")) is ReservationStatus.EXPIRED

    async def test_fencing_on_settle(self, port: UsageLedgerPort) -> None:
        await port.record_reservation(reservation("r3", job_id="job"))
        await port.record_reservation(reservation("r4", job_id="job"))
        assert await port.settle("r3", entry("r3", 9), fencing_token=9) is ReservationStatus.PENDING
        with pytest.raises(StaleFencingToken):
            await port.settle("r4", entry("r4", 8), fencing_token=8)
