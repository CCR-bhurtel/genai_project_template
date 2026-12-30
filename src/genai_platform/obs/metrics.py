"""Canonical metric names (one place, so dashboards and alerts never drift from code)."""

from __future__ import annotations

from typing import Final

from genai_platform.domain.ports.telemetry import MetricsPort

AGENT_PARTIAL_STOP: Final = "agent.partial_stop"  # tag: reason (loop / budget trips)
AGENT_STALE_FENCE: Final = "agent.stale_fence_blocked"  # split-brain writes prevented
JOBS_LEASE_LOST: Final = "jobs.lease_lost"
REAPER_EXPIRED: Final = "reaper.reservations_expired"  # leaked slots recovered
REAPER_TOKENS: Final = "reaper.tokens_refunded"
CHAT_DISCONNECT: Final = "chat.client_disconnect"
USAGE_PARTIAL: Final = "usage.partial_settlements"
SETTLEMENT_FAILED: Final = "usage.settlement_failed"
RAG_ACL_DENIED: Final = "rag.acl_denied"
RAG_RERANK_FALLBACK: Final = "rag.rerank_fallback"
TTFT_SECONDS: Final = "llm.ttft_seconds"
SSE_HEARTBEATS: Final = "sse.heartbeats"


def observe_ttft(metrics: MetricsPort, seconds: float, *, provider: str, model: str) -> None:
    metrics.observe(TTFT_SECONDS, seconds, tags={"provider": provider, "model": model})
