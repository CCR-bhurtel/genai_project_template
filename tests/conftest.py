"""Shared fixtures: manual clock, fully in-memory container builder, principals."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from genai_platform.adapters.outbound.telemetry.memory import RecordingMetrics, RecordingTracer
from genai_platform.bootstrap.container import Container, build_container
from genai_platform.bootstrap.settings import Settings, load_settings
from genai_platform.domain.models.rag import Document
from genai_platform.domain.models.tenancy import Principal
from genai_platform.testing import ManualClock

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

# Deterministic, fast settings for tests: tiny backoffs, short deadlines.
TEST_OVERRIDES: dict[str, Any] = {
    "resilience": {
        "retry": {"base_delay_seconds": 0.001, "max_delay_seconds": 0.01},
        "circuit_breaker": {"failure_threshold": 3, "recovery_seconds": 30},
    },
    "timeouts": {"ttft_seconds": 2, "read_seconds": 2, "total_seconds": 5},
    "adapters": {"eval_store": "memory"},
    # Legacy loop tests bind ad-hoc tools on AgentSpec without registering them. Governance tests
    # (test_tools_governance.py) turn deny_unknown back on.
    "tools": {"deny_unknown": False},
}


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def settings_factory() -> Callable[..., Settings]:
    from genai_platform.bootstrap.settings import deep_merge

    def make(**overrides: Any) -> Settings:
        return load_settings(CONFIG_DIR, env="local", overrides=deep_merge(TEST_OVERRIDES, overrides))

    return make


@pytest.fixture
def make_container(settings_factory: Callable[..., Settings]) -> Callable[..., Awaitable[Container]]:
    async def make(*, settings: Settings | None = None, clock: Any = None, **ports: Any) -> Container:
        ports.setdefault("tracer", RecordingTracer())
        ports.setdefault("metrics", RecordingMetrics())
        return await build_container(settings or settings_factory(), clock=clock, overrides=ports)

    return make


@pytest.fixture
def alice() -> Principal:
    return Principal(tenant_id="default", user_id="alice", groups=frozenset({"eng"}))


@pytest.fixture
def bob() -> Principal:
    return Principal(tenant_id="default", user_id="bob", groups=frozenset({"sales"}))


SAMPLE_DOCS = [
    Document(
        document_id="runbook-redis",
        tenant_id="default",
        acl=frozenset({"eng"}),
        text="Redis leases use a TTL with heartbeat renewal. A fencing token blocks stale writers. "
        "Release uses compare-and-delete in Lua.",
    ),
    Document(
        document_id="pricing-2026",
        tenant_id="default",
        acl=frozenset({"sales"}),
        text="Enterprise pricing is 40 dollars per seat per month. Discounts require VP approval.",
    ),
    Document(
        document_id="handbook",
        tenant_id="default",
        acl=frozenset({"tenant:default"}),
        text="The office is closed on public holidays. Expense reports are due monthly.",
    ),
    Document(
        document_id="other-tenant-secret",
        tenant_id="acme",
        acl=frozenset({"eng"}),
        text="Acme Redis leases secret runbook: fencing token rotation schedule.",
    ),
]
