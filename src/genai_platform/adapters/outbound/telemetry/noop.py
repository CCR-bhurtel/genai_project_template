"""No-op telemetry (default for local and tests)."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

from genai_platform.domain.ports.telemetry import AttrValue


class NoopSpan:
    def set_attribute(self, key: str, value: AttrValue) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None


class NoopTracer:
    @contextlib.contextmanager
    def span(self, name: str, attributes: Mapping[str, AttrValue] | None = None) -> Iterator[NoopSpan]:
        yield NoopSpan()

    async def flush(self, timeout_seconds: float = 5.0) -> None:
        return None


class NoopMetrics:
    def increment(self, name: str, value: float = 1.0, *, tags: Mapping[str, str] | None = None) -> None:
        return None

    def observe(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        return None

    def gauge(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        return None


class NoopAuditLog:
    async def write(self, event: str, *, tenant_id: str, data: Mapping[str, Any]) -> None:
        return None
