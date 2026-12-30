"""Mirror spans to several backends at once (e.g. OTel + Langfuse during a vendor migration)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator, Mapping, Sequence

from genai_platform.domain.ports.telemetry import AttrValue, SpanPort, TracerPort


class _FanoutSpan:
    def __init__(self, spans: Sequence[SpanPort]) -> None:
        self._spans = spans

    def set_attribute(self, key: str, value: AttrValue) -> None:
        for s in self._spans:
            s.set_attribute(key, value)

    def record_exception(self, exc: BaseException) -> None:
        for s in self._spans:
            s.record_exception(exc)


class FanoutTracer:
    def __init__(self, tracers: Sequence[TracerPort]) -> None:
        self._tracers = list(tracers)

    @contextlib.contextmanager
    def span(self, name: str, attributes: Mapping[str, AttrValue] | None = None) -> Iterator[_FanoutSpan]:
        with contextlib.ExitStack() as stack:
            spans = [stack.enter_context(t.span(name, attributes)) for t in self._tracers]
            yield _FanoutSpan(spans)

    async def flush(self, timeout_seconds: float = 5.0) -> None:
        await asyncio.gather(*(t.flush(timeout_seconds) for t in self._tracers), return_exceptions=True)
