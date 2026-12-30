"""OpenTelemetry tracer/metrics adapter. Attributes already follow ``gen_ai.*`` conventions, so
this adapter is a thin pass-through; any OTLP backend (Tempo, Honeycomb, Datadog, Arize/Phoenix)
works by pointing ``OTEL_EXPORTER_OTLP_ENDPOINT`` at it."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

from genai_platform.domain.ports.telemetry import AttrValue


class _OtelSpan:
    def __init__(self, span: Any) -> None:
        self._span = span

    def set_attribute(self, key: str, value: AttrValue) -> None:
        self._span.set_attribute(key, value)

    def record_exception(self, exc: BaseException) -> None:
        from opentelemetry.trace import Status, StatusCode

        self._span.record_exception(exc)
        self._span.set_status(Status(StatusCode.ERROR, str(exc)))


class OtelTracer:
    def __init__(self, *, service_name: str, otlp_endpoint: str | None = None) -> None:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # TODO(live-adapter): requires an OTLP collector endpoint.
        self._provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self._provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint) if otlp_endpoint else OTLPSpanExporter())
        )
        trace.set_tracer_provider(self._provider)
        self._tracer = trace.get_tracer("genai_platform")

    @contextlib.contextmanager
    def span(self, name: str, attributes: Mapping[str, AttrValue] | None = None) -> Iterator[_OtelSpan]:
        with self._tracer.start_as_current_span(name, attributes=dict(attributes or {})) as span:
            yield _OtelSpan(span)

    async def flush(self, timeout_seconds: float = 5.0) -> None:
        await asyncio.to_thread(self._provider.force_flush, int(timeout_seconds * 1000))


class OtelMetrics:
    def __init__(self, *, service_name: str) -> None:
        from opentelemetry import metrics

        self._meter = metrics.get_meter(service_name)
        self._counters: dict[str, Any] = {}
        self._hists: dict[str, Any] = {}
        self._gauges: dict[str, Any] = {}

    def increment(self, name: str, value: float = 1.0, *, tags: Mapping[str, str] | None = None) -> None:
        c = self._counters.get(name) or self._counters.setdefault(name, self._meter.create_counter(name))
        c.add(value, attributes=dict(tags or {}))

    def observe(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        h = self._hists.get(name) or self._hists.setdefault(name, self._meter.create_histogram(name))
        h.record(value, attributes=dict(tags or {}))

    def gauge(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        g = self._gauges.get(name) or self._gauges.setdefault(name, self._meter.create_gauge(name))
        g.set(value, attributes=dict(tags or {}))
