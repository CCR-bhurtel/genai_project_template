"""Prometheus metrics (pull model): ``/metrics`` is served by the HTTP adapter from this registry.

Names: ``genai_`` prefix, dots -> underscores; counters get ``_total`` from the client library.
Label names are fixed by the first observation of each metric (Prometheus requires a stable
label set); later calls fill missing labels with "" and drop unknown ones.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# Histogram buckets suited to LLM latencies (seconds) and token counts alike.
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120)
_HIGH_CARDINALITY = frozenset({"user", "user_id", "request_id", "run_id", "document_id"})


def metric_name(name: str) -> str:
    return "genai_" + re.sub(r"[^a-zA-Z0-9_]", "_", name)


class PrometheusMetrics:
    def __init__(self, *, namespace_labels: Mapping[str, str] | None = None) -> None:
        from prometheus_client import CollectorRegistry

        self.registry = CollectorRegistry(auto_describe=True)
        self._metrics: dict[tuple[str, str], tuple[Any, tuple[str, ...]]] = {}
        self._const = dict(namespace_labels or {})

    def _get(self, kind: str, name: str, tags: Mapping[str, str] | None) -> Any:
        from prometheus_client import Counter, Gauge, Histogram

        key = (kind, name)
        if key not in self._metrics:
            labels = tuple(sorted(k for k in {**self._const, **(tags or {})} if k not in _HIGH_CARDINALITY))
            n = metric_name(name)
            cls: Any = {"counter": Counter, "hist": Histogram, "gauge": Gauge}[kind]
            kw: dict[str, Any] = {"registry": self.registry}
            if kind == "hist":
                kw["buckets"] = BUCKETS
            self._metrics[key] = (cls(n, name, labels, **kw), labels)
        metric, labels = self._metrics[key]
        values = {**self._const, **(tags or {})}
        return metric.labels(*[str(values.get(label, "")) for label in labels]) if labels else metric

    def increment(self, name: str, value: float = 1.0, *, tags: Mapping[str, str] | None = None) -> None:
        self._get("counter", name, tags).inc(value)

    def observe(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        self._get("hist", name, tags).observe(value)

    def gauge(self, name: str, value: float, *, tags: Mapping[str, str] | None = None) -> None:
        self._get("gauge", name, tags).set(value)

    def render(self) -> tuple[bytes, str]:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return generate_latest(self.registry), CONTENT_TYPE_LATEST
