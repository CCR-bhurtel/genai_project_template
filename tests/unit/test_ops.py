"""Operational wiring: log redaction startup, probes behind a host allowlist, Prometheus exposition
names that dashboards/alerts depend on, and LLM gateway outcome metrics."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from genai_platform.adapters.inbound.http.fastapi.app import create_app
from genai_platform.adapters.outbound.llm.fake import FakeLLM
from genai_platform.adapters.outbound.telemetry.memory import RecordingMetrics
from genai_platform.domain.models.messages import LLMRequest, Message
from genai_platform.obs.logging import Redactor, configure_logging

ROOT = Path(__file__).resolve().parents[2]
REQ = LLMRequest(messages=(Message(role="user", content="hello"),), model="x")
H = {"X-Tenant-ID": "default", "X-User-ID": "alice", "X-Groups": "eng"}


class TestLogging:
    def test_configure_logging_compiles_default_and_custom_patterns(self) -> None:
        # Regression: an inline "(?i)" in the middle of the joined alternation crashed startup.
        configure_logging(level="INFO", json=True, redact_fields=["token"], redact_patterns=[r"(?i)secret-\w+"])

    def test_redactor_scrubs_with_scoped_flags(self) -> None:
        r = Redactor(["token"], [r"(?i)internal-\d+"])
        out = r._scrub({"msg": "Bearer abc.def INTERNAL-42 mail a@b.io", "token": "x"})
        assert out == {"msg": "[REDACTED] [REDACTED] mail [REDACTED]", "token": "[REDACTED]"}


class TestProbesAndHosts:
    def test_ops_paths_bypass_trusted_hosts_but_api_does_not(self, settings_factory: Callable[..., Any]) -> None:
        s = settings_factory(http={"trusted_hosts": ["api.example.com"]})
        with TestClient(create_app(settings=s), base_url="http://10.1.2.3:8000") as pod_ip:
            assert pod_ip.get("/livez").status_code == 200  # kubelet probe by pod IP
            assert pod_ip.get("/readyz").status_code == 200
            assert pod_ip.post("/v1/chat", headers=H, json={}).status_code == 400  # host header attack
        with TestClient(create_app(settings=s), base_url="http://api.example.com") as ok:
            r = ok.post("/v1/chat", headers=H, json={"messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 200


class TestPrometheusExposition:
    def test_metric_names_used_by_alerts_are_exported(self, settings_factory: Callable[..., Any]) -> None:
        s = settings_factory(adapters={"metrics": "prometheus"})
        with TestClient(create_app(settings=s)) as client:
            client.post("/v1/chat", headers=H, json={"messages": [{"role": "user", "content": "hi"}]})
            body = client.get("/metrics").text
        for name in (
            'genai_http_requests_total{method="POST",route="/v1/chat",status="2xx"',
            "genai_http_duration_seconds_bucket",
            'genai_llm_requests_total{model="deterministic-chat",outcome="ok",provider="fake"}',
        ):
            assert name in body, name

    def test_alert_rules_reference_known_metric_prefix(self) -> None:
        rule = yaml.safe_load((ROOT / "deploy/observability/prometheusrule.yaml").read_text())
        exprs = [r["expr"] for g in rule["spec"]["groups"] for r in g["rules"]]
        assert len(exprs) >= 15 and all("genai_" in e or "up{" in e for e in exprs)


class TestGatewayMetrics:
    async def test_outcomes_ok_error_and_fallback(self, make_container: Callable[..., Any]) -> None:
        metrics = RecordingMetrics()
        c = await make_container(metrics=metrics, **{"llm:premium": FakeLLM(fail_times=10_000)})
        llm = c.gateway.resolve(requested_tier="premium", tenant_tier="premium", routing_key="k")
        assert (await llm.complete(REQ)).text.startswith("Echo")
        outcomes = [t["outcome"] for name, _, t in metrics.tagged if name == "llm.requests"]
        assert outcomes[-1] == "fallback" and any(o not in {"ok", "fallback"} for o in outcomes)
        llm = c.gateway.resolve(requested_tier=None, tenant_tier="standard", routing_key="k")
        await llm.complete(REQ)
        assert [t["outcome"] for name, _, t in metrics.tagged if name == "llm.requests"][-1] == "ok"
