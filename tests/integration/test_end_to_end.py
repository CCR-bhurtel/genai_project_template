"""End-to-end with deterministic adapters: HTTP -> queue -> worker handlers -> ledger/audit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi.testclient import TestClient

from genai_platform.adapters.inbound.cli.main import main as cli_main
from genai_platform.adapters.inbound.http.fastapi.app import create_app
from genai_platform.adapters.outbound.telemetry.memory import RecordingAuditLog, RecordingMetrics, RecordingTracer
from genai_platform.application.jobs.leased_runner import JobOutcome
from genai_platform.bootstrap.container import Container, build_container
from genai_platform.domain.ports.telemetry import GenAI
from tests.conftest import CONFIG_DIR, SAMPLE_DOCS
from workers.agent_worker import make_runner
from workers.dispatch import shared_handlers
from workers.reconciliation_worker import relay_outbox, run_audit

H = {"X-Tenant-ID": "default", "X-User-ID": "alice", "X-Groups": "eng"}


def test_async_ingest_and_agent_jobs_processed_by_workers(settings_factory: Callable[..., Any]) -> None:
    holder: dict[str, Container] = {}

    async def factory() -> Container:
        holder["c"] = await build_container(
            settings_factory(),
            overrides={"tracer": RecordingTracer(), "metrics": RecordingMetrics(), "audit": RecordingAuditLog()},
        )
        return holder["c"]

    with TestClient(create_app(container_factory=factory)) as client:
        for d in SAMPLE_DOCS[:3]:
            r = client.post(
                "/v1/ingest",
                headers=H,
                json={"document_id": d.document_id, "text": d.text, "acl": sorted(d.acl), "async_mode": True},
            )
            assert r.status_code == 202
        r = client.post("/v1/agents/run", headers=H, json={"task": "how do redis leases work?", "async_mode": True})
        run_id = r.json()["run_id"]
        c = holder["c"]

        async def drive() -> None:
            runner = make_runner(c, shared_handlers(c), "w-1")
            outcomes = [await runner.run_once() for _ in range(4)]
            assert outcomes == [JobOutcome.ACKED] * 4
            assert await runner.run_once() is None
            assert await relay_outbox(c, _noop_publish) == 3  # document.indexed events

            async def usage(start, end):
                assert start < end and end.hour == 0
                return {tenant: 0.0 for tenant in c.settings.tenants}

            assert await run_audit(c, usage) == 0

        client.portal.call(drive)  # type: ignore[union-attr]

        audit = c.ports.audit
        assert isinstance(audit, RecordingAuditLog)
        [(event, _tenant, data)] = audit.events
        assert event == "agent.run.finished" and data["run_id"] == run_id and data["status"] == "completed"
        tracer = c.ports.tracer
        assert isinstance(tracer, RecordingTracer)
        chat_spans = [s for s in tracer.spans if s.attributes.get(GenAI.OPERATION_NAME) == "invoke_agent"]
        assert chat_spans and all(s.ended for s in tracer.spans)

        r = client.post("/v1/rag/answer", headers=H, json={"question": "redis lease fencing token"})
        assert r.json()["grounded"]


async def _noop_publish(event) -> None:
    return None


def test_cli_validate_config(monkeypatch: Any, capsys: Any) -> None:
    monkeypatch.setenv("GENAI_CONFIG_DIR", str(CONFIG_DIR))
    assert cli_main(["--env", "prod", "validate-config"]) == 0
    assert "OK: environment=prod" in capsys.readouterr().out
    monkeypatch.setenv("GENAI__ADAPTERS__VECTOR", "faiss")
    assert cli_main(["validate-config"]) == 1
