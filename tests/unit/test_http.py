"""SSE streamer and FastAPI adapter: heartbeats, disconnects, drain, health, error mapping."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from genai_platform.adapters.inbound.http.fastapi.app import create_app
from genai_platform.adapters.inbound.http.fastapi.sse import sse_stream
from genai_platform.adapters.outbound.telemetry.memory import RecordingMetrics, RecordingTracer
from genai_platform.bootstrap.container import Container, build_container
from genai_platform.domain.models.messages import StreamEvent, StreamEventKind
from tests.conftest import SAMPLE_DOCS


def parse(chunks: list[str]) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for c in chunks:
        event, data = c.strip().split("\n")
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


async def events(n: int, gap: float, closed: list[bool]) -> AsyncIterator[StreamEvent]:
    try:
        for i in range(n):
            await asyncio.sleep(gap)
            yield StreamEvent(kind=StreamEventKind.DELTA, data={"text": str(i)})
        yield StreamEvent(kind=StreamEventKind.DONE, data={"finish_reason": "stop"})
    finally:
        closed.append(True)


async def never() -> bool:
    return False


class TestSSE:
    async def test_streams_and_ends_on_done(self) -> None:
        closed: list[bool] = []
        out = [c async for c in sse_stream(events(3, 0, closed), is_disconnected=never)]
        assert [e for e, _ in parse(out)] == ["delta", "delta", "delta", "done"] and closed == [True]

    async def test_heartbeats_while_idle(self) -> None:
        closed: list[bool] = []
        metrics = RecordingMetrics()
        out = [
            c
            async for c in sse_stream(
                events(1, 0.25, closed),
                is_disconnected=never,
                heartbeat_seconds=0.05,
                poll_seconds=0.02,
                metrics=metrics,
            )
        ]
        kinds = [e for e, _ in parse(out)]
        assert kinds.count("heartbeat") >= 2 and kinds[-1] == "done"
        assert metrics.counters["sse.heartbeats"] >= 2

    async def test_disconnect_closes_producer(self) -> None:
        closed: list[bool] = []
        state = {"gone": False}

        async def disconnected() -> bool:
            return state["gone"]

        out = []
        async for chunk in sse_stream(events(100, 0.01, closed), is_disconnected=disconnected, poll_seconds=0.01):
            out.append(chunk)
            if len(out) == 2:
                state["gone"] = True
        assert len(out) <= 3 and closed == [True]

    async def test_drain_emits_retryable_terminal_event(self) -> None:
        closed: list[bool] = []
        flag = {"drain": False}
        loop = asyncio.get_running_loop()
        loop.call_later(0.05, lambda: flag.__setitem__("drain", True))
        out = [
            c
            async for c in sse_stream(
                events(100, 0.2, closed), is_disconnected=never, poll_seconds=0.01, should_stop=lambda: flag["drain"]
            )
        ]
        assert parse(out)[-1] == ("error", {"code": "server_draining", "retryable": True}) and closed == [True]

    async def test_producer_exception_becomes_error_event(self) -> None:
        async def boom() -> AsyncIterator[StreamEvent]:
            yield StreamEvent(kind=StreamEventKind.DELTA, data={"text": "a"})
            raise RuntimeError("bug")

        out = [c async for c in sse_stream(boom(), is_disconnected=never)]
        assert parse(out)[-1][0] == "error"


@pytest.fixture
def client(settings_factory: Callable[..., Any]) -> Iterator[TestClient]:
    async def factory() -> Container:
        return await build_container(
            settings_factory(), overrides={"tracer": RecordingTracer(), "metrics": RecordingMetrics()}
        )

    with TestClient(create_app(container_factory=factory)) as c:
        yield c


H = {"X-Tenant-ID": "default", "X-User-ID": "alice", "X-Groups": "eng"}


class TestHttp:
    def test_health_and_drain(self, client: TestClient) -> None:
        assert client.get("/livez").json() == {"status": "alive"}
        r = client.get("/readyz")
        assert r.status_code == 200 and r.json()["status"] == "ready"
        client.app.state.drain.start()  # type: ignore[attr-defined]
        assert client.get("/readyz").status_code == 503
        assert client.get("/livez").status_code == 200  # alive while draining

    def test_chat_json_and_request_id(self, client: TestClient) -> None:
        r = client.post(
            "/v1/chat", headers={**H, "X-Request-ID": "req-1"}, json={"messages": [{"role": "user", "content": "hi"}]}
        )
        assert r.status_code == 200 and r.json()["text"] == "Echo: hi"
        assert r.headers["x-request-id"] == "req-1"

    def test_chat_sse(self, client: TestClient) -> None:
        with client.stream(
            "POST", "/v1/chat/stream", headers=H, json={"messages": [{"role": "user", "content": "stream me"}]}
        ) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            body = "".join(r.iter_text())
        kinds = [e for e, _ in parse([b + "\n\n" for b in body.strip().split("\n\n")])]
        assert kinds[-2:] == ["usage", "done"]

    def test_ingest_then_grounded_rag_with_acl(self, client: TestClient) -> None:
        for d in SAMPLE_DOCS[:3]:
            r = client.post(
                "/v1/ingest", headers=H, json={"document_id": d.document_id, "text": d.text, "acl": sorted(d.acl)}
            )
            assert r.status_code == 200
        r = client.post("/v1/rag/answer", headers=H, json={"question": "How do redis leases stop stale writers?"})
        body = r.json()
        assert body["grounded"] and body["citations"][0]["document_id"] == "runbook-redis"
        assert "acl_denied" not in body
        r = client.post(
            "/v1/rag/answer",
            headers={**H, "X-Groups": "sales", "X-User-ID": "bob"},
            json={"question": "redis lease fencing token"},
        )
        assert all(c["document_id"] != "runbook-redis" for c in r.json()["citations"])

    def test_agent_run_sync_and_async(self, client: TestClient) -> None:
        r = client.post(
            "/v1/agents/run", headers=H, json={"task": "what is the office holiday policy?", "max_steps": 4}
        )
        assert r.status_code == 200 and r.json()["status"] in {"completed", "partial_stopped"}
        r = client.post(
            "/v1/agents/run", headers=H, json={"task": "later", "async_mode": True, "idempotency_key": "k1"}
        )
        assert r.status_code == 202 and r.json()["queued"]
        r = client.post(
            "/v1/agents/run", headers=H, json={"task": "later", "async_mode": True, "idempotency_key": "k1"}
        )
        assert r.json()["queued"] is False

    def test_quota_maps_to_429_with_retry_after(self, settings_factory: Callable[..., Any]) -> None:
        async def factory() -> Container:
            s = settings_factory(tenants={"default": {"tenant_id": "default", "rpm": 1}})
            return await build_container(s)

        with TestClient(create_app(container_factory=factory)) as c:
            body = {"messages": [{"role": "user", "content": "x"}], "temperature": 1.0}
            assert c.post("/v1/chat", headers=H, json=body).status_code == 200
            r = c.post("/v1/chat", headers=H, json=body)
            assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
            assert r.json()["error"]["code"] == "quota_exceeded"

    def test_validation_and_unknown_tenant(self, client: TestClient, settings_factory: Callable[..., Any]) -> None:
        assert client.post("/v1/chat", headers=H, json={"messages": []}).status_code == 422

        async def factory() -> Container:
            return await build_container(settings_factory(auth={"default_tenant": None}))

        with TestClient(create_app(container_factory=factory)) as c:
            r = c.post(
                "/v1/chat", headers={"X-Tenant-ID": "ghost"}, json={"messages": [{"role": "user", "content": "x"}]}
            )
            assert r.status_code == 403

    def test_jwt_mode_refuses_header_identity(
        self, settings_factory: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_JWT_SECRET", "x" * 32)
        jwt_cfg = {
            "issuer": "https://idp.test/",
            "audience": ["genai"],
            "algorithms": ["HS256"],
            "hs256_secret_env": "TEST_JWT_SECRET",
        }

        async def factory() -> Container:
            return await build_container(settings_factory(auth={"mode": "jwt", "jwt": jwt_cfg}))

        with TestClient(create_app(container_factory=factory)) as c:
            assert (
                c.post("/v1/chat", headers=H, json={"messages": [{"role": "user", "content": "x"}]}).status_code == 401
            )


def test_private_documents_and_support_workflow(client: TestClient) -> None:
    bob = {**H, "X-User-ID": "bob"}
    body = {"document_id": "support", "text": "Support responds in one business day."}
    assert client.post("/v1/ingest", headers=H, json=body).is_success
    assert client.get("/v1/documents/support", headers=H).json()["owner_id"] == "alice"
    for queued in (False, True):
        assert client.post("/v1/ingest", headers=bob, json={**body, "async_mode": queued}).status_code == 403
    route = "/v1/workflows/support"
    question = {"question": "When does support respond?"}
    assert client.post(route, headers=H, json={"question": "  "}).status_code == 422
    result = client.post(route, headers=H, json=question).json()
    assert result["status"] == "needs_review" and result["citations"] and result["usage"]["input_tokens"] > 0
    assert "hits" not in result and "acl_denied" not in result
    denied = client.post(route, headers=bob, json=question).json()
    assert denied["status"] == "insufficient_evidence" and not denied["draft"]
    assert not denied["citations"] and denied["usage"]["input_tokens"] == 0


def test_cache_preserves_case_and_whitespace(client: TestClient) -> None:
    for value in ("ID AbC", "ID abc", "ID  abc"):
        response = client.post("/v1/chat", headers=H, json={"messages": [{"role": "user", "content": value}]})
        assert response.json()["text"] == "Echo: " + value


def test_binary_upload_survives_queue(client: TestClient) -> None:
    from genai_platform.application.jobs.leased_runner import JobOutcome
    from workers.agent_worker import make_runner
    from workers.ingest_worker import handlers

    result = client.post(
        "/v1/documents",
        headers=H,
        files={"file": ("test.txt", "Hello world".encode("utf-16"))},
        data={"async_mode": "true"},
    )
    assert result.status_code == 202
    container = client.app.state.container
    runner = make_runner(container, handlers(container), "test-worker")
    assert client.portal.call(runner.run_once) == JobOutcome.ACKED
    assert client.get("/v1/documents", headers=H).json()[0]["chunk_count"] == 1


def test_async_idempotency_is_per_user(client: TestClient) -> None:
    data = {"task": "calculate", "async_mode": True, "idempotency_key": "request-1"}
    for user, queued in [("alice", True), ("alice", False), ("bob", True)]:
        response = client.post("/v1/agents/run", headers={**H, "X-User-ID": user}, json=data)
        assert response.json()["queued"] is queued
    assert client.post("/v1/agents/run", headers=H, json={**data, "entry_agent": "missing"}).status_code == 404
