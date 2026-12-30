"""Client drops the SSE connection mid-stream at the ASGI level (no TestClient shortcuts)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from genai_platform.adapters.inbound.http.fastapi.app import create_app
from genai_platform.bootstrap.lifespan import DrainState
from genai_platform.domain.models.messages import ChatRequest, Message
from genai_platform.domain.models.tenancy import Principal
from genai_platform.testing import ScriptedLLM, ScriptedTurn


async def test_asgi_disconnect_mid_stream_settles_partial_usage(make_container: Callable[..., Any]) -> None:
    words = " ".join(f"w{i}" for i in range(200))
    llm = ScriptedLLM([ScriptedTurn(text=words, chunk_delay_seconds=0.01)])
    c = await make_container(**{"llm:standard": llm})
    app = create_app(c)
    app.state.drain = DrainState()

    body = json.dumps({"messages": [{"role": "user", "content": "go"}]}).encode()
    disconnected = asyncio.Event()
    sent_body = False
    deltas = 0

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal deltas
        if message["type"] == "http.response.body" and b"event: delta" in message.get("body", b""):
            deltas += 1
            if deltas == 5:
                disconnected.set()  # user closes the tab

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/stream",
        "raw_path": b"/v1/chat/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-tenant-id", b"default"),
            (b"x-user-id", b"alice"),
            (b"x-groups", b"eng"),
        ],
        "client": ("test", 1),
        "server": ("test", 80),
        "app": app,
        "state": {},
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    await asyncio.sleep(0.05)  # let shielded settlement finish

    entries = await c.ports.ledger.entries("default")
    assert len(entries) == 1
    entry = entries[0]
    assert entry.partial and 5 <= entry.output_tokens < 200  # billed what was generated, not max_tokens
    assert llm.closed_streams == 1  # upstream provider stream released
    assert c.ports.metrics.counters["chat.client_disconnect"] == 1
    assert c.ports.metrics.counters.get("cache.exact.hit", 0) == 0
    alice = Principal(tenant_id="default", user_id="alice", groups=frozenset({"eng"}))
    resp = await c.chat.complete(alice, ChatRequest(messages=(Message(role="user", content="go"),)))
    assert not resp.cached  # the aborted response was never cached
    assert app.state.drain.inflight == 0
