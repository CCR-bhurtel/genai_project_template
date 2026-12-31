"""Drive Streamlit against a real, ephemeral HTTP server with local adapters."""

import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from genai_platform.adapters.inbound.http.fastapi.app import create_app


@pytest.fixture
def workspace(settings_factory, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    for key in ("BEARER_TOKEN", "TENANT", "USER", "GROUPS"):
        monkeypatch.delenv("GENAI_EXAMPLE_" + key, raising=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        monkeypatch.setenv("GENAI_API_URL", f"http://127.0.0.1:{sock.getsockname()[1]}")
        server = uvicorn.Server(uvicorn.Config(create_app(settings=settings_factory()), log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.025)
            assert server.started
            yield testing.AppTest.from_file(
                str(Path(__file__).resolve().parents[2] / "examples/app.py"), default_timeout=15
            ).run()
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def test_workspace(workspace):
    app = workspace

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception and not app.error

    click("Check API")
    app.chat_input[0].set_value("Hello").run()
    assert app.session_state["history"][-1]["content"] == "Echo: Hello"
    click("Save feedback")
    assert app.session_state["rated_" + app.session_state["last_turn"]["response_id"]]
    app.sidebar.radio[0].set_value("Support desk").run()
    click("Prepare reply")
    assert app.session_state["report"]["status"] == "insufficient_evidence"
    app.sidebar.radio[0].set_value("Knowledge base").run()
    click("Index sample guide")
    click("Ask")
    assert app.session_state["answer"]["citations"][0]["source"] == "knowledge.md"
    app.sidebar.radio[0].set_value("Cost estimator").run()
    click("Run")
    assert "3.9" in app.session_state["estimator"]["output"]
    app.number_input[0].set_value(500).run()
    assert "estimator" not in app.session_state
    app.sidebar.radio[0].set_value("Research team").run()
    click("Run")
    assert app.session_state["investigator"]["trajectory"] == [
        "investigator:search_knowledge",
        "investigator:handoff",
        "editor:final",
    ]
    app.sidebar.radio[0].set_value("Support desk").run()
    click("Prepare reply")
    report = app.session_state["report"]
    assert report["status"] == "needs_review"
    assert "one business day" in report["draft"] and report["review"]
