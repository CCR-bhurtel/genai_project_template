"""Shared UI for document indexing, feedback and bounded runs."""

from pathlib import Path

import streamlit as st

from examples._shared.client import PlatformClient

QUESTION = "What is the support team's published response target?"
SAMPLE = Path(__file__).resolve().parents[1] / "rag/data/knowledge.md"


def invalidate_evidence() -> None:
    for key in ("answer", "report", "investigator", "edited"):
        st.session_state.pop(key, None)


def corpus(client: PlatformClient) -> None:
    st.caption("Queries search every document visible to this API identity. New uploads are private to it.")
    if st.button("Index sample guide"):
        result = client.upload(SAMPLE.name, SAMPLE.read_bytes())
        invalidate_evidence()
        st.text(f"{result['status']} · {result['chunks']} chunks · {result['document_id']}")


def citations(result: dict) -> None:
    for item in result["citations"]:
        st.text(f"[{item['marker']}] {item['source'] or item['document_id']} · {item['chunk_id']}")
        st.code(item["quote"], language=None, wrap_lines=True)


def feedback(client: PlatformClient, response_id: str) -> None:
    key = f"rated_{response_id}"
    if key in st.session_state:
        st.caption("Feedback saved")
        return
    with st.form(response_id):
        rating = st.radio("Was this useful?", ["up", "down"], horizontal=True)
        correction = st.text_area("Suggested correction", max_chars=8000)
        if st.form_submit_button("Save feedback"):
            client.post("/v1/feedback", {"response_id": response_id, "thumbs": rating, "correction": correction})
            st.session_state[key] = True
            st.rerun()


def agent(client: PlatformClient, name: str, task: str) -> None:
    steps = st.slider("Maximum steps", 1, 12, 5)
    cost = st.number_input("Run budget (USD)", 0.01, 2.0, 0.25)
    inputs = (task, steps, cost)
    if st.session_state.get(name + "_inputs") != inputs:
        st.session_state.pop(name, None)
    if st.button("Run", type="primary", disabled=not task.strip()):
        st.session_state.pop(name, None)
        st.session_state[name + "_inputs"] = inputs
        with st.spinner("Running tools…"):
            st.session_state[name] = client.post(
                "/v1/agents/run", {"entry_agent": name, "task": task, "max_steps": steps, "max_cost_usd": cost}
            )
    if result := st.session_state.get(name):
        st.text(
            f"{result['status']} · {result['steps']} steps · {result['tool_calls']} calls · ${result['cost_usd']:.6f}"
        )
        st.text(" → ".join(result["trajectory"]))
        if result["status"] == "completed":
            st.text(result["output"])
        else:
            st.warning(result["reason_code"] or "Run failed")
        st.caption(f"Run {result['run_id']}")
        if result["pending_approvals"]:
            st.json(result["pending_approvals"])
            if st.button("Resume after decision"):
                st.session_state[name] = client.post(f"/v1/agents/runs/{result['run_id']}/resume", {})
                st.rerun()
