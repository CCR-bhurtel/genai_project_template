import streamlit as st

from examples._shared.client import PlatformClient
from examples._shared.ui import QUESTION, citations, corpus


def render(client: PlatformClient) -> None:
    st.title("Support desk")
    st.caption("Retrieve evidence, draft a reply and review it. Nothing is sent to the customer.")
    corpus(client)
    question = st.text_area("Support ticket", QUESTION, max_chars=8000)
    if question != st.session_state.get("reviewed_ticket"):
        st.session_state.pop("report", None)
    if st.button("Prepare reply", type="primary", disabled=not question.strip()):
        with st.spinner("Checking evidence and reviewing the reply…"):
            st.session_state.reviewed_ticket = question
            st.session_state.report = client.post("/v1/workflows/support", {"question": question})
            st.session_state.pop("edited", None)
    if report := st.session_state.get("report"):
        st.subheader("Evidence")
        st.text(report["evidence"])
        citations(report)
        if report["status"] == "needs_review":
            st.subheader("Reviewer notes")
            st.text(report["review"])
            reply = st.text_area("Edit before export", report["draft"], height=220, key="edited")
            st.download_button("Download reply", reply, "reply.txt", mime="text/plain")
        else:
            st.warning("No complete draft. Check evidence and generation limits.")
        with st.expander("Usage and prompt versions"):
            st.json({k: report[k] for k in ("status", "usage", "prompt_refs")})
