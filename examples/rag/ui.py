import streamlit as st

from examples._shared.client import PlatformClient
from examples._shared.ui import QUESTION, citations, corpus, feedback, invalidate_evidence


def render(client: PlatformClient) -> None:
    st.title("Knowledge base")
    corpus(client)
    with st.expander("Manage documents"):
        file = st.file_uploader("Upload a document", type=["txt", "md", "html"])
        if st.button("Index file", disabled=file is None):
            st.json(client.upload(file.name, file.getvalue()))
            invalidate_evidence()
        docs = client.request("GET", "/v1/documents")
        if docs:
            names = {d["document_id"]: f"{d['source']} · {d['status']} · {d['document_id']}" for d in docs}
            selected = st.selectbox("My documents", names.keys(), format_func=names.get)
            if st.checkbox("Confirm removal", key=f"delete_{selected}") and st.button("Remove from index"):
                client.request("DELETE", f"/v1/documents/{selected}")
                invalidate_evidence()
                st.rerun()
    question = st.text_input("Question", QUESTION, max_chars=8000)
    if question != st.session_state.get("answered_question"):
        st.session_state.pop("answer", None)
    if st.button("Ask", type="primary", disabled=not question.strip()):
        st.session_state.answered_question = question
        st.session_state.answer = client.post("/v1/rag/answer", {"question": question})
    if result := st.session_state.get("answer"):
        if not result["grounded"]:
            st.warning("Insufficient citations. Verify before use.")
        st.text(result["answer"])
        citations(result)
        feedback(client, result["response_id"])
