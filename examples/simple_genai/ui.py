import streamlit as st

from examples._shared.client import PlatformClient
from examples._shared.ui import feedback


def render(client: PlatformClient) -> None:
    st.title("Chat")
    st.caption("The last ten exchanges are sent with each message.")
    history = st.session_state.setdefault("history", [])
    if st.button("New conversation"):
        history.clear()
        st.session_state.pop("last_turn", None)
    for message in history:
        st.chat_message(message["role"]).text(message["content"])
    if prompt := st.chat_input("Ask a question", max_chars=8000):
        user = {"role": "user", "content": prompt}
        st.chat_message("user").text(prompt)
        meta = {}
        answer = ""
        slot = st.chat_message("assistant").empty()
        for delta in client.stream([*history[-20:], user], meta):
            answer += delta
            slot.text(answer)
        if meta["finish_reason"] != "stop":
            st.warning("Incomplete answer. This turn was excluded from history.")
            return
        history.extend([user, {"role": "assistant", "content": answer}])
        st.session_state.last_turn = meta
    if meta := st.session_state.get("last_turn"):
        with st.expander("Response details and feedback"):
            st.json(meta)
            feedback(client, meta["response_id"])
