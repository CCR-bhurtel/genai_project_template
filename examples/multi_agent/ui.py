import streamlit as st

from examples._shared.client import PlatformClient
from examples._shared.ui import QUESTION, agent, corpus


def render(client: PlatformClient) -> None:
    st.title("Research team")
    st.caption("An investigator searches the index and can hand evidence to a tool-free editor.")
    corpus(client)
    task = st.text_area("Customer question", QUESTION, max_chars=500)
    agent(client, "investigator", task)
