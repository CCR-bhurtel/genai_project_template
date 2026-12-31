"""Run from the repository root with python -m streamlit run examples/app.py."""

import streamlit as st

from examples._shared.client import PlatformClient, PlatformError
from examples.complex_genai import ui as support
from examples.multi_agent import ui as team
from examples.rag import ui as knowledge
from examples.simple_genai import ui as chat
from examples.single_agent import ui as estimator

PAGES = {
    "Chat": chat.render,
    "Knowledge base": knowledge.render,
    "Cost estimator": estimator.render,
    "Research team": team.render,
    "Support desk": support.render,
}

st.set_page_config(page_title="GenAI workspace", layout="centered")
st.sidebar.title("GenAI workspace")
page = st.sidebar.radio("Application", list(PAGES))
st.sidebar.caption("Local defaults use a deterministic model. Restarting the local API clears its index.")
try:
    client = PlatformClient()
    if st.sidebar.button("Check API"):
        st.sidebar.json(client.request("GET", "/readyz"))
    PAGES[page](client)
except PlatformError as exc:
    st.error(str(exc))
