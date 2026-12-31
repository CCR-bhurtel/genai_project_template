import streamlit as st

from examples._shared.client import PlatformClient
from examples._shared.ui import agent


def render(client: PlatformClient) -> None:
    st.title("Cost estimator")
    st.caption("Estimate model spend with a calculator-only agent. Prices are illustrative.")
    calls = st.number_input("Monthly requests", 1, 100000000, 10000)
    terms = []
    for label, count, rate in [("Input", 1200, 0.15), ("Output", 350, 0.60)]:
        left, right = st.columns(2)
        tokens = left.number_input(f"{label} tokens per call", 0, 1000000, count)
        price = right.number_input(f"{label} USD per million tokens", 0.0, 10000.0, rate, format="%.4f")
        terms.append(f"{tokens} * {price}")
    expression = f"{calls} * ({' + '.join(terms)}) / 1000000"
    st.code(expression)
    agent(client, "estimator", expression)
