"""Deterministic test doubles shared by unit, contract, chaos tests and evals.

Kept inside the package (not ``tests/``) so evals and the CLI can reuse them. Contains no
vendor SDK imports.
"""

from genai_platform.testing.clock import ManualClock
from genai_platform.testing.scripted_llm import ScriptedLLM, ScriptedTurn

__all__ = ["ManualClock", "ScriptedLLM", "ScriptedTurn"]
