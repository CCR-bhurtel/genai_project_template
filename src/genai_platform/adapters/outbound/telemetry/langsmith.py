"""LangSmith tracer: each span becomes a run (``llm`` for chat operations, ``chain`` otherwise)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

from genai_platform.domain.ports.telemetry import AttrValue, GenAI


class _LangSmithSpan:
    def __init__(self, run: Any) -> None:
        self._run = run
        self.attrs: dict[str, AttrValue] = {}
        self.error: str | None = None

    def set_attribute(self, key: str, value: AttrValue) -> None:
        self.attrs[key] = value

    def record_exception(self, exc: BaseException) -> None:
        self.error = str(exc)


class LangSmithTracer:
    def __init__(self, *, project: str = "genai-platform") -> None:
        from langsmith import Client
        from langsmith.run_trees import RunTree

        # TODO(live-adapter): requires LANGSMITH_API_KEY.
        self._client = Client()
        self._RunTree = RunTree
        self._project = project

    @contextlib.contextmanager
    def span(self, name: str, attributes: Mapping[str, AttrValue] | None = None) -> Iterator[_LangSmithSpan]:
        kind = "llm" if (attributes or {}).get(GenAI.OPERATION_NAME) == "chat" else "chain"
        run = self._RunTree(name=name, run_type=kind, inputs={}, project_name=self._project, client=self._client)
        s = _LangSmithSpan(run)
        s.attrs.update(attributes or {})
        try:
            yield s
        finally:
            run.end(outputs={}, error=s.error, metadata=dict(s.attrs))
            run.post()

    async def flush(self, timeout_seconds: float = 5.0) -> None:
        await asyncio.wait_for(asyncio.to_thread(self._client.flush), timeout=timeout_seconds)
