"""Langfuse tracer: maps ``gen_ai.*`` span attributes onto Langfuse generations."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

from genai_platform.domain.ports.telemetry import AttrValue, GenAI


class _LangfuseSpan:
    def __init__(self, obs: Any) -> None:
        self._obs = obs
        self._attrs: dict[str, AttrValue] = {}

    def set_attribute(self, key: str, value: AttrValue) -> None:
        self._attrs[key] = value

    def record_exception(self, exc: BaseException) -> None:
        self._obs.update(level="ERROR", status_message=str(exc))

    def finish(self) -> None:
        a = self._attrs
        usage = {
            k: a[src]
            for k, src in (("input", GenAI.USAGE_INPUT_TOKENS), ("output", GenAI.USAGE_OUTPUT_TOKENS))
            if src in a
        }
        self._obs.update(
            model=a.get(GenAI.RESPONSE_MODEL) or a.get(GenAI.REQUEST_MODEL),
            usage_details=usage or None,
            metadata={k: v for k, v in a.items()},
        )


class LangfuseTracer:
    def __init__(self) -> None:
        from langfuse import Langfuse

        # TODO(live-adapter): requires LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST.
        self._client = Langfuse()

    @contextlib.contextmanager
    def span(self, name: str, attributes: Mapping[str, AttrValue] | None = None) -> Iterator[_LangfuseSpan]:
        kind = "generation" if (attributes or {}).get(GenAI.OPERATION_NAME) == "chat" else "span"
        with self._client.start_as_current_observation(name=name, as_type=kind) as obs:
            s = _LangfuseSpan(obs)
            for k, v in (attributes or {}).items():
                s.set_attribute(k, v)
            try:
                yield s
            finally:
                s.finish()

    async def flush(self, timeout_seconds: float = 5.0) -> None:
        await asyncio.wait_for(asyncio.to_thread(self._client.flush), timeout=timeout_seconds)
