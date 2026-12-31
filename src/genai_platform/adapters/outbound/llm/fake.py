"""Deterministic fake chat model (default for local/dev/CI). No network, no randomness.

Behaviour:
* If tools are offered and the conversation has no tool result yet, it calls the first tool
  with the last user message as its query or calculator expression. The local search team
  exercises a one-way handoff. Support prompts use extractive demo replies.
* If grounded sources (``[1] (source: ...)``) are present, it answers with the first sentence of
  source 1 and cites ``[1]``.
* Otherwise it echoes the last user message.

Failure injection (``fail_times``, ``ttft_delay_seconds``, ``chunk_delay_seconds``) supports
resilience and chaos tests.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable

from genai_platform.adapters.outbound._text import approx_tokens
from genai_platform.domain.errors import DomainError, ProviderError
from genai_platform.domain.models.messages import (
    FinishReason,
    LLMChunk,
    LLMRequest,
    LLMResult,
    TokenUsage,
    ToolCall,
)

SOURCE_RE = re.compile(r"\[1\] \(source: [^)]*\)\n(.+?)(?:\n\n\[2\]|\Z)", re.S)


class FakeLLM:
    def __init__(
        self,
        *,
        model: str = "deterministic-chat",
        fail_times: int = 0,
        error_factory: Callable[[], DomainError] | None = None,
        ttft_delay_seconds: float = 0.0,
        chunk_delay_seconds: float = 0.0,
    ) -> None:
        self.model = model
        self._fail_times = fail_times
        self._error_factory = error_factory or (lambda: ProviderError("injected 503", provider="fake", status_code=503))
        self._ttft = ttft_delay_seconds
        self._chunk_delay = chunk_delay_seconds
        self.calls = 0
        self.closed_streams = 0

    @property
    def provider(self) -> str:
        return "fake"

    def count_tokens(self, text: str) -> int:
        return approx_tokens(text)

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self._fail_times > 0:
            self._fail_times -= 1
            raise self._error_factory()

    def _respond(self, request: LLMRequest) -> tuple[str, tuple[ToolCall, ...]]:
        last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        has_tool_result = any(m.role == "tool" for m in request.messages)
        if request.tools and not has_tool_result:
            tool = request.tools[0]
            key = "expression" if tool.name == "calculator" else "query"
            return "", (ToolCall(id=f"call_{self.calls}", name=tool.name, arguments={key: last_user}),)
        if has_tool_result:
            # Exercise a one-way search -> editor graph using the actual tool results.
            if [t.name for t in request.tools] == ["search_knowledge", "handoff"]:
                targets = request.tools[-1].parameters["properties"]["agent"]["enum"]
                return "", (ToolCall(id=f"call_{self.calls}", name="handoff", arguments={"agent": targets[0]}),)
            last_tool = next(
                (m.content for m in reversed(request.messages) if m.role == "tool" and m.name != "handoff"),
                "No evidence",
            )
            if last_tool.startswith("<<untrusted_data source=tool:"):
                header, _, result = last_tool.partition("\n")
                result = result.removesuffix("<</untrusted_data>>").strip()
                if "tool:calculator" in header:
                    return f"Calculator result: {result}", ()
                if "tool:search_knowledge" in header:
                    # The fallback catalog emits plain [document-id] passages.
                    if not result.startswith(("[{", "[]")):
                        return result[:200], ()
                    try:
                        matches = json.loads(result)
                        if not matches:
                            return "No visible evidence. Please provide a relevant source.", ()
                        hit = matches[0]
                        return f"{hit['text'][:700]}\nSource: {hit['source'] or hit['chunk_id']}", ()
                    except (ValueError, TypeError, KeyError):
                        return "Search results unavailable. Try a narrower query.", ()
            return f"Based on the tool results: {last_tool[:200]}", ()
        for m in request.messages:
            if m.role == "system" and "[1] (source:" in m.content:
                match = SOURCE_RE.search(m.content)
                body = match.group(1).split("<</untrusted_data>>")[0].strip() if match else ""
                body = re.sub(r"^#+ [^\n]*\n+", "", body)
                first = body.split(". ")[0].rstrip(".")
                return f"{first}. [1]", ()
        if last_user.startswith("Draft a short support reply") and "source=evidence>>" in last_user:
            evidence = last_user.split("source=evidence>>", 1)[1].split("<</untrusted_data>>")[0].strip()
            return f"Thanks for reaching out. {evidence}", ()
        if last_user.startswith("Review the draft against the evidence"):
            return "Local simulation. Check each claim against the cited passage before sending.", ()
        return f"Echo: {last_user}", ()

    def _truncate(self, text: str, max_tokens: int) -> tuple[str, FinishReason]:
        words = text.split(" ")
        out: list[str] = []
        for w in words:
            if approx_tokens(" ".join([*out, w])) > max_tokens:
                return " ".join(out), FinishReason.LENGTH
            out.append(w)
        return text, FinishReason.STOP

    async def complete(self, request: LLMRequest) -> LLMResult:
        if self._ttft:
            await asyncio.sleep(self._ttft)
        self._maybe_fail()
        text, calls = self._respond(request)
        text, finish = self._truncate(text, request.max_output_tokens)
        usage = TokenUsage(
            input_tokens=sum(approx_tokens(m.content) + 4 for m in request.messages),
            output_tokens=approx_tokens(text) + 8 * len(calls),
        )
        return LLMResult(
            text=text,
            usage=usage,
            model=request.model,
            provider=self.provider,
            finish_reason=FinishReason.TOOL_CALLS if calls else finish,
            tool_calls=calls,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        if self._ttft:
            await asyncio.sleep(self._ttft)
        self._maybe_fail()
        text, _ = self._respond(request)
        text, finish = self._truncate(text, request.max_output_tokens)
        try:
            words = text.split(" ")
            for i, w in enumerate(words):
                if self._chunk_delay:
                    await asyncio.sleep(self._chunk_delay)
                yield LLMChunk(delta=w if i == 0 else " " + w)
            yield LLMChunk(
                usage=TokenUsage(
                    input_tokens=sum(approx_tokens(m.content) + 4 for m in request.messages),
                    output_tokens=approx_tokens(text),
                ),
                finish_reason=finish,
            )
        finally:
            self.closed_streams += 1
