"""Google Gemini adapter (``google-genai`` SDK, imported lazily)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from google.genai.types import ContentDict

from genai_platform.adapters.outbound._text import approx_tokens
from genai_platform.domain.errors import ProviderError
from genai_platform.domain.models.messages import FinishReason, LLMChunk, LLMRequest, LLMResult, TokenUsage


class GeminiLLM:
    def __init__(self, *, api_key_env: str = "GEMINI_API_KEY") -> None:
        import os

        import google.genai as genai

        # TODO(live-adapter): requires GEMINI_API_KEY.
        self._client = genai.Client(api_key=os.environ.get(api_key_env))

    @property
    def provider(self) -> str:
        return "gemini"

    def count_tokens(self, text: str) -> int:
        return approx_tokens(text) + 1  # TODO(live-adapter): client.aio.models.count_tokens

    def _config(self, request: LLMRequest) -> tuple[list[ContentDict], Any]:  # Any: SDK accepts a dict config
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        contents: list[ContentDict] = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in request.messages
            if m.role != "system"
        ]
        cfg: dict[str, Any] = {"temperature": request.temperature, "max_output_tokens": request.max_output_tokens}
        if system:
            cfg["system_instruction"] = system
        return contents, cfg

    async def complete(self, request: LLMRequest) -> LLMResult:
        contents, cfg = self._config(request)
        try:
            resp = await self._client.aio.models.generate_content(
                model=request.model, contents=contents, config=cfg
            )  # TODO(live-adapter)
        except Exception as exc:  # SDK error hierarchy varies by version
            raise ProviderError(str(exc), provider="gemini") from exc
        um = resp.usage_metadata  # may be absent (e.g. blocked responses)
        usage = (
            TokenUsage(input_tokens=um.prompt_token_count or 0, output_tokens=um.candidates_token_count or 0)
            if um is not None
            else TokenUsage()
        )
        return LLMResult(text=resp.text or "", model=request.model, provider=self.provider, usage=usage)

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        contents, cfg = self._config(request)
        usage = TokenUsage()
        try:
            async for chunk in await self._client.aio.models.generate_content_stream(  # TODO(live-adapter)
                model=request.model, contents=contents, config=cfg
            ):
                if chunk.text:
                    yield LLMChunk(delta=chunk.text)
                if chunk.usage_metadata:
                    um = chunk.usage_metadata
                    usage = TokenUsage(
                        input_tokens=um.prompt_token_count or 0, output_tokens=um.candidates_token_count or 0
                    )
        except Exception as exc:
            raise ProviderError(str(exc), provider="gemini") from exc
        yield LLMChunk(usage=usage, finish_reason=FinishReason.STOP)
