"""AWS Bedrock Converse API adapter (``aioboto3``, imported lazily)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from genai_platform.adapters.outbound._text import approx_tokens
from genai_platform.domain.errors import ProviderError, ProviderRateLimited
from genai_platform.domain.models.messages import FinishReason, LLMChunk, LLMRequest, LLMResult, TokenUsage


class BedrockLLM:
    def __init__(self, *, region: str = "us-east-1") -> None:
        import aioboto3

        # TODO(live-adapter): requires AWS credentials with bedrock:InvokeModel permission.
        self._session = aioboto3.Session()
        self._region = region

    @property
    def provider(self) -> str:
        return "aws.bedrock"

    def count_tokens(self, text: str) -> int:
        return approx_tokens(text) + 1

    def _params(self, request: LLMRequest) -> dict[str, Any]:
        return {
            "modelId": request.model,
            "system": [{"text": m.content} for m in request.messages if m.role == "system"],
            "messages": [
                {"role": m.role, "content": [{"text": m.content}]}
                for m in request.messages
                if m.role in ("user", "assistant")
            ],
            "inferenceConfig": {"maxTokens": request.max_output_tokens, "temperature": request.temperature},
        }

    def _map(self, exc: Exception) -> Exception:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        if code == "ThrottlingException":
            return ProviderRateLimited(str(exc), provider=self.provider, status_code=429)
        return ProviderError(str(exc), provider=self.provider)

    async def complete(self, request: LLMRequest) -> LLMResult:
        async with self._session.client("bedrock-runtime", region_name=self._region) as client:
            try:
                resp = await client.converse(**self._params(request))  # TODO(live-adapter)
            except Exception as exc:
                raise self._map(exc) from exc
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        u = resp["usage"]
        return LLMResult(
            text=text,
            model=request.model,
            provider=self.provider,
            usage=TokenUsage(input_tokens=u["inputTokens"], output_tokens=u["outputTokens"]),
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        async with self._session.client("bedrock-runtime", region_name=self._region) as client:
            try:
                resp = await client.converse_stream(**self._params(request))  # TODO(live-adapter)
                async for event in resp["stream"]:
                    if "contentBlockDelta" in event:
                        yield LLMChunk(delta=event["contentBlockDelta"]["delta"].get("text", ""))
                    elif "metadata" in event:
                        u = event["metadata"]["usage"]
                        yield LLMChunk(
                            usage=TokenUsage(input_tokens=u["inputTokens"], output_tokens=u["outputTokens"]),
                            finish_reason=FinishReason.STOP,
                        )
            except Exception as exc:
                raise self._map(exc) from exc
