"""Self-hosted vLLM via its OpenAI-compatible server."""

from __future__ import annotations

from genai_platform.adapters.outbound.llm.openai_compat import OpenAICompatibleLLM


class VLLMChat(OpenAICompatibleLLM):
    def __init__(self, *, base_url: str = "http://localhost:8000/v1", **kwargs: object) -> None:
        # TODO(live-adapter): requires a running vLLM server at base_url.
        super().__init__(base_url=base_url, api_key_env="VLLM_API_KEY", provider="vllm", **kwargs)  # type: ignore[arg-type]
