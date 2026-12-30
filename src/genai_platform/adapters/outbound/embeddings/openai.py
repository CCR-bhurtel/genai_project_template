"""OpenAI embeddings via raw httpx."""

from __future__ import annotations

import os
from collections.abc import Sequence

from genai_platform.adapters.outbound.llm._errors import map_http_error


class OpenAIEmbedder:
    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        import httpx

        self._model = model
        self._dims = dimensions
        self._key_env = api_key_env
        self._client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(30.0, connect=3.0))

    @property
    def dimensions(self) -> int:
        return self._dims

    @property
    def model_version(self) -> str:
        return f"openai/{self._model}@{self._dims}"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        # TODO(live-adapter): requires OPENAI_API_KEY.
        resp = await self._client.post(
            "/embeddings",
            json={"model": self._model, "input": list(texts), "dimensions": self._dims},
            headers={"Authorization": f"Bearer {os.environ.get(self._key_env, '')}"},
        )
        if resp.status_code >= 400:
            raise map_http_error(resp.status_code, provider="openai", headers=resp.headers, body=resp.text)
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]
