"""Cohere embeddings (``cohere`` SDK, imported lazily)."""

from __future__ import annotations

import os
from collections.abc import Sequence


class CohereEmbedder:
    def __init__(
        self, *, model: str = "embed-english-v3.0", dimensions: int = 1024, api_key_env: str = "COHERE_API_KEY"
    ) -> None:
        import cohere

        self._client = cohere.AsyncClientV2(api_key=os.environ.get(api_key_env))  # TODO(live-adapter)
        self._model = model
        self._dims = dimensions

    @property
    def dimensions(self) -> int:
        return self._dims

    @property
    def model_version(self) -> str:
        return f"cohere/{self._model}"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        resp = await self._client.embed(
            texts=list(texts), model=self._model, input_type="search_document", embedding_types=["float"]
        )  # TODO(live-adapter)
        return [list(v) for v in resp.embeddings.float_]
