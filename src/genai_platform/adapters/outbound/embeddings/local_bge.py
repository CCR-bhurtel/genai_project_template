"""Local BGE embeddings via sentence-transformers (CPU/GPU; no API key, needs model weights)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence


class LocalBGEEmbedder:
    def __init__(self, *, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        # TODO(live-adapter): downloads model weights on first use.
        self._model_name = model
        self._model = SentenceTransformer(model)
        self._dims = int(self._model.get_sentence_embedding_dimension())

    @property
    def dimensions(self) -> int:
        return self._dims

    @property
    def model_version(self) -> str:
        return f"local/{self._model_name}"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = await asyncio.to_thread(self._model.encode, list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]
