"""Deterministic feature-hashing embeddings (signed hashing trick, L2-normalized).

Lexically similar texts get similar vectors, which is enough for retrieval evals and tests.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence

from genai_platform.adapters.outbound._text import terms


class HashingEmbedder:
    def __init__(self, dimensions: int = 256) -> None:
        self._dims = dimensions

    @property
    def dimensions(self) -> int:
        return self._dims

    @property
    def model_version(self) -> str:
        return f"hashing-v1-{self._dims}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dims
        toks = terms(text)
        feats = toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            vec[h % self._dims] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]
