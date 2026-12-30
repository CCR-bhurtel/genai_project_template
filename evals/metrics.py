"""Ranking metrics over document ids (binary relevance)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def dedupe(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def recall_at_k(relevant: Sequence[str], ranked: Sequence[str], k: int) -> float:
    rel = set(relevant)
    return len(rel & set(ranked[:k])) / len(rel) if rel else 1.0


def mrr(relevant: Sequence[str], ranked: Sequence[str]) -> float:
    rel = set(relevant)
    if not rel:
        return 1.0
    return next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)


def ndcg_at_k(relevant: Sequence[str], ranked: Sequence[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 1.0
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]
