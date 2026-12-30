"""Hybrid retrieval entry point.

Reciprocal Rank Fusion is owned by the application layer
(``application.use_cases.retrieval.rrf_fuse``) so that *any* ``VectorStorePort`` can be fused
with *any* ``LexicalStorePort`` and the fusion logic is tested once. Select hybrid mode with
``rag.retrieval.mode: hybrid`` in ``configs/rag.yaml``.
"""

from genai_platform.application.use_cases.retrieval import Retriever, rrf_fuse

__all__ = ["Retriever", "rrf_fuse"]
