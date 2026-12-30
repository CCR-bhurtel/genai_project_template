"""Chunking strategies. All are deterministic and pure (except ``semantic``, which embeds).

| strategy       | best for                                                   |
|----------------|------------------------------------------------------------|
| fixed          | uniform plain text, baseline                               |
| token          | exact token budgets per chunk (model-context sensitive)    |
| recursive      | general prose: paragraphs > lines > sentences > words      |
| sentence       | FAQ / short factual text; never cuts a sentence            |
| structure      | parsed docs (docling/markdown/html): headings, tables kept |
| semantic       | topic-shifting long text: split where meaning changes      |
| parent_child   | small-to-big retrieval: match small, answer with context   |
| page           | PDFs where citations must point to a page                  |

Every chunker exposes ``fingerprint`` (strategy + parameters); it is part of the index profile,
so changing chunking marks documents stale and the reindexer rebuilds them.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from genai_platform.domain.errors import ConfigurationError
from genai_platform.domain.models.documents import DocElement, DocElementKind, ParsedDocument
from genai_platform.domain.ports.llm import EmbeddingPort

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class ChunkDraft:
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


class Chunker(Protocol):
    @property
    def fingerprint(self) -> str: ...

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]: ...


def _fp(name: str, **params: Any) -> str:
    return f"{name}:" + json.dumps(params, sort_keys=True, separators=(",", ":"))


def chunk_text(text: str, *, size: int, overlap: int) -> list[str]:
    """Character windows snapped to whitespace, with ``overlap`` characters of carry-over."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    text = " ".join(text.split())
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            end = space if space > start else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        if start > 0 and text[start - 1] != " ":
            nxt = text.find(" ", start)
            start = nxt + 1 if 0 < nxt < end else start
    return [c for c in chunks if c]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(" ".join(text.split())) if s.strip()]


def _pack(units: Sequence[str], size: int, overlap_units: int, joiner: str = " ") -> list[str]:
    """Greedily pack units up to ``size`` chars, carrying the last ``overlap_units`` units over."""
    out: list[str] = []
    cur: list[str] = []
    length = 0
    for u in units:
        if cur and length + len(u) + len(joiner) > size:
            out.append(joiner.join(cur))
            cur = cur[-overlap_units:] if overlap_units else []
            length = sum(len(x) + len(joiner) for x in cur)
        cur.append(u)
        length += len(u) + len(joiner)
    if cur:
        out.append(joiner.join(cur))
    return out


@dataclass(frozen=True)
class FixedChunker:
    size: int = 800
    overlap: int = 100

    @property
    def fingerprint(self) -> str:
        return _fp("fixed", size=self.size, overlap=self.overlap)

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        return [ChunkDraft(t) for t in chunk_text(doc.text, size=self.size, overlap=self.overlap)]


@dataclass(frozen=True)
class TokenChunker:
    count_tokens: Callable[[str], int]
    max_tokens: int = 256
    overlap_tokens: int = 32
    tokenizer_id: str = "approx"

    @property
    def fingerprint(self) -> str:
        return _fp("token", max=self.max_tokens, overlap=self.overlap_tokens, tok=self.tokenizer_id)

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        words = doc.text.split()
        out: list[ChunkDraft] = []
        start = 0
        while start < len(words):
            end, tokens = start, 0
            while end < len(words):
                t = self.count_tokens(words[end] + " ")
                if tokens + t > self.max_tokens and end > start:
                    break
                tokens += t
                end += 1
            out.append(ChunkDraft(" ".join(words[start:end])))
            if end >= len(words):
                break
            back, carried = end, 0
            while back > start + 1 and carried < self.overlap_tokens:
                back -= 1
                carried += self.count_tokens(words[back] + " ")
            start = max(back, start + 1)
        return out


@dataclass(frozen=True)
class RecursiveChunker:
    size: int = 800
    overlap: int = 100
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ")

    @property
    def fingerprint(self) -> str:
        return _fp("recursive", size=self.size, overlap=self.overlap, seps=list(self.separators))

    def _split(self, text: str, seps: Sequence[str]) -> list[str]:
        if len(text) <= self.size:
            return [text] if text.strip() else []
        if not seps:
            return chunk_text(text, size=self.size, overlap=self.overlap)
        sep, rest = seps[0], seps[1:]
        parts = [p for p in text.split(sep) if p.strip()]
        if len(parts) <= 1:
            return self._split(text, rest)
        pieces: list[str] = []
        for p in parts:
            pieces.extend(self._split(p, rest) if len(p) > self.size else [p])
        carry = 1 if self.overlap and sep in (". ", " ") else 0
        return _pack([p.strip() for p in pieces], self.size, carry, joiner=sep if sep.strip() else " ")

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        return [ChunkDraft(t.strip()) for t in self._split(doc.markdown or doc.text, self.separators)]


@dataclass(frozen=True)
class SentenceChunker:
    size: int = 600
    overlap_sentences: int = 1

    @property
    def fingerprint(self) -> str:
        return _fp("sentence", size=self.size, overlap=self.overlap_sentences)

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        return [ChunkDraft(t) for t in _pack(split_sentences(doc.text), self.size, self.overlap_sentences)]


@dataclass(frozen=True)
class StructureChunker:
    """Heading-aware: chunks never cross a section boundary, tables/code are kept whole (split by
    rows/lines only if oversized), and each chunk records its heading path (``section``) and page.
    With ``include_headings`` the path is prefixed to the text, which measurably helps retrieval."""

    size: int = 1000
    overlap: int = 100
    include_headings: bool = True

    @property
    def fingerprint(self) -> str:
        return _fp("structure", size=self.size, overlap=self.overlap, headings=self.include_headings)

    def _emit(self, out: list[ChunkDraft], body: list[str], path: list[str], page: int | None, kind: str) -> None:
        if not body:
            return
        section = " > ".join(path)
        meta = {"section": section, "block": kind}
        if page is not None:
            meta["page"] = str(page)
        prefix = f"{section}\n" if self.include_headings and section else ""
        budget = max(200, self.size - len(prefix))
        if kind in ("table", "code"):
            lines = "\n".join(body).split("\n")
            header = lines[:2] if kind == "table" and len(lines) > 2 else []
            rows = lines[len(header) :]
            for group in _pack(rows, budget - sum(len(h) + 1 for h in header), 0, joiner="\n"):
                out.append(ChunkDraft(prefix + "\n".join([*header, group]), meta))
            return
        for t in chunk_text(" ".join(body), size=budget, overlap=min(self.overlap, budget // 2)):
            out.append(ChunkDraft(prefix + t, meta))

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        out: list[ChunkDraft] = []
        path: list[str] = []
        levels: list[int] = []
        body: list[str] = []
        page: int | None = None
        for el in doc.elements:
            if el.kind in (DocElementKind.HEADING, DocElementKind.TITLE):
                self._emit(out, body, path, page, "text")
                body = []
                lvl = el.level or 1
                while levels and levels[-1] >= lvl:
                    levels.pop()
                    path.pop()
                levels.append(lvl)
                path.append(el.text.strip())
                continue
            if el.kind in (DocElementKind.TABLE, DocElementKind.CODE):
                self._emit(out, body, path, page, "text")
                body = []
                self._emit(out, [el.text], path, el.page if el.page is not None else page, el.kind.value)
                continue
            if el.page is not None and el.page != page:
                self._emit(out, body, path, page, "text")
                body = []
                page = el.page
            body.append(("- " if el.kind is DocElementKind.LIST_ITEM else "") + el.text.strip())
        self._emit(out, body, path, page, "text")
        return out


@dataclass(frozen=True)
class PageChunker:
    size: int = 2000
    overlap: int = 100

    @property
    def fingerprint(self) -> str:
        return _fp("page", size=self.size, overlap=self.overlap)

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        pages: dict[int, list[DocElement]] = {}
        for el in doc.elements:
            pages.setdefault(el.page or 1, []).append(el)
        out: list[ChunkDraft] = []
        for page, els in sorted(pages.items()):
            text = "\n".join(e.text for e in els if e.text.strip())
            out += [ChunkDraft(t, {"page": str(page)}) for t in chunk_text(text, size=self.size, overlap=self.overlap)]
        return out


@dataclass
class SemanticChunker:
    """Split between sentences where the embedding distance to the next sentence is in the top
    ``(100 - breakpoint_percentile)``% of distances; pieces are then bounded by ``min_size``/``max_size``."""

    embedder: EmbeddingPort
    breakpoint_percentile: float = 90.0
    max_size: int = 1200
    min_size: int = 200

    @property
    def fingerprint(self) -> str:
        return _fp(
            "semantic",
            p=self.breakpoint_percentile,
            max=self.max_size,
            min=self.min_size,
            emb=self.embedder.model_version,
        )

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        sentences = split_sentences(doc.text)
        if len(sentences) <= 2:
            return [ChunkDraft(" ".join(sentences))] if sentences else []
        vecs = await self.embedder.embed(sentences)
        dists = [1.0 - _cos(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]
        ordered = sorted(dists)
        cut = ordered[min(len(ordered) - 1, int(len(ordered) * self.breakpoint_percentile / 100))]
        groups: list[list[str]] = [[sentences[0]]]
        for i, d in enumerate(dists):
            current = " ".join(groups[-1])
            if (d >= cut and len(current) >= self.min_size) or len(current) + len(sentences[i + 1]) > self.max_size:
                groups.append([])
            groups[-1].append(sentences[i + 1])
        return [ChunkDraft(" ".join(g)) for g in groups if g]


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b, strict=False))
    da = sum(x * x for x in a) ** 0.5
    db = sum(y * y for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


@dataclass(frozen=True)
class ParentChildChunker:
    """Small-to-big: ``child`` chunks are embedded and searched; each carries its parent window
    (``parent_id`` / ``parent_text``) so the answer step can expand to fuller context."""

    parent: Chunker
    child_size: int = 300
    child_overlap: int = 50

    @property
    def fingerprint(self) -> str:
        return _fp("parent_child", parent=self.parent.fingerprint, size=self.child_size, overlap=self.child_overlap)

    async def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        out: list[ChunkDraft] = []
        for parent in await self.parent.split(doc):
            pid = hashlib.sha256(parent.text.encode()).hexdigest()[:16]
            for child in chunk_text(parent.text, size=self.child_size, overlap=self.child_overlap):
                out.append(ChunkDraft(child, {**parent.metadata, "parent_id": pid, "parent_text": parent.text}))
        return out


STRATEGIES = ("fixed", "token", "recursive", "sentence", "structure", "semantic", "parent_child", "page")


def build_chunker(
    strategy: str,
    *,
    size: int = 800,
    overlap: int = 100,
    max_tokens: int = 256,
    overlap_tokens: int = 32,
    semantic_percentile: float = 90.0,
    parent_strategy: str = "structure",
    parent_size: int = 1500,
    include_headings: bool = True,
    count_tokens: Callable[[str], int] | None = None,
    embedder: EmbeddingPort | None = None,
) -> Chunker:
    if strategy == "fixed":
        return FixedChunker(size, overlap)
    if strategy == "token":
        return TokenChunker(count_tokens or (lambda s: max(1, len(s) // 4)), max_tokens, overlap_tokens)
    if strategy == "recursive":
        return RecursiveChunker(size, overlap)
    if strategy == "sentence":
        return SentenceChunker(size)
    if strategy == "structure":
        return StructureChunker(size, overlap, include_headings)
    if strategy == "page":
        return PageChunker(max(size, 1000), overlap)
    if strategy == "semantic":
        if embedder is None:
            raise ConfigurationError("semantic chunking needs an embedder")
        return SemanticChunker(embedder, semantic_percentile, max_size=max(size, 400), min_size=min(200, size // 2))
    if strategy == "parent_child":
        if parent_strategy == "parent_child":
            raise ConfigurationError("parent_child cannot nest itself")
        parent = build_chunker(
            parent_strategy,
            size=parent_size,
            overlap=0,
            include_headings=include_headings,
            count_tokens=count_tokens,
            embedder=embedder,
        )
        return ParentChildChunker(parent, child_size=size, child_overlap=overlap)
    raise ConfigurationError(f"unknown chunking strategy {strategy!r} (choose from {', '.join(STRATEGIES)})")
