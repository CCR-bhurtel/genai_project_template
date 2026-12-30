"""Dependency-free parsers: plain text, markdown, HTML (stdlib ``html.parser``)."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import PurePath
from typing import ClassVar

from genai_platform.domain.models.documents import DocElement, DocElementKind, ParsedDocument, RawDocument
from genai_platform.domain.policies.markdown import parse_markdown


def _ext(filename: str | None) -> str:
    return PurePath(filename).suffix.lower() if filename else ""


def _decode(content: bytes) -> str:
    for enc in ("utf-8", "utf-16"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


def _parsed(raw: RawDocument, elements: list[DocElement], parser: str, title: str | None = None) -> ParsedDocument:
    return ParsedDocument(
        document_id=raw.document_id,
        tenant_id=raw.tenant_id,
        elements=tuple(elements),
        title=title or raw.metadata.get("title") or raw.filename,
        parser=parser,
        acl=raw.acl,
        source=raw.source or raw.filename,
        owner_id=raw.owner_id,
        metadata={**raw.metadata, "content_type": raw.content_type or ""},
    )


class PlainTextParser:
    @property
    def name(self) -> str:
        return "plain@1"

    def supports(self, content_type: str | None, filename: str | None) -> bool:
        return (content_type or "").startswith("text/plain") or _ext(filename) in (".txt", ".log", ".csv")

    async def parse(self, raw: RawDocument) -> ParsedDocument:
        text = _decode(raw.content)
        paras = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
        return _parsed(
            raw, [DocElement(kind=DocElementKind.PARAGRAPH, text=" ".join(p.split())) for p in paras], self.name
        )


class MarkdownParser:
    @property
    def name(self) -> str:
        return "markdown@1"

    def supports(self, content_type: str | None, filename: str | None) -> bool:
        return (content_type or "") in ("text/markdown", "text/x-markdown") or _ext(filename) in (".md", ".markdown")

    async def parse(self, raw: RawDocument) -> ParsedDocument:
        elements = parse_markdown(_decode(raw.content))
        title = next((e.text for e in elements if e.kind is DocElementKind.HEADING and e.level == 1), None)
        return _parsed(raw, elements, self.name, title)


class _HtmlToElements(HTMLParser):
    BLOCK: ClassVar[frozenset[str]] = frozenset({"p", "div", "section", "article", "blockquote", "br", "tr"})
    SKIP: ClassVar[frozenset[str]] = frozenset({"script", "style", "noscript", "template", "svg", "head", "iframe"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[DocElement] = []
        self.title: str | None = None
        self._buf: list[str] = []
        self._kind = DocElementKind.PARAGRAPH
        self._level = 0
        self._skip = 0
        self._in_title = False
        self._table: list[list[str]] | None = None
        self._cell: list[str] | None = None

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        if text:
            self.elements.append(DocElement(kind=self._kind, text=text, level=self._level))
        self._buf = []
        self._kind, self._level = DocElementKind.PARAGRAPH, 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self._skip += 1
            return
        if tag == "title":
            self._in_title = True
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._flush()
            self._kind, self._level = DocElementKind.HEADING, int(tag[1])
        elif tag == "li":
            self._flush()
            self._kind = DocElementKind.LIST_ITEM
        elif tag == "pre":
            self._flush()
            self._kind = DocElementKind.CODE
        elif tag == "table":
            self._flush()
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._table.append([])
        elif tag in ("td", "th") and self._table is not None:
            self._cell = []
        elif tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if tag == "title":
            self._in_title = False
        elif tag in ("td", "th") and self._table is not None and self._cell is not None:
            if self._table:
                self._table[-1].append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "table" and self._table is not None:
            rows = [r for r in self._table if r]
            if rows:
                width = max(len(r) for r in rows)
                lines = ["| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows]
                lines.insert(1, "|" + "---|" * width)
                self.elements.append(DocElement(kind=DocElementKind.TABLE, text="\n".join(lines)))
            self._table = None
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6", "li", "pre") or tag in self.BLOCK:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title = (self.title or "") + data.strip()
        elif self._cell is not None:
            self._cell.append(data)
        elif self._table is None:
            self._buf.append(data)


class HtmlParser:
    @property
    def name(self) -> str:
        return "html@1"

    def supports(self, content_type: str | None, filename: str | None) -> bool:
        return (content_type or "").startswith(("text/html", "application/xhtml")) or _ext(filename) in (
            ".html",
            ".htm",
        )

    async def parse(self, raw: RawDocument) -> ParsedDocument:
        p = _HtmlToElements()
        p.feed(_decode(raw.content))
        p.close()
        p._flush()
        return _parsed(raw, p.elements, self.name, p.title)
