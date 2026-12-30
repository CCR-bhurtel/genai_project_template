"""Markdown -> structural elements. Used for text ingestion and for reindexing from the normalized
markdown stored in the document registry (``ParsedDocument.markdown`` round-trips through here)."""

from __future__ import annotations

import re

from genai_platform.domain.models.documents import DocElement, DocElementKind

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_PAGE = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->$")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")


def parse_markdown(text: str) -> list[DocElement]:
    elements: list[DocElement] = []
    page: int | None = None
    para: list[str] = []
    table: list[str] = []
    code: list[str] | None = None

    def flush_para() -> None:
        if para:
            elements.append(
                DocElement(kind=DocElementKind.PARAGRAPH, text=" ".join(s.strip() for s in para), page=page)
            )
            para.clear()

    def flush_table() -> None:
        if table:
            elements.append(DocElement(kind=DocElementKind.TABLE, text="\n".join(table), page=page))
            table.clear()

    for line in text.replace("\r\n", "\n").split("\n"):
        if code is not None:
            if line.strip().startswith("```"):
                elements.append(DocElement(kind=DocElementKind.CODE, text="\n".join(code), page=page))
                code = None
            else:
                code.append(line)
            continue
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para()
            flush_table()
            code = []
            continue
        if m := _PAGE.match(stripped):
            flush_para()
            flush_table()
            page = int(m.group(1))
            continue
        if _TABLE_ROW.match(line):
            flush_para()
            table.append(stripped)
            continue
        flush_table()
        if not stripped:
            flush_para()
            continue
        if m := _HEADING.match(stripped):
            flush_para()
            elements.append(
                DocElement(kind=DocElementKind.HEADING, text=m.group(2).strip(), level=len(m.group(1)), page=page)
            )
            continue
        if m := _LIST.match(line):
            flush_para()
            elements.append(DocElement(kind=DocElementKind.LIST_ITEM, text=m.group(1).strip(), page=page))
            continue
        para.append(stripped)
    if code is not None:
        elements.append(DocElement(kind=DocElementKind.CODE, text="\n".join(code), page=page))
    flush_para()
    flush_table()
    return elements
