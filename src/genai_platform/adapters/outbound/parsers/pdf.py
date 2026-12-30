"""PDF text extraction with page numbers via ``pypdf`` (pure Python, ``pip install '.[pdf]'``).

Good for born-digital PDFs. Scanned PDFs, complex layouts and tables need the docling parser
(OCR + layout model), which the auto-router prefers when it is enabled.
"""

from __future__ import annotations

import asyncio
import io

from genai_platform.adapters.outbound.parsers.basic import _parsed
from genai_platform.domain.models.documents import DocElement, DocElementKind, ParsedDocument, RawDocument


class PdfParser:
    @property
    def name(self) -> str:
        return "pypdf@1"

    def supports(self, content_type: str | None, filename: str | None) -> bool:
        return content_type == "application/pdf" or (filename or "").lower().endswith(".pdf")

    async def parse(self, raw: RawDocument) -> ParsedDocument:
        def extract() -> tuple[list[DocElement], str | None]:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw.content))
            title = reader.metadata.title if reader.metadata and reader.metadata.title else None
            out: list[DocElement] = []
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                for para in (p.strip() for p in text.split("\n\n")):
                    if para:
                        out.append(DocElement(kind=DocElementKind.PARAGRAPH, text=" ".join(para.split()), page=i))
            return out, title

        elements, title = await asyncio.to_thread(extract)
        return _parsed(raw, elements, self.name, title)
