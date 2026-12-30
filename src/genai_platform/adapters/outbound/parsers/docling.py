"""Docling smart parser (``pip install '.[docling]'``): layout analysis, reading order, tables,
OCR for scans, formulas, for PDF, DOCX, PPTX, XLSX, HTML and images.

Heavy (ML models, ~GBs; first run downloads weights), so it is opt-in
(``ingest.docling.enabled``) and best run in the ingest worker image, not the API image. The
router falls back to the light parsers for formats it is not enabled for.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from genai_platform.adapters.outbound.parsers.basic import _parsed
from genai_platform.domain.models.documents import DocElement, DocElementKind, ParsedDocument, RawDocument

DOCLING_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "text/html": ".html",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/tiff": ".tiff",
}
_LABEL_KIND = {
    "title": DocElementKind.TITLE,
    "section_header": DocElementKind.HEADING,
    "list_item": DocElementKind.LIST_ITEM,
    "code": DocElementKind.CODE,
    "caption": DocElementKind.CAPTION,
    "table": DocElementKind.TABLE,
}


class DoclingParser:
    def __init__(
        self, *, do_ocr: bool = True, do_table_structure: bool = True, formats: list[str] | None = None
    ) -> None:
        self._ocr = do_ocr
        self._tables = do_table_structure
        self._formats = set(formats or DOCLING_TYPES)
        self._converter: Any = None

    @property
    def name(self) -> str:
        return "docling@2"

    def supports(self, content_type: str | None, filename: str | None) -> bool:
        if content_type in self._formats:
            return True
        suffix = Path(filename or "").suffix.lower()
        return suffix in {DOCLING_TYPES[t] for t in self._formats if t in DOCLING_TYPES} | {".jpeg", ".tif"}

    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            opts = PdfPipelineOptions(do_ocr=self._ocr, do_table_structure=self._tables)
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
            )
        return self._converter

    async def parse(self, raw: RawDocument) -> ParsedDocument:
        suffix = DOCLING_TYPES.get(raw.content_type or "", Path(raw.filename or "doc.pdf").suffix or ".pdf")

        def convert() -> tuple[list[DocElement], str | None]:
            # TODO(live-adapter): requires `pip install docling` (downloads layout/OCR models on first use).
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"input{suffix}"
                path.write_bytes(raw.content)
                doc = self._get_converter().convert(str(path)).document
            out: list[DocElement] = []
            title: str | None = None
            for item, level in doc.iterate_items():
                label = str(getattr(item, "label", "text")).split(".")[-1].lower()
                kind = _LABEL_KIND.get(label, DocElementKind.PARAGRAPH)
                prov = getattr(item, "prov", None) or []
                page = getattr(prov[0], "page_no", None) if prov else None
                if kind is DocElementKind.TABLE:
                    text = item.export_to_markdown(doc=doc) if hasattr(item, "export_to_markdown") else ""
                else:
                    text = getattr(item, "text", "") or ""
                if not text.strip():
                    continue
                if kind is DocElementKind.TITLE and title is None:
                    title = text.strip()
                out.append(
                    DocElement(
                        kind=kind,
                        text=text,
                        level=max(1, int(level)) if kind is DocElementKind.HEADING else 0,
                        page=page,
                    )
                )
            return out, title

        elements, title = await asyncio.to_thread(convert)
        return _parsed(raw, elements, self.name, title)
