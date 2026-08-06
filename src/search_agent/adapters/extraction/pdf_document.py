"""Page-addressable text extraction for digitally generated PDF documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO

from pypdf import PageObject, PdfReader
from pypdf.errors import PdfReadError

from search_agent.domain import NodeKind, Source
from search_agent.ports import ExtractedBlock, ExtractedDocument

_PARAGRAPH = re.compile(r"\S(?:.*?\S)?(?=(?:\r?\n){2,}|\Z)", re.DOTALL)


@dataclass(frozen=True, slots=True)
class PdfExtractionPolicy:
    max_file_bytes: int = 50_000_000
    max_pages: int = 2_000
    max_characters: int = 20_000_000


class PdfExtractor:
    extractor_id = "builtin.pdf.v1"

    def __init__(self, policy: PdfExtractionPolicy | None = None) -> None:
        self._policy = policy or PdfExtractionPolicy()

    def supports(self, media_type: str, uri: str) -> bool:
        normalized = media_type.partition(";")[0].strip().lower()
        suffix = uri.lower().partition("?")[0]
        return normalized == "application/pdf" or suffix.endswith(".pdf")

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        if not content:
            raise ValueError("invalid PDF: file is empty")
        if len(content) > self._policy.max_file_bytes:
            raise ValueError(
                f"invalid PDF: file exceeds {self._policy.max_file_bytes} byte safety limit"
            )
        try:
            reader = PdfReader(BytesIO(content), strict=False)
        except (PdfReadError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"invalid PDF: {error}") from error
        if reader.is_encrypted:
            try:
                decrypted = bool(reader.decrypt(""))
            except (PdfReadError, TypeError, ValueError):
                decrypted = False
            if not decrypted:
                raise ValueError("invalid PDF: password-protected files are unsupported")
        try:
            page_count = len(reader.pages)
        except (PdfReadError, TypeError, ValueError) as error:
            raise ValueError(f"invalid PDF: {error}") from error

        if page_count > self._policy.max_pages:
            raise ValueError("invalid PDF: page count exceeds safety limit")

        blocks: list[ExtractedBlock] = []
        warnings: list[str] = []
        total_characters = 0
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = self._page_text(page)
            except Exception as error:
                warnings.append(f"PDF page {page_number} could not be extracted: {error}")
                continue
            page_blocks = self._page_blocks(page_text, page_number, len(blocks))
            if not page_blocks:
                warnings.append(
                    f"PDF page {page_number} has no extractable text; OCR may be required"
                )
                continue
            blocks.extend(page_blocks)
            total_characters += sum(len(block.text) for block in page_blocks)
            if total_characters > self._policy.max_characters:
                raise ValueError("invalid PDF: extracted text exceeds safety limit")

        if not blocks:
            raise ValueError("PDF contains no extractable text; OCR is required for scanned pages")
        return ExtractedDocument(
            title=self._title(reader, source.display_name),
            media_type=source.media_type,
            blocks=tuple(blocks),
            extractor_id=self.extractor_id,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _page_text(page: PageObject) -> str:
        try:
            value = page.extract_text(extraction_mode="layout")
        except (TypeError, NotImplementedError):
            value = page.extract_text()
        return (value or "").replace("\x00", "").strip()

    @staticmethod
    def _page_blocks(
        page_text: str, page_number: int, starting_ordinal: int
    ) -> tuple[ExtractedBlock, ...]:
        blocks: list[ExtractedBlock] = []
        for match in _PARAGRAPH.finditer(page_text):
            value = match.group(0).strip()
            if not value:
                continue
            line_start = page_text.count("\n", 0, match.start()) + 1
            line_end = line_start + value.count("\n")
            blocks.append(
                ExtractedBlock(
                    kind=NodeKind.PARAGRAPH,
                    text=value,
                    ordinal=starting_ordinal + len(blocks),
                    section_path=(f"Page {page_number}",),
                    page_number=page_number,
                    line_start=line_start,
                    line_end=line_end,
                    metadata=(("page_text_block", str(len(blocks) + 1)),),
                )
            )
        return tuple(blocks)

    @staticmethod
    def _title(reader: PdfReader, fallback: str) -> str:
        metadata = reader.metadata
        if metadata is not None:
            title = (metadata.title or "").strip()
            if title:
                return title
        return fallback
