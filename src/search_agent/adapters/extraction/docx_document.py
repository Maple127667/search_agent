"""Structure-preserving DOCX extraction without pretending flow layout has page numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO

from docx import Document
from docx.document import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from search_agent.domain import NodeKind, Source
from search_agent.ports import ExtractedBlock, ExtractedDocument

from .archive_safety import validate_ooxml_archive

_HEADING_STYLE = re.compile(r"^heading\s+([1-9])$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class DocxExtractionPolicy:
    max_blocks: int = 100_000
    max_table_cells: int = 500_000
    max_characters: int = 20_000_000


class DocxExtractor:
    extractor_id = "builtin.docx.v1"
    _MEDIA_TYPES = frozenset(
        {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.ms-word.document.macroenabled.12",
        }
    )

    def __init__(self, policy: DocxExtractionPolicy | None = None) -> None:
        self._policy = policy or DocxExtractionPolicy()

    def supports(self, media_type: str, uri: str) -> bool:
        normalized = media_type.partition(";")[0].strip().lower()
        suffix = uri.lower().partition("?")[0]
        return normalized in self._MEDIA_TYPES or suffix.endswith((".docx", ".docm"))

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        validate_ooxml_archive(
            content,
            document_label="DOCX",
            required_member="word/document.xml",
        )
        try:
            document = Document(BytesIO(content))
        except Exception as error:
            raise ValueError(f"invalid DOCX: {error}") from error

        blocks, extraction_warnings = self._extract_blocks(document)
        title = self._document_title(document, source.display_name, blocks)
        warnings = list(extraction_warnings)
        if document.inline_shapes:
            warnings.append(
                f"DOCX contains {len(document.inline_shapes)} inline image(s); "
                "image OCR is not enabled"
            )
        warnings.append("DOCX page numbers are unavailable because the format stores flow content")
        return ExtractedDocument(
            title=title,
            media_type=source.media_type,
            blocks=tuple(blocks),
            extractor_id=self.extractor_id,
            warnings=tuple(warnings),
        )

    def _extract_blocks(
        self, document: DocxDocument
    ) -> tuple[list[ExtractedBlock], tuple[str, ...]]:
        blocks: list[ExtractedBlock] = []
        warnings: list[str] = []
        sections: list[str] = []
        paragraph_index = 0
        table_index = 0
        total_cells = 0
        total_characters = 0

        for item in document.iter_inner_content():
            block: ExtractedBlock | None = None
            if isinstance(item, Paragraph):
                paragraph_index += 1
                text = item.text.strip()
                if not text:
                    continue
                style_name = item.style.name if item.style is not None else ""
                heading = _HEADING_STYLE.match(style_name)
                if heading:
                    level = int(heading.group(1))
                    sections[level - 1 :] = [text]
                    kind = NodeKind.SECTION
                    title = text
                else:
                    kind = (
                        NodeKind.LIST_ITEM
                        if self._is_list(item, style_name)
                        else NodeKind.PARAGRAPH
                    )
                    title = None
                block = ExtractedBlock(
                    kind=kind,
                    text=text,
                    ordinal=len(blocks),
                    section_path=tuple(sections),
                    title=title,
                    metadata=(
                        ("paragraph_index", str(paragraph_index)),
                        ("style", style_name or "Normal"),
                    ),
                )
            elif isinstance(item, Table):
                table_index += 1
                rendered_rows: list[str] = []
                for row in item.rows:
                    total_cells += len(row.cells)
                    if total_cells > self._policy.max_table_cells:
                        raise ValueError("invalid DOCX: table cell count exceeds safety limit")
                    values = [self._clean_cell(cell.text) for cell in row.cells]
                    if any(values):
                        rendered_rows.append("\t".join(values))
                if rendered_rows:
                    text = "\n".join(rendered_rows)
                    block = ExtractedBlock(
                        kind=NodeKind.TABLE,
                        text=text,
                        ordinal=len(blocks),
                        section_path=tuple(sections),
                        metadata=(
                            ("columns", str(max((len(row.cells) for row in item.rows), default=0))),
                            ("rows", str(len(item.rows))),
                            ("table_index", str(table_index)),
                        ),
                    )
                else:
                    warnings.append(f"DOCX table {table_index} contains no text and was skipped")

            if block is None:
                continue
            blocks.append(block)
            total_characters += len(block.text)
            if len(blocks) > self._policy.max_blocks:
                raise ValueError("invalid DOCX: block count exceeds safety limit")
            if total_characters > self._policy.max_characters:
                raise ValueError("invalid DOCX: extracted text exceeds safety limit")
        return blocks, tuple(warnings)

    @staticmethod
    def _is_list(paragraph: Paragraph, style_name: str) -> bool:
        if "list" in style_name.casefold():
            return True
        properties = paragraph._p.pPr
        return properties is not None and properties.numPr is not None

    @staticmethod
    def _clean_cell(value: str) -> str:
        return " ".join(value.replace("\t", " ").split())

    @staticmethod
    def _document_title(
        document: DocxDocument,
        fallback: str,
        blocks: list[ExtractedBlock],
    ) -> str:
        core_title = (document.core_properties.title or "").strip()
        if core_title:
            return core_title
        return next((block.title for block in blocks if block.title), fallback)
