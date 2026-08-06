import asyncio
from io import BytesIO

import pytest
from docx import Document

from search_agent.adapters.extraction import DocxExtractionPolicy, DocxExtractor
from search_agent.domain import NodeKind

from .conftest import make_source


def _docx_bytes() -> bytes:
    document = Document()
    document.core_properties.title = "Operations Manual"
    document.add_heading("Recovery", level=1)
    document.add_paragraph("Keep two verified backups.")
    document.add_paragraph("Test restoration monthly", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Copy"
    table.cell(0, 1).text = "Region"
    table.cell(1, 0).text = "A"
    table.cell(1, 1).text = "East"
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_extracts_docx_body_order_headings_lists_and_tables() -> None:
    extractor = DocxExtractor()
    source = make_source(
        uri="file:///examples/manual.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    result = asyncio.run(extractor.extract(source, _docx_bytes()))

    assert result.title == "Operations Manual"
    assert [block.kind for block in result.blocks] == [
        NodeKind.SECTION,
        NodeKind.PARAGRAPH,
        NodeKind.LIST_ITEM,
        NodeKind.TABLE,
    ]
    assert [block.ordinal for block in result.blocks] == list(range(4))
    assert all(block.section_path == ("Recovery",) for block in result.blocks)
    assert result.blocks[-1].text == "Copy\tRegion\nA\tEast"
    assert dict(result.blocks[-1].metadata) == {
        "columns": "2",
        "rows": "2",
        "table_index": "1",
    }
    assert all(block.page_number is None for block in result.blocks)
    assert any("page numbers are unavailable" in warning for warning in result.warnings)


def test_docx_supports_mime_or_extension_and_rejects_malformed_archives() -> None:
    extractor = DocxExtractor()

    assert extractor.supports("application/octet-stream", "file:///manual.DOCX?download=1")
    assert extractor.supports(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "memory://1"
    )
    with pytest.raises(ValueError, match="malformed OOXML"):
        asyncio.run(extractor.extract(make_source(uri="file:///bad.docx"), b"not-a-zip"))


def test_docx_enforces_character_limit() -> None:
    document = Document()
    document.add_paragraph("too long")
    buffer = BytesIO()
    document.save(buffer)
    extractor = DocxExtractor(DocxExtractionPolicy(max_characters=3))

    with pytest.raises(ValueError, match="extracted text exceeds"):
        asyncio.run(extractor.extract(make_source(uri="file:///large.docx"), buffer.getvalue()))
