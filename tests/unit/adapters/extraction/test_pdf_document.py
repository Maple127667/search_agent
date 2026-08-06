import asyncio
from io import BytesIO

import pytest
from pypdf import PdfWriter

from search_agent.adapters.extraction import PdfExtractionPolicy, PdfExtractor

from .conftest import make_source


def _text_pdf() -> bytes:
    streams = (
        b"BT /F1 12 Tf 72 720 Td (Recovery Guide) Tj 0 -20 Td "
        b"(Keep two verified backups.) Tj ET",
        b"BT /F1 12 Tf 72 720 Td (Test restoration monthly.) Tj ET",
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length "
        + str(len(streams[0])).encode()
        + b" >>\nstream\n"
        + streams[0]
        + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 7 0 R >>",
        b"<< /Length "
        + str(len(streams[1])).encode()
        + b" >>\nstream\n"
        + streams[1]
        + b"\nendstream",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload.extend(f"{number} 0 obj\n".encode())
        payload.extend(body)
        payload.extend(b"\nendobj\n")
    xref_offset = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode())
    payload.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(payload)


def test_extracts_pdf_text_with_exact_page_locators() -> None:
    source = make_source(uri="file:///examples/recovery.pdf", media_type="application/pdf")

    result = asyncio.run(PdfExtractor().extract(source, _text_pdf()))

    assert "Recovery Guide" in result.blocks[0].text
    assert [block.page_number for block in result.blocks] == [1, 2]
    assert [block.section_path for block in result.blocks] == [("Page 1",), ("Page 2",)]
    assert [block.ordinal for block in result.blocks] == [0, 1]


def test_pdf_supports_mime_or_extension_and_rejects_empty_or_scanned_pdf() -> None:
    extractor = PdfExtractor()
    assert extractor.supports("application/octet-stream", "file:///guide.PDF?raw=1")
    assert extractor.supports("application/pdf; charset=binary", "memory://guide")

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(ValueError, match="OCR is required"):
        asyncio.run(extractor.extract(make_source(uri="file:///scan.pdf"), buffer.getvalue()))


def test_pdf_rejects_password_protection_and_enforces_character_limit() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("secret")
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(ValueError, match="password-protected"):
        asyncio.run(
            PdfExtractor().extract(make_source(uri="file:///locked.pdf"), buffer.getvalue())
        )

    with pytest.raises(ValueError, match="extracted text exceeds"):
        asyncio.run(
            PdfExtractor(PdfExtractionPolicy(max_characters=5)).extract(
                make_source(uri="file:///large.pdf"), _text_pdf()
            )
        )
