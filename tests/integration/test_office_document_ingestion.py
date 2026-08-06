import asyncio
from io import BytesIO

from docx import Document
from openpyxl import Workbook

from search_agent.application.indexing import BuildIndex, IndexBuildStatus
from search_agent.application.ingestion import IngestionStatus, IngestSource
from search_agent.bootstrap import (
    AppSettings,
    FeatureSettings,
    ModelSettings,
    StorageSettings,
    build_container,
)
from search_agent.domain import SourceKind


def _docx() -> bytes:
    document = Document()
    document.add_heading("Recovery", level=1)
    document.add_paragraph("Keep two verified backups.")
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf() -> bytes:
    stream = b"BT /F1 12 Tf 72 720 Td (Retention period is 30 days.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref_offset = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode())
    payload.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return bytes(payload)


def _xlsx() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Inventory"
    sheet.append(["Item", "Count"])
    sheet.append(["Backup drive", 2])
    buffer = BytesIO()
    workbook.save(buffer)
    workbook.close()
    return buffer.getvalue()


def test_container_ingests_and_indexes_docx_pdf_and_excel(tmp_path) -> None:
    settings = AppSettings(
        StorageSettings(str(tmp_path / "office.sqlite")),
        ModelSettings("https://models.example/v1", "secret"),
        FeatureSettings(semantic=False, graph=False, rerank=False),
    )
    sources = (
        (
            "file:///examples/recovery.docx",
            "Recovery handbook",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            _docx(),
        ),
        ("file:///examples/retention.pdf", "Retention policy", "application/pdf", _pdf()),
        (
            "file:///examples/inventory.xlsx",
            "Inventory",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            _xlsx(),
        ),
    )

    with build_container(settings) as container:
        results = tuple(
            asyncio.run(
                container.ingestion.ingest(
                    IngestSource(uri, name, media_type, SourceKind.FILE, content)
                )
            )
            for uri, name, media_type, content in sources
        )
        indexed = asyncio.run(
            container.indexing.build(
                BuildIndex(tuple(result.revision for result in results), build_vector=False)
            )
        )

    assert all(result.status is IngestionStatus.CREATED for result in results)
    assert results[0].nodes[0].locator.section_path == ("Recovery",)
    assert results[1].nodes[0].locator.page_number == 1
    assert results[2].nodes[1].locator.section_path == ("Inventory", "A1:B2")
    assert indexed.status is IndexBuildStatus.BUILT
    assert indexed.node_count == sum(len(result.nodes) for result in results)
