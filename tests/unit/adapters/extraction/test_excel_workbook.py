import asyncio
from io import BytesIO

import pytest
from openpyxl import Workbook

from search_agent.adapters.extraction import ExcelExtractionPolicy, ExcelExtractor
from search_agent.domain import NodeKind

from .conftest import make_source


def _workbook_bytes() -> bytes:
    workbook = Workbook()
    workbook.properties.title = "Warehouse Data"
    sheet = workbook.active
    sheet.title = "Inventory"
    sheet.append(["Item", "Count", "Restock"])
    sheet.append(["Backup drive", 2, "=B2<3"])
    sheet.append([])
    sheet.append(["Owner", "Operations"])
    hidden = workbook.create_sheet("Bias Data")
    hidden.sheet_state = "hidden"
    hidden.append(["Preference", "Accuracy first"])
    buffer = BytesIO()
    workbook.save(buffer)
    workbook.close()
    return buffer.getvalue()


def test_extracts_excel_sheets_formulas_and_cell_ranges() -> None:
    source = make_source(
        uri="file:///examples/warehouse.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    result = asyncio.run(ExcelExtractor().extract(source, _workbook_bytes()))

    assert result.title == "Warehouse Data"
    assert [block.kind for block in result.blocks] == [
        NodeKind.SECTION,
        NodeKind.TABLE,
        NodeKind.TABLE,
        NodeKind.SECTION,
        NodeKind.TABLE,
    ]
    assert result.blocks[1].section_path == ("Inventory", "A1:C2")
    assert "C2: =B2<3" in result.blocks[1].text
    assert dict(result.blocks[1].metadata)["formula_count"] == "1"
    assert result.blocks[2].section_path == ("Inventory", "A4:B4")
    assert result.blocks[-1].section_path == ("Bias Data", "A1:B1")
    assert any("is hidden but was indexed" in warning for warning in result.warnings)


def test_excel_supports_modern_mime_or_extension_and_rejects_bad_archive() -> None:
    extractor = ExcelExtractor()
    assert extractor.supports("application/octet-stream", "file:///data.XLSX?raw=1")
    assert extractor.supports(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "memory://data"
    )
    assert not extractor.supports("application/vnd.ms-excel", "file:///legacy.xls")
    with pytest.raises(ValueError, match="malformed OOXML"):
        asyncio.run(extractor.extract(make_source(uri="file:///bad.xlsx"), b"not-a-zip"))


def test_excel_rejects_inflated_used_range() -> None:
    workbook = Workbook()
    workbook.active["A100"] = "far away"
    buffer = BytesIO()
    workbook.save(buffer)
    workbook.close()

    extractor = ExcelExtractor(ExcelExtractionPolicy(max_scanned_cells=50))
    with pytest.raises(ValueError, match="used cell range exceeds"):
        asyncio.run(extractor.extract(make_source(uri="file:///wide.xlsx"), buffer.getvalue()))
