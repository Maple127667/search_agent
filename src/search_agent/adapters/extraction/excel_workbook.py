"""Cell-addressable extraction for modern Excel OOXML workbooks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from io import BytesIO
from typing import cast

from openpyxl import load_workbook
from openpyxl.cell.cell import Cell, MergedCell
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from search_agent.domain import NodeKind, Source
from search_agent.ports import ExtractedBlock, ExtractedDocument

from .archive_safety import validate_ooxml_archive


@dataclass(frozen=True, slots=True)
class ExcelExtractionPolicy:
    max_sheets: int = 256
    max_scanned_cells: int = 2_000_000
    max_non_empty_cells: int = 500_000
    max_characters: int = 20_000_000
    target_block_characters: int = 1_200


@dataclass(frozen=True, slots=True)
class _RenderedRow:
    row_number: int
    min_column: int
    max_column: int
    text: str
    formula_count: int
    non_empty_cells: int


class ExcelExtractor:
    extractor_id = "builtin.excel.v1"
    _MEDIA_TYPES = frozenset(
        {
            "application/vnd.ms-excel.sheet.macroenabled.12",
            "application/vnd.ms-excel.template.macroenabled.12",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.template",
        }
    )
    _SUFFIXES = (".xlsx", ".xlsm", ".xltx", ".xltm")

    def __init__(self, policy: ExcelExtractionPolicy | None = None) -> None:
        self._policy = policy or ExcelExtractionPolicy()

    def supports(self, media_type: str, uri: str) -> bool:
        normalized = media_type.partition(";")[0].strip().lower()
        suffix = uri.lower().partition("?")[0]
        return normalized in self._MEDIA_TYPES or suffix.endswith(self._SUFFIXES)

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        validate_ooxml_archive(
            content,
            document_label="Excel workbook",
            required_member="xl/workbook.xml",
        )
        try:
            workbook = load_workbook(
                BytesIO(content),
                read_only=False,
                data_only=False,
                keep_links=False,
            )
        except Exception as error:
            raise ValueError(f"invalid Excel workbook: {error}") from error

        try:
            worksheets = cast(list[Worksheet], workbook.worksheets)
            return self._extract_workbook(source, worksheets, workbook.properties.title)
        finally:
            workbook.close()

    def _extract_workbook(
        self,
        source: Source,
        worksheets: list[Worksheet],
        workbook_title: str | None,
    ) -> ExtractedDocument:
        if len(worksheets) > self._policy.max_sheets:
            raise ValueError("invalid Excel workbook: sheet count exceeds safety limit")

        blocks: list[ExtractedBlock] = []
        warnings: list[str] = []
        total_scanned_cells = 0
        total_non_empty_cells = 0
        total_characters = 0
        for sheet in worksheets:
            sheet_cells = sheet.max_row * sheet.max_column
            total_scanned_cells += sheet_cells
            if total_scanned_cells > self._policy.max_scanned_cells:
                raise ValueError("invalid Excel workbook: used cell range exceeds safety limit")

            rows = [rendered for row in sheet.iter_rows() if (rendered := self._render_row(row))]
            if not rows:
                warnings.append(f"Excel sheet {sheet.title!r} contains no values and was skipped")
                continue

            blocks.append(
                ExtractedBlock(
                    kind=NodeKind.SECTION,
                    text=sheet.title,
                    ordinal=len(blocks),
                    section_path=(sheet.title,),
                    title=sheet.title,
                    metadata=(("sheet_state", sheet.sheet_state),),
                )
            )
            if sheet.sheet_state != "visible":
                warnings.append(
                    f"Excel sheet {sheet.title!r} is {sheet.sheet_state} but was indexed"
                )

            group: list[_RenderedRow] = []
            for row in rows:
                if group and (
                    row.row_number > group[-1].row_number + 1
                    or self._group_size(group) + len(row.text)
                    > self._policy.target_block_characters
                ):
                    total_characters += self._append_group(blocks, sheet, group)
                    group = []
                group.append(row)
                total_non_empty_cells += row.non_empty_cells
                if total_non_empty_cells > self._policy.max_non_empty_cells:
                    raise ValueError(
                        "invalid Excel workbook: non-empty cell count exceeds safety limit"
                    )
            if group:
                total_characters += self._append_group(blocks, sheet, group)
            if total_characters > self._policy.max_characters:
                raise ValueError("invalid Excel workbook: extracted text exceeds safety limit")

        title = (workbook_title or "").strip() or source.display_name
        return ExtractedDocument(
            title=title,
            media_type=source.media_type,
            blocks=tuple(blocks),
            extractor_id=self.extractor_id,
            warnings=tuple(warnings),
        )

    @classmethod
    def _render_row(cls, cells: tuple[Cell | MergedCell, ...]) -> _RenderedRow | None:
        rendered: list[str] = []
        non_empty_columns: list[int] = []
        non_empty_rows: list[int] = []
        formula_count = 0
        for cell in cells:
            value = cls._render_value(cell.value)
            if value is None or cell.row is None or cell.column is None:
                continue
            rendered.append(f"{cell.coordinate}: {value}")
            non_empty_columns.append(cell.column)
            non_empty_rows.append(cell.row)
            if cell.data_type == "f":
                formula_count += 1
        if not rendered:
            return None
        return _RenderedRow(
            row_number=min(non_empty_rows),
            min_column=min(non_empty_columns),
            max_column=max(non_empty_columns),
            text=" | ".join(rendered),
            formula_count=formula_count,
            non_empty_cells=len(rendered),
        )

    @staticmethod
    def _render_value(value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, datetime | date | time):
            return value.isoformat()
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        text = str(value).strip()
        return text or None

    @staticmethod
    def _group_size(rows: list[_RenderedRow]) -> int:
        return sum(len(row.text) + 1 for row in rows)

    @staticmethod
    def _append_group(
        blocks: list[ExtractedBlock], sheet: Worksheet, rows: list[_RenderedRow]
    ) -> int:
        row_start = rows[0].row_number
        row_end = rows[-1].row_number
        column_start = min(row.min_column for row in rows)
        column_end = max(row.max_column for row in rows)
        cell_range = (
            f"{get_column_letter(column_start)}{row_start}:"
            f"{get_column_letter(column_end)}{row_end}"
        )
        text = "\n".join(row.text for row in rows)
        blocks.append(
            ExtractedBlock(
                kind=NodeKind.TABLE,
                text=text,
                ordinal=len(blocks),
                section_path=(sheet.title, cell_range),
                metadata=(
                    ("cell_range", cell_range),
                    ("formula_count", str(sum(row.formula_count for row in rows))),
                    ("sheet", sheet.title),
                ),
            )
        )
        return len(text)
