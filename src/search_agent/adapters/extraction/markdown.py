"""Small, deterministic Markdown structure extractor with source offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from search_agent.domain import NodeKind, Source
from search_agent.ports import ExtractedBlock, ExtractedDocument

from .decoding import decode_text, line_number_at

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_LIST_ITEM = re.compile(r"^[ \t]*(?:[-+*]|\d+[.)])[ \t]+(.+)$")
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True, slots=True)
class _Line:
    text: str
    start: int
    end: int


class MarkdownExtractor:
    extractor_id = "builtin.markdown.v1"

    def supports(self, media_type: str, uri: str) -> bool:
        normalized = media_type.partition(";")[0].strip().lower()
        suffix = uri.lower().partition("?")[0]
        return normalized in {"text/markdown", "text/x-markdown"} or suffix.endswith(
            (".md", ".markdown")
        )

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        text, warnings = decode_text(content)
        blocks = self._parse(text)
        title = next((block.title for block in blocks if block.title), source.display_name)
        return ExtractedDocument(
            title=title,
            media_type=source.media_type,
            blocks=blocks,
            extractor_id=self.extractor_id,
            warnings=warnings,
        )

    def _parse(self, text: str) -> tuple[ExtractedBlock, ...]:
        lines = self._lines(text)
        blocks: list[ExtractedBlock] = []
        section_stack: list[str] = []
        cursor = 0
        while cursor < len(lines):
            line = lines[cursor]
            stripped = line.text.rstrip("\r\n")
            if not stripped.strip():
                cursor += 1
                continue
            heading = _HEADING.match(stripped)
            fence = _FENCE.match(stripped)
            item = _LIST_ITEM.match(stripped)
            if heading:
                level, title = len(heading.group(1)), heading.group(2).strip()
                section_stack[level - 1 :] = [title]
                text_start = line.start + heading.start(2)
                blocks.append(
                    self._block(
                        NodeKind.SECTION,
                        title,
                        line,
                        line,
                        section_stack,
                        text,
                        text_start,
                    )
                )
                cursor += 1
            elif fence:
                cursor = self._consume_fence(lines, cursor, section_stack, blocks, text, fence)
            elif item:
                text_start = line.start + item.start(1)
                blocks.append(
                    self._block(
                        NodeKind.LIST_ITEM,
                        item.group(1).strip(),
                        line,
                        line,
                        section_stack,
                        text,
                        text_start,
                    )
                )
                cursor += 1
            elif self._is_table(lines, cursor):
                cursor = self._consume_table(lines, cursor, section_stack, blocks, text)
            else:
                cursor = self._consume_paragraph(lines, cursor, section_stack, blocks, text)
        return tuple(replace(block, ordinal=ordinal) for ordinal, block in enumerate(blocks))

    @staticmethod
    def _lines(text: str) -> tuple[_Line, ...]:
        result: list[_Line] = []
        offset = 0
        for value in text.splitlines(keepends=True):
            result.append(_Line(value, offset, offset + len(value)))
            offset += len(value)
        if offset < len(text) or (text and not result):
            result.append(_Line(text[offset:], offset, len(text)))
        return tuple(result)

    def _consume_fence(
        self,
        lines: tuple[_Line, ...],
        cursor: int,
        sections: list[str],
        blocks: list[ExtractedBlock],
        text: str,
        opening: re.Match[str],
    ) -> int:
        marker = opening.group(1)
        end = cursor + 1
        while end < len(lines) and not lines[end].text.lstrip().startswith(marker[0] * len(marker)):
            end += 1
        if end == cursor + 1:
            return min(end + 1, len(lines))
        first, last = lines[cursor + 1], lines[end - 1]
        value = text[first.start : last.end].rstrip("\r\n")
        metadata = (("language", opening.group(2).strip()),) if opening.group(2).strip() else ()
        blocks.append(
            self._block(NodeKind.CODE, value, first, last, sections, text, first.start, metadata)
        )
        return min(end + 1, len(lines))

    def _consume_paragraph(
        self,
        lines: tuple[_Line, ...],
        cursor: int,
        sections: list[str],
        blocks: list[ExtractedBlock],
        text: str,
    ) -> int:
        end = cursor + 1
        while end < len(lines):
            value = lines[end].text.rstrip("\r\n")
            starts_block = (
                _HEADING.match(value) or _LIST_ITEM.match(value) or _FENCE.match(value)
            )
            if not value.strip() or starts_block:
                break
            if self._is_table(lines, end):
                break
            end += 1
        first, last = lines[cursor], lines[end - 1]
        value = text[first.start : last.end].rstrip("\r\n")
        blocks.append(self._block(NodeKind.PARAGRAPH, value, first, last, sections, text))
        return end

    def _consume_table(
        self,
        lines: tuple[_Line, ...],
        cursor: int,
        sections: list[str],
        blocks: list[ExtractedBlock],
        text: str,
    ) -> int:
        end = cursor + 2
        while end < len(lines) and "|" in lines[end].text and lines[end].text.strip():
            end += 1
        first, last = lines[cursor], lines[end - 1]
        value = text[first.start : last.end].rstrip("\r\n")
        blocks.append(self._block(NodeKind.TABLE, value, first, last, sections, text))
        return end

    @staticmethod
    def _is_table(lines: tuple[_Line, ...], cursor: int) -> bool:
        if cursor + 1 >= len(lines) or "|" not in lines[cursor].text:
            return False
        divider = lines[cursor + 1].text.strip().strip("|")
        cells = [cell.strip() for cell in divider.split("|")]
        return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)

    @staticmethod
    def _block(
        kind: NodeKind,
        value: str,
        first: _Line,
        last: _Line,
        sections: list[str],
        source_text: str,
        char_start: int | None = None,
        metadata: tuple[tuple[str, str], ...] = (),
    ) -> ExtractedBlock:
        start = first.start if char_start is None else char_start
        end = start + len(value)
        return ExtractedBlock(
            kind=kind,
            text=value,
            ordinal=0,
            section_path=tuple(sections),
            title=value if kind is NodeKind.SECTION else None,
            line_start=line_number_at(source_text, start),
            line_end=line_number_at(source_text, max(start, end - 1)),
            char_start=start,
            char_end=end,
            metadata=metadata,
        )
