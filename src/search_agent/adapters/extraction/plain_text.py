"""Paragraph-preserving plain-text extraction."""

from __future__ import annotations

import re

from search_agent.domain import NodeKind, Source
from search_agent.ports import ExtractedBlock, ExtractedDocument

from .decoding import decode_text, line_number_at

_PARAGRAPH = re.compile(r"\S(?:.*?\S)?(?=(?:\r?\n){2,}|\r?\n?\Z)", re.DOTALL)


class PlainTextExtractor:
    extractor_id = "builtin.plain-text.v1"
    _MEDIA_TYPES = frozenset({"text/plain", "text/csv", "text/tab-separated-values"})

    def supports(self, media_type: str, uri: str) -> bool:
        normalized = media_type.partition(";")[0].strip().lower()
        suffix = uri.lower().partition("?")[0]
        return normalized in self._MEDIA_TYPES or suffix.endswith((".txt", ".csv", ".tsv"))

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        text, warnings = decode_text(content)
        blocks = tuple(
            ExtractedBlock(
                kind=NodeKind.PARAGRAPH,
                text=match.group(0),
                ordinal=ordinal,
                line_start=line_number_at(text, match.start()),
                line_end=line_number_at(text, max(match.start(), match.end() - 1)),
                char_start=match.start(),
                char_end=match.end(),
            )
            for ordinal, match in enumerate(_PARAGRAPH.finditer(text))
        )
        return ExtractedDocument(
            title=source.display_name,
            media_type=source.media_type,
            blocks=blocks,
            extractor_id=self.extractor_id,
            warnings=warnings,
        )
