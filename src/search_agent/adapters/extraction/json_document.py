"""JSON extractor using JSON paths as stable structural locators."""

from __future__ import annotations

import json
from collections.abc import Iterator

from search_agent.domain import NodeKind, Source
from search_agent.ports import ExtractedBlock, ExtractedDocument

from .decoding import decode_text


class JsonExtractor:
    extractor_id = "builtin.json.v1"

    def supports(self, media_type: str, uri: str) -> bool:
        normalized = media_type.partition(";")[0].strip().lower()
        return normalized in {"application/json", "text/json"} or uri.lower().partition("?")[
            0
        ].endswith(".json")

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        text, warnings = decode_text(content)
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}"
            ) from error
        blocks = tuple(
            ExtractedBlock(
                kind=NodeKind.PARAGRAPH,
                text=self._render(path, leaf),
                ordinal=ordinal,
                section_path=path,
                metadata=(("json_pointer", self._pointer(path)),),
            )
            for ordinal, (path, leaf) in enumerate(self._leaves(value))
        )
        if not blocks:
            blocks = (
                ExtractedBlock(
                    kind=NodeKind.DOCUMENT,
                    text=json.dumps(value, ensure_ascii=False, separators=(",", ":")),
                    ordinal=0,
                    metadata=(("json_pointer", ""),),
                ),
            )
        return ExtractedDocument(
            title=source.display_name,
            media_type=source.media_type,
            blocks=blocks,
            extractor_id=self.extractor_id,
            warnings=warnings,
        )

    def _leaves(
        self, value: object, path: tuple[str, ...] = ()
    ) -> Iterator[tuple[tuple[str, ...], object]]:
        if isinstance(value, dict):
            for key, child in value.items():
                yield from self._leaves(child, (*path, str(key)))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from self._leaves(child, (*path, str(index)))
        else:
            yield path, value

    @staticmethod
    def _render(path: tuple[str, ...], value: object) -> str:
        label = ".".join(path) or "value"
        rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return f"{label}: {rendered}"

    @staticmethod
    def _pointer(path: tuple[str, ...]) -> str:
        escaped = (part.replace("~", "~0").replace("/", "~1") for part in path)
        return "" if not path else "/" + "/".join(escaped)
