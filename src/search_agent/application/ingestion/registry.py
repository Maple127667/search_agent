"""Deterministic extractor selection without vendor-specific imports."""

from __future__ import annotations

from collections.abc import Iterable

from search_agent.ports import ExtractorPort

from .errors import UnsupportedSourceError


class ExtractorRegistry:
    def __init__(self, extractors: Iterable[ExtractorPort]) -> None:
        self._extractors = tuple(extractors)
        extractor_ids = [extractor.extractor_id for extractor in self._extractors]
        if len(extractor_ids) != len(set(extractor_ids)):
            raise ValueError("extractor identifiers must be unique")

    def select(self, media_type: str, uri: str) -> ExtractorPort:
        for extractor in self._extractors:
            if extractor.supports(media_type, uri):
                return extractor
        raise UnsupportedSourceError(f"no extractor supports {media_type!r} at {uri!r}")

