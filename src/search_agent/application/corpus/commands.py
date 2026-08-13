"""Batch source update command."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.ingestion import IngestSource

MAX_OVERVIEW_PAGE_SIZE = 500


@dataclass(frozen=True, slots=True)
class BrowseCorpus:
    offset: int = 0
    limit: int = 100

    def __post_init__(self) -> None:
        if self.offset < 0:
            raise ValueError("corpus overview offset must be non-negative")
        if not 1 <= self.limit <= MAX_OVERVIEW_PAGE_SIZE:
            raise ValueError(
                f"corpus overview limit must be within [1, {MAX_OVERVIEW_PAGE_SIZE}]"
            )


@dataclass(frozen=True, slots=True)
class UpdateCorpus:
    sources: tuple[IngestSource, ...]
    build_vector: bool = True
    activate: bool = True
    enqueue_graph: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", tuple(self.sources))
        if not self.sources:
            raise ValueError("corpus update requires at least one source")
        uris = [source.uri for source in self.sources]
        if len(uris) != len(set(uris)):
            raise ValueError("corpus update source URIs must be unique")
