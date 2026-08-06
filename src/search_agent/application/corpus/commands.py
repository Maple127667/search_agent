"""Batch source update command."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.ingestion import IngestSource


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

