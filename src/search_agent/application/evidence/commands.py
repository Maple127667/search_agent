"""Input command for evidence preparation."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.retrieval import FusedCandidate
from search_agent.domain import Query


@dataclass(frozen=True, slots=True)
class PrepareEvidence:
    query: Query
    snapshot_id: str
    candidates: tuple[FusedCandidate, ...]
    limit: int = 8
    rerank: bool = True

    def __post_init__(self) -> None:
        snapshot_id = self.snapshot_id.strip()
        if not snapshot_id:
            raise ValueError("snapshot_id must not be blank")
        if self.limit < 1:
            raise ValueError("evidence limit must be positive")
        object.__setattr__(self, "snapshot_id", snapshot_id)
        object.__setattr__(self, "candidates", tuple(self.candidates))


@dataclass(frozen=True, slots=True)
class ReadDocuments:
    """Input command for document-level evidence reading."""

    query: Query
    snapshot_id: str
    candidates: tuple[FusedCandidate, ...]

    def __post_init__(self) -> None:
        snapshot_id = self.snapshot_id.strip()
        if not snapshot_id:
            raise ValueError("snapshot_id must not be blank")
        object.__setattr__(self, "snapshot_id", snapshot_id)
        object.__setattr__(self, "candidates", tuple(self.candidates))

