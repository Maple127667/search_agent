"""Evidence preparation result and observability records."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from search_agent.application.retrieval import FusedCandidate
from search_agent.domain import Evidence


class EvidenceReadiness(StrEnum):
    READY = "ready"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    fused: FusedCandidate
    relevance: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.relevance <= 1.0:
            raise ValueError("relevance must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class EvidenceDiagnostics:
    input_count: int
    below_threshold: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    source_limited: int = 0
    reranked: bool = False
    rerank_error: str | None = None
    relevance_filtered: int = 0
    relevance_error: str | None = None


@dataclass(frozen=True, slots=True)
class PreparedEvidence:
    readiness: EvidenceReadiness
    evidence: tuple[Evidence, ...]
    diagnostics: EvidenceDiagnostics
    distinct_source_count: int
