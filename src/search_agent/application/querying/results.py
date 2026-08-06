"""Full query result with stage-level observability."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.answering import AnswerResult
from search_agent.application.evidence import PreparedEvidence
from search_agent.application.retrieval import RetrievalResult


@dataclass(frozen=True, slots=True)
class StageTiming:
    retrieval_ms: float
    evidence_ms: float
    answering_ms: float
    total_ms: float

    def __post_init__(self) -> None:
        if min(self.retrieval_ms, self.evidence_ms, self.answering_ms, self.total_ms) < 0:
            raise ValueError("stage timings must be non-negative")


@dataclass(frozen=True, slots=True)
class QueryResult:
    retrieval: RetrievalResult
    prepared: PreparedEvidence
    answer: AnswerResult
    timing: StageTiming

