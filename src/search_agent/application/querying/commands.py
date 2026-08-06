"""Online query workflow command."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.domain import Query, RetrievalPlan


@dataclass(frozen=True, slots=True)
class AskQuery:
    query: Query
    plan: RetrievalPlan | None = None
    evidence_limit: int | None = None

    def __post_init__(self) -> None:
        if self.evidence_limit is not None and self.evidence_limit < 1:
            raise ValueError("evidence_limit must be positive")

