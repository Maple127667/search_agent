"""Query planning, retrieval candidates, and fused evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from ._validation import as_utc, require_non_blank, require_ratio
from .knowledge import EvidenceView


class QueryIntent(StrEnum):
    LOOKUP = "lookup"
    EXPLAIN = "explain"
    SUMMARIZE = "summarize"
    COMPARE = "compare"
    ENUMERATE = "enumerate"
    CATALOG = "catalog"


class RetrievalRoute(StrEnum):
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    STRUCTURAL = "structural"
    MEMORY = "memory"
    GRAPH = "graph"


@dataclass(frozen=True, slots=True)
class QueryFilter:
    source_ids: tuple[str, ...] = field(default_factory=tuple)
    media_types: tuple[str, ...] = field(default_factory=tuple)
    tags: tuple[str, ...] = field(default_factory=tuple)
    modified_after: datetime | None = None
    modified_before: datetime | None = None

    def __post_init__(self) -> None:
        for field_name in ("source_ids", "media_types", "tags"):
            values = tuple(
                require_non_blank(value, f"{field_name} item")
                for value in getattr(self, field_name)
            )
            object.__setattr__(self, field_name, tuple(dict.fromkeys(values)))
        if self.modified_after is not None:
            object.__setattr__(
                self, "modified_after", as_utc(self.modified_after, "modified_after")
            )
        if self.modified_before is not None:
            object.__setattr__(
                self, "modified_before", as_utc(self.modified_before, "modified_before")
            )
        if (
            self.modified_after is not None
            and self.modified_before is not None
            and self.modified_before < self.modified_after
        ):
            raise ValueError("modified_before must not precede modified_after")


@dataclass(frozen=True, slots=True)
class Query:
    query_id: str
    text: str
    intent: QueryIntent = QueryIntent.LOOKUP
    filters: QueryFilter = field(default_factory=QueryFilter)
    conversation_turns: tuple[str, ...] = field(default_factory=tuple)
    original_text: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_id", require_non_blank(self.query_id, "query_id"))
        object.__setattr__(self, "text", require_non_blank(self.text, "text"))
        object.__setattr__(
            self,
            "conversation_turns",
            tuple(
                require_non_blank(turn, "conversation turn")
                for turn in self.conversation_turns
            ),
        )


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    routes: tuple[RetrievalRoute, ...]
    per_route_limit: int = 20
    final_limit: int = 8
    max_latency_ms: int = 2_000
    rerank: bool = True

    def __post_init__(self) -> None:
        routes = tuple(dict.fromkeys(self.routes))
        if not routes:
            raise ValueError("a retrieval plan requires at least one route")
        object.__setattr__(self, "routes", routes)
        if self.per_route_limit < 1:
            raise ValueError("per_route_limit must be positive")
        if not 1 <= self.final_limit <= self.per_route_limit * len(routes):
            raise ValueError("final_limit must fit within the route candidate budget")
        if self.max_latency_ms < 1:
            raise ValueError("max_latency_ms must be positive")


@dataclass(frozen=True, slots=True)
class Candidate:
    view: EvidenceView
    route: RetrievalRoute
    rank: int
    raw_score: float
    normalized_score: float

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("rank must be positive")
        require_ratio(self.normalized_score, "normalized_score")


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    view: EvidenceView
    score: float
    routes: tuple[RetrievalRoute, ...]
    matched_terms: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "evidence_id", require_non_blank(self.evidence_id, "evidence_id")
        )
        require_ratio(self.score, "score")
        routes = tuple(dict.fromkeys(self.routes))
        if not routes:
            raise ValueError("evidence requires at least one retrieval route")
        object.__setattr__(self, "routes", routes)
        object.__setattr__(
            self,
            "matched_terms",
            tuple(
                dict.fromkeys(
                    require_non_blank(term, "matched term") for term in self.matched_terms
                )
            ),
        )

