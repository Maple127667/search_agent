"""Retrieval-facing fused candidates and component diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from search_agent.domain import EvidenceView, Query, RetrievalPlan, RetrievalRoute


class RouteStatus(StrEnum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    ERROR = "error"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    view: EvidenceView
    score: float
    routes: tuple[RetrievalRoute, ...]
    route_ranks: tuple[tuple[RetrievalRoute, int], ...]

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("fused score must be between 0 and 1")
        if not self.routes:
            raise ValueError("fused candidate requires at least one route")
        if any(rank < 1 for _, rank in self.route_ranks):
            raise ValueError("route ranks must be positive")


@dataclass(frozen=True, slots=True)
class RouteDiagnostic:
    route: RetrievalRoute
    status: RouteStatus
    candidate_count: int
    duration_ms: float
    error: str | None = None

    def __post_init__(self) -> None:
        if self.candidate_count < 0:
            raise ValueError("candidate_count must be non-negative")
        if self.duration_ms < 0:
            raise ValueError("duration_ms must be non-negative")


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query: Query
    plan: RetrievalPlan
    snapshot_id: str
    candidates: tuple[FusedCandidate, ...]
    diagnostics: tuple[RouteDiagnostic, ...] = field(default_factory=tuple)
    total_duration_ms: float = 0.0

