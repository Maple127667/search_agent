"""Corpus update outcome."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.indexing import IndexBuildResult
from search_agent.application.ingestion import IngestionResult
from search_agent.ports import SourceSummary

__all__ = ["CorpusOverviewResult", "CorpusUpdateResult"]


@dataclass(frozen=True, slots=True)
class CorpusUpdateResult:
    ingestions: tuple[IngestionResult, ...]
    index: IndexBuildResult
    graph_job_id: str | None = None


@dataclass(frozen=True, slots=True)
class CorpusOverviewResult:
    """Read-only corpus listing for internal/ops browsing."""

    active_snapshot_id: str | None
    total_sources: int
    total_nodes: int
    offset: int
    limit: int
    returned_sources: int
    next_offset: int | None
    sources: tuple[SourceSummary, ...]

