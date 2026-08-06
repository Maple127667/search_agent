"""Corpus update outcome."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.application.indexing import IndexBuildResult
from search_agent.application.ingestion import IngestionResult


@dataclass(frozen=True, slots=True)
class CorpusUpdateResult:
    ingestions: tuple[IngestionResult, ...]
    index: IndexBuildResult
    graph_job_id: str | None = None

