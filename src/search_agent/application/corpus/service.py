"""Parallel source ingestion followed by one full latest-revision snapshot."""

from __future__ import annotations

import asyncio
from typing import Protocol

from search_agent.application.indexing import BuildIndex, IndexBuildResult
from search_agent.application.ingestion import IngestionResult, IngestSource
from search_agent.domain import stable_id
from search_agent.ports import Job, JobQueuePort, SnapshotPublicationPort, SourceCatalogPort

from .commands import BrowseCorpus, UpdateCorpus
from .results import CorpusOverviewResult, CorpusUpdateResult


class IngestionUseCase(Protocol):
    async def ingest(self, command: IngestSource) -> IngestionResult: ...


class IndexBuildUseCase(Protocol):
    async def build(self, command: BuildIndex) -> IndexBuildResult: ...


class CorpusService:
    def __init__(
        self,
        ingestion: IngestionUseCase,
        catalog: SourceCatalogPort,
        indexing: IndexBuildUseCase,
        jobs: JobQueuePort,
        publication: SnapshotPublicationPort,
        *,
        graph_enabled: bool,
    ) -> None:
        self._ingestion = ingestion
        self._catalog = catalog
        self._indexing = indexing
        self._jobs = jobs
        self._publication = publication
        self._graph_enabled = graph_enabled

    async def update(self, command: UpdateCorpus) -> CorpusUpdateResult:
        ingestions = await asyncio.gather(
            *(self._ingestion.ingest(source) for source in command.sources)
        )
        revisions = await self._catalog.latest_revisions()
        if not revisions:
            raise RuntimeError("catalog returned no revisions after successful ingestion")
        indexed = await self._indexing.build(
            BuildIndex(
                revisions,
                activate=command.activate,
                build_vector=command.build_vector,
            )
        )
        graph_job_id: str | None = None
        if command.enqueue_graph and command.activate and self._graph_enabled:
            graph_job_id = stable_id("job", "graph.refresh", indexed.snapshot.snapshot_id)
            await self._jobs.enqueue(
                Job(
                    graph_job_id,
                    "graph.refresh",
                    (("snapshot_id", indexed.snapshot.snapshot_id),),
                )
            )
        return CorpusUpdateResult(tuple(ingestions), indexed, graph_job_id)

    async def overview(self, command: BrowseCorpus) -> CorpusOverviewResult:
        """Return a read-only corpus listing for internal/ops browsing.

        Pagination is anchored to the active immutable snapshot, so totals and
        entries cannot mix historical revisions.
        """
        active_snapshot_id = await self._publication.active_snapshot_id()
        if active_snapshot_id is None:
            return CorpusOverviewResult(
                None, 0, 0, command.offset, command.limit, 0, None, ()
            )
        page = await self._catalog.source_summaries(
            active_snapshot_id, command.offset, command.limit
        )
        candidate_offset = command.offset + len(page.items)
        next_offset = candidate_offset if candidate_offset < page.total_sources else None
        return CorpusOverviewResult(
            active_snapshot_id=active_snapshot_id,
            total_sources=page.total_sources,
            total_nodes=page.total_nodes,
            offset=command.offset,
            limit=command.limit,
            returned_sources=len(page.items),
            next_offset=next_offset,
            sources=page.items,
        )
