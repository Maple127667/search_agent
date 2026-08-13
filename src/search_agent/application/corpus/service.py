"""Parallel source ingestion followed by one full latest-revision snapshot."""

from __future__ import annotations

import asyncio
from typing import Protocol

from search_agent.application.indexing import BuildIndex, IndexBuildResult
from search_agent.application.ingestion import IngestionResult, IngestSource
from search_agent.domain import stable_id
from search_agent.ports import Job, JobQueuePort, SnapshotPublicationPort, SourceCatalogPort

from .commands import UpdateCorpus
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

    async def overview(self) -> CorpusOverviewResult:
        """Return a read-only corpus listing for internal/ops browsing.

        Delegates to the catalog to enumerate all sources aggregated by
        display name, and to the publication port for the active snapshot.
        """
        sources = await self._catalog.all_sources()
        active_snapshot_id = await self._publication.active_snapshot_id()
        total_nodes = sum(item.node_count for item in sources)
        return CorpusOverviewResult(
            active_snapshot_id=active_snapshot_id,
            total_sources=len(sources),
            total_nodes=total_nodes,
            sources=sources,
        )
