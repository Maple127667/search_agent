import asyncio
from datetime import UTC, datetime

import pytest

from search_agent.application.corpus import BrowseCorpus, CorpusService, UpdateCorpus
from search_agent.application.indexing import IndexBuildResult, IndexBuildStatus
from search_agent.application.ingestion import (
    IngestionResult,
    IngestionStatus,
    IngestSource,
)
from search_agent.domain import (
    ContentFingerprint,
    Snapshot,
    SnapshotState,
    Source,
    SourceKind,
    SourceRevision,
)
from search_agent.ports import SourceSummary, SourceSummaryPage


def source_command(uri: str) -> IngestSource:
    return IngestSource(uri, "Example", "text/plain", SourceKind.FILE, uri.encode())


def revision(source_id: str, revision_id: str) -> SourceRevision:
    return SourceRevision(
        revision_id,
        source_id,
        ContentFingerprint.sha256_bytes(revision_id.encode()),
        datetime(2026, 1, 1, tzinfo=UTC),
        1,
        "text-v1",
    )


class IngestionStub:
    async def ingest(self, command: IngestSource) -> IngestionResult:
        source_id = command.uri.rsplit("/", 1)[-1]
        item_source = Source(
            source_id, command.uri, SourceKind.FILE, command.display_name, command.media_type
        )
        item_revision = revision(source_id, f"revision-{source_id}")
        return IngestionResult(IngestionStatus.CREATED, item_source, item_revision, ())


class CatalogStub:
    def __init__(
        self,
        revisions: tuple[SourceRevision, ...] = (),
        sources: tuple[SourceSummary, ...] = (),
    ) -> None:
        self.revisions = revisions
        self._sources = sources

    async def latest_revisions(self) -> tuple[SourceRevision, ...]:
        return self.revisions

    async def source_summaries(
        self, snapshot_id: str | None, offset: int, limit: int
    ) -> SourceSummaryPage:
        items = self._sources[offset : offset + limit]
        return SourceSummaryPage(
            items,
            total_sources=len(self._sources),
            total_nodes=sum(item.node_count for item in self._sources),
        )


class PublicationStub:
    """Minimal SnapshotPublicationPort for corpus overview tests."""

    def __init__(self, active_snapshot_id: str | None = None) -> None:
        self._active = active_snapshot_id

    async def publish(self, snapshot_id: str) -> None:
        self._active = snapshot_id

    async def active_snapshot_id(self) -> str | None:
        return self._active


class IndexingStub:
    def __init__(self) -> None:
        self.commands = []

    async def build(self, command):
        self.commands.append(command)
        snapshot = Snapshot(
            "snapshot-1", datetime(2026, 1, 2, tzinfo=UTC), SnapshotState.READY, command.revisions
        )
        return IndexBuildResult(IndexBuildStatus.BUILT, snapshot, 2, command.build_vector)


class QueueStub:
    def __init__(self) -> None:
        self.jobs = []

    async def enqueue(self, job) -> None:
        self.jobs.append(job)


def test_rebuilds_from_all_latest_revisions_and_enqueues_cold_graph() -> None:
    existing = revision("existing", "revision-existing")
    added = revision("added.txt", "revision-added.txt")
    indexing = IndexingStub()
    queue = QueueStub()
    service = CorpusService(
        IngestionStub(),
        CatalogStub((added, existing)),
        indexing,
        queue,
        PublicationStub(),
        graph_enabled=True,
    )

    result = asyncio.run(
        service.update(UpdateCorpus((source_command("file:///examples/added.txt"),)))
    )

    assert indexing.commands[0].revisions == (added, existing)
    assert result.index.snapshot.revisions == (added, existing)
    assert result.graph_job_id is not None
    assert queue.jobs[0].payload == (("snapshot_id", "snapshot-1"),)


def test_skips_graph_for_disabled_or_non_activated_updates() -> None:
    item_revision = revision("a", "revision-a")
    for graph_enabled, activate in ((False, True), (True, False)):
        queue = QueueStub()
        service = CorpusService(
            IngestionStub(),
            CatalogStub((item_revision,)),
            IndexingStub(),
            queue,
            PublicationStub(),
            graph_enabled=graph_enabled,
        )
        result = asyncio.run(
            service.update(
                UpdateCorpus((source_command("file:///examples/a"),), activate=activate)
            )
        )
        assert result.graph_job_id is None
        assert queue.jobs == []


def test_validates_batch_and_catalog_contract() -> None:
    command = source_command("file:///examples/a")
    with pytest.raises(ValueError, match="at least one"):
        UpdateCorpus(())
    with pytest.raises(ValueError, match="unique"):
        UpdateCorpus((command, command))
    service = CorpusService(
        IngestionStub(),
        CatalogStub(()),
        IndexingStub(),
        QueueStub(),
        PublicationStub(),
        graph_enabled=False,
    )
    with pytest.raises(RuntimeError, match="no revisions"):
        asyncio.run(service.update(UpdateCorpus((command,))))


def _summary(name: str, nodes: int = 5, *, is_published: bool = True) -> SourceSummary:
    return SourceSummary(
        display_name=name,
        uri=f"file:///examples/{name}",
        media_type="text/markdown",
        node_count=nodes,
        latest_observed_at=datetime(2026, 1, 2, tzinfo=UTC),
        is_published=is_published,
    )


def test_overview_returns_aggregated_counts_and_active_snapshot() -> None:
    sources = (_summary("handbook.md", 5), _summary("runbook.md", 3))
    service = CorpusService(
        IngestionStub(),
        CatalogStub(sources=sources),
        IndexingStub(),
        QueueStub(),
        PublicationStub(active_snapshot_id="snapshot-abc"),
        graph_enabled=False,
    )

    result = asyncio.run(service.overview(BrowseCorpus(limit=1)))

    assert result.active_snapshot_id == "snapshot-abc"
    assert result.total_sources == 2
    assert result.total_nodes == 8
    assert result.returned_sources == 1
    assert result.next_offset == 1
    assert [s.display_name for s in result.sources] == ["handbook.md"]


def test_overview_lists_ingested_sources_without_an_active_snapshot() -> None:
    sources = (_summary("pending.md", 4, is_published=False),)
    service = CorpusService(
        IngestionStub(),
        CatalogStub(sources=sources),
        IndexingStub(),
        QueueStub(),
        PublicationStub(active_snapshot_id=None),
        graph_enabled=False,
    )

    result = asyncio.run(service.overview(BrowseCorpus(offset=0, limit=20)))

    assert result.active_snapshot_id is None
    assert result.total_sources == 1
    assert result.total_nodes == 4
    assert result.offset == 0
    assert result.limit == 20
    assert result.next_offset is None
    assert result.sources == sources
    assert result.sources[0].is_published is False


def test_browse_corpus_validates_pagination_bounds() -> None:
    with pytest.raises(ValueError, match="offset"):
        BrowseCorpus(offset=-1)
    with pytest.raises(ValueError, match="limit"):
        BrowseCorpus(limit=0)
    with pytest.raises(ValueError, match="limit"):
        BrowseCorpus(limit=501)
