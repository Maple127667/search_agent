import asyncio
from datetime import UTC, datetime

import pytest

from search_agent.application.corpus import CorpusService, UpdateCorpus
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
    def __init__(self, revisions: tuple[SourceRevision, ...]) -> None:
        self.revisions = revisions

    async def latest_revisions(self) -> tuple[SourceRevision, ...]:
        return self.revisions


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
        IngestionStub(), CatalogStub((added, existing)), indexing, queue, graph_enabled=True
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
        IngestionStub(), CatalogStub(()), IndexingStub(), QueueStub(), graph_enabled=False
    )
    with pytest.raises(RuntimeError, match="no revisions"):
        asyncio.run(service.update(UpdateCorpus((command,))))
