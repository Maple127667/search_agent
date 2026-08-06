import asyncio
from datetime import UTC, datetime

import pytest

from search_agent.application.graph import GraphBuildResult
from search_agent.application.maintenance import (
    MaintenanceError,
    MaintenanceService,
    UnsupportedJobError,
)
from search_agent.application.memory import SweepResult
from search_agent.domain import (
    ContentFingerprint,
    KnowledgeNode,
    Locator,
    NodeKind,
    Snapshot,
    SnapshotState,
    SourceRevision,
)
from search_agent.ports import Job


def revision() -> SourceRevision:
    return SourceRevision(
        "revision-1",
        "source-1",
        ContentFingerprint.sha256_bytes(b"content"),
        datetime(2026, 1, 1, tzinfo=UTC),
        7,
        "text-v1",
    )


class SnapshotsStub:
    def __init__(self, state: SnapshotState = SnapshotState.READY) -> None:
        self.snapshot = Snapshot(
            "snapshot-1", datetime(2026, 1, 2, tzinfo=UTC), state, (revision(),)
        )

    async def snapshot_by_id(self, snapshot_id: str):
        return self.snapshot if snapshot_id == self.snapshot.snapshot_id else None


class SourcesStub:
    def __init__(self, has_nodes: bool = True) -> None:
        item = revision()
        self.nodes = (
            KnowledgeNode(
                "node-1",
                NodeKind.PARAGRAPH,
                "Example Service",
                Locator("source-1", item.revision_id, "file:///examples/guide.md"),
                0,
            ),
        ) if has_nodes else ()

    async def nodes_by_revision(self, revision_id: str):
        return self.nodes


class MemoryStub:
    async def sweep(self, command=None):
        return SweepResult(3, ("memory-old",))


class GraphStub:
    def __init__(self) -> None:
        self.commands = []

    async def build(self, command):
        self.commands.append(command)
        return GraphBuildResult(command.snapshot_id, len(command.nodes), 1, 0, 0, 0)


def test_dispatches_memory_sweep_and_graph_refresh() -> None:
    graph = GraphStub()
    service = MaintenanceService(SnapshotsStub(), SourcesStub(), MemoryStub(), graph)

    swept = asyncio.run(service.handle(Job("job-1", "memory.sweep")))
    refreshed = asyncio.run(
        service.handle(Job("job-2", "graph.refresh", (("snapshot_id", "snapshot-1"),)))
    )

    assert swept == SweepResult(3, ("memory-old",))
    assert refreshed.snapshot_id == "snapshot-1"
    assert graph.commands[0].nodes[0].node_id == "node-1"


@pytest.mark.parametrize(
    ("job", "message"),
    [
        (Job("job-1", "unknown"), "unsupported"),
        (Job("job-2", "graph.refresh"), "requires snapshot_id"),
        (Job("job-3", "graph.refresh", (("snapshot_id", "missing"),)), "not found"),
    ],
)
def test_rejects_unsafe_or_incomplete_jobs(job: Job, message: str) -> None:
    service = MaintenanceService(SnapshotsStub(), SourcesStub(), MemoryStub(), GraphStub())
    with pytest.raises((MaintenanceError, UnsupportedJobError), match=message):
        asyncio.run(service.handle(job))


def test_rejects_disabled_graph_unready_snapshot_and_empty_snapshot() -> None:
    job = Job("job-1", "graph.refresh", (("snapshot_id", "snapshot-1"),))
    with pytest.raises(MaintenanceError, match="disabled"):
        service = MaintenanceService(SnapshotsStub(), SourcesStub(), MemoryStub(), None)
        asyncio.run(service.handle(job))
    with pytest.raises(MaintenanceError, match="not ready"):
        asyncio.run(
            MaintenanceService(
                SnapshotsStub(SnapshotState.BUILDING), SourcesStub(), MemoryStub(), GraphStub()
            ).handle(job)
        )
    with pytest.raises(MaintenanceError, match="no knowledge"):
        service = MaintenanceService(
            SnapshotsStub(), SourcesStub(False), MemoryStub(), GraphStub()
        )
        asyncio.run(
            service.handle(job)
        )
