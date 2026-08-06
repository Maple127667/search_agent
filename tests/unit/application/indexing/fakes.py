from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime

from search_agent.domain import (
    Candidate,
    ContentFingerprint,
    KnowledgeNode,
    Locator,
    NodeKind,
    Query,
    Snapshot,
    SourceRevision,
)
from search_agent.ports import EmbeddedNode, Embedding


class FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC)


def make_revision(source_id: str = "source-1") -> SourceRevision:
    return SourceRevision(
        f"revision-{source_id}",
        source_id,
        ContentFingerprint.sha256_bytes(source_id.encode()),
        FixedClock().now(),
        10,
        "text@1",
    )


def make_node(revision: SourceRevision, ordinal: int = 0) -> KnowledgeNode:
    return KnowledgeNode(
        f"node-{revision.source_id}-{ordinal}",
        NodeKind.PARAGRAPH,
        f"Knowledge {ordinal}",
        Locator(revision.source_id, revision.revision_id, f"file:///{revision.source_id}.txt"),
        ordinal,
    )


class SourceCatalogStub:
    def __init__(self, nodes: dict[str, tuple[KnowledgeNode, ...]]) -> None:
        self.nodes = nodes

    async def nodes_by_revision(self, revision_id: str) -> tuple[KnowledgeNode, ...]:
        return self.nodes[revision_id]


class SnapshotCatalogStub:
    def __init__(self) -> None:
        self.snapshots: dict[str, Snapshot] = {}
        self.history: list[Snapshot] = []

    async def save_snapshot(self, snapshot: Snapshot) -> None:
        self.snapshots[snapshot.snapshot_id] = snapshot
        self.history.append(snapshot)

    async def active_snapshot(self) -> Snapshot | None:
        return None

    async def snapshot_by_id(self, snapshot_id: str) -> Snapshot | None:
        return self.snapshots.get(snapshot_id)


class PublicationStub:
    def __init__(self) -> None:
        self.active: str | None = None

    async def publish(self, snapshot_id: str) -> None:
        self.active = snapshot_id

    async def active_snapshot_id(self) -> str | None:
        return self.active


class IndexStub:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.built: list[str] = []
        self.dropped: list[str] = []
        self.error = error

    async def build_snapshot(
        self, snapshot_id: str, nodes: Sequence[KnowledgeNode] | Sequence[EmbeddedNode]
    ) -> None:
        self.built.append(snapshot_id)
        if self.error is not None:
            raise self.error

    async def search(
        self, snapshot_id: str, query: Query, limit: int
    ) -> tuple[Candidate, ...]:
        return ()

    async def drop_snapshot(self, snapshot_id: str) -> None:
        self.dropped.append(snapshot_id)


class EmbedderStub:
    model_id = "embed-test"
    dimensions = 3

    def __init__(self, *, wrong_count: bool = False) -> None:
        self.wrong_count = wrong_count
        self.batch_sizes: list[int] = []

    async def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        self.batch_sizes.append(len(texts))
        count = max(0, len(texts) - 1) if self.wrong_count else len(texts)
        return tuple(Embedding((1.0, 0.0, 0.0), self.model_id) for _ in range(count))


class ConcurrentIndexStub(IndexStub):
    def __init__(self, barrier: BuildBarrier) -> None:
        super().__init__()
        self.barrier = barrier

    async def build_snapshot(
        self, snapshot_id: str, nodes: Sequence[KnowledgeNode] | Sequence[EmbeddedNode]
    ) -> None:
        await self.barrier.enter()
        await super().build_snapshot(snapshot_id, nodes)


class BuildBarrier:
    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.entered = 0
        self.ready = asyncio.Event()

    async def enter(self) -> None:
        self.entered += 1
        if self.entered == self.expected:
            self.ready.set()
        await asyncio.wait_for(self.ready.wait(), timeout=0.5)
