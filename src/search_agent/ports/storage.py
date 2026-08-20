"""Persistence and retrieval contracts owned by the application core."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from search_agent.domain import (
    Candidate,
    KnowledgeNode,
    MemoryItem,
    Query,
    Snapshot,
    Source,
    SourceRevision,
)

from .dtos import (
    EmbeddedNode,
    Embedding,
    EntityProjection,
    GraphEdge,
    MemoryPage,
    SourceSummaryPage,
)


@runtime_checkable
class RevisionReaderPort(Protocol):
    """Read normalized nodes for an already selected source revision."""

    async def nodes_by_revision(self, revision_id: str) -> tuple[KnowledgeNode, ...]: ...


@runtime_checkable
class IngestionCatalogPort(RevisionReaderPort, Protocol):
    """Read and commit only the source state needed by ingestion."""

    async def commit_ingestion(
        self, source: Source, revision: SourceRevision, nodes: Sequence[KnowledgeNode]
    ) -> None: ...

    async def source_by_uri(self, uri: str) -> Source | None: ...

    async def revision_by_fingerprint(
        self, source_id: str, algorithm: str, digest: str
    ) -> SourceRevision | None: ...


@runtime_checkable
class CorpusCatalogPort(Protocol):
    """Read latest revisions and publication-aware source summaries."""

    async def latest_revisions(self) -> tuple[SourceRevision, ...]: ...

    async def source_summaries(
        self, snapshot_id: str | None, offset: int, limit: int
    ) -> SourceSummaryPage: ...


@runtime_checkable
class SourceCatalogPort(IngestionCatalogPort, CorpusCatalogPort, Protocol):
    """Aggregate adapter contract; application services use the narrower protocols above."""


@runtime_checkable
class SnapshotCatalogPort(Protocol):
    async def save_snapshot(self, snapshot: Snapshot) -> None: ...

    async def active_snapshot(self) -> Snapshot | None: ...

    async def snapshot_by_id(self, snapshot_id: str) -> Snapshot | None: ...


@runtime_checkable
class KnowledgeCatalogPort(Protocol):
    async def nodes_by_ids(self, node_ids: Sequence[str]) -> tuple[KnowledgeNode, ...]: ...


@runtime_checkable
class CatalogPort(SourceCatalogPort, SnapshotCatalogPort, KnowledgeCatalogPort, Protocol):
    """Convenience aggregate; use the narrow protocols in application services."""


@runtime_checkable
class LexicalIndexPort(Protocol):
    async def build_snapshot(self, snapshot_id: str, nodes: Sequence[KnowledgeNode]) -> None: ...

    async def search(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]: ...

    async def drop_snapshot(self, snapshot_id: str) -> None: ...


@runtime_checkable
class StructuralIndexPort(Protocol):
    async def build_snapshot(self, snapshot_id: str, nodes: Sequence[KnowledgeNode]) -> None: ...

    async def search(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]: ...

    async def drop_snapshot(self, snapshot_id: str) -> None: ...


@runtime_checkable
class VectorIndexPort(Protocol):
    async def build_snapshot(self, snapshot_id: str, nodes: Sequence[EmbeddedNode]) -> None: ...

    async def search(
        self, snapshot_id: str, query: Query, embedding: Embedding, limit: int
    ) -> tuple[Candidate, ...]: ...

    async def drop_snapshot(self, snapshot_id: str) -> None: ...


@runtime_checkable
class GraphStorePort(Protocol):
    async def replace_snapshot(self, snapshot_id: str, edges: Sequence[GraphEdge]) -> None: ...

    async def neighbors(
        self, snapshot_id: str, node_ids: Sequence[str], limit: int
    ) -> tuple[GraphEdge, ...]: ...

    async def drop_snapshot(self, snapshot_id: str) -> None: ...


@runtime_checkable
class EntityProjectionStorePort(Protocol):
    async def get_many(self, node_ids: Sequence[str]) -> tuple[EntityProjection, ...]: ...

    async def upsert_many(self, projections: Sequence[EntityProjection]) -> None: ...

    async def prune_except(self, node_ids: Sequence[str]) -> int: ...


@runtime_checkable
class MemoryStorePort(Protocol):
    async def upsert(self, item: MemoryItem) -> None: ...

    async def get(self, memory_id: str) -> MemoryItem | None: ...

    async def search(self, query: Query, limit: int) -> tuple[MemoryItem, ...]: ...

    async def delete(self, memory_id: str) -> bool: ...

    async def scan(self, cursor: str | None, limit: int) -> MemoryPage: ...


@runtime_checkable
class SnapshotPublicationPort(Protocol):
    """Atomically choose which fully-built snapshot is visible to readers."""

    async def publish(self, snapshot_id: str) -> None: ...

    async def active_snapshot_id(self) -> str | None: ...
