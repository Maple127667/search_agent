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

from .dtos import EmbeddedNode, Embedding, GraphEdge


@runtime_checkable
class CatalogPort(Protocol):
    async def upsert_source(self, source: Source) -> None: ...

    async def save_revision(self, revision: SourceRevision) -> None: ...

    async def save_nodes(self, revision_id: str, nodes: Sequence[KnowledgeNode]) -> None: ...

    async def save_snapshot(self, snapshot: Snapshot) -> None: ...

    async def active_snapshot(self) -> Snapshot | None: ...

    async def source_by_uri(self, uri: str) -> Source | None: ...

    async def revision_by_fingerprint(
        self, source_id: str, algorithm: str, digest: str
    ) -> SourceRevision | None: ...

    async def nodes_by_ids(self, node_ids: Sequence[str]) -> tuple[KnowledgeNode, ...]: ...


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
class MemoryStorePort(Protocol):
    async def upsert(self, item: MemoryItem) -> None: ...

    async def get(self, memory_id: str) -> MemoryItem | None: ...

    async def search(self, query: Query, limit: int) -> tuple[MemoryItem, ...]: ...

    async def delete(self, memory_id: str) -> bool: ...


@runtime_checkable
class SnapshotPublicationPort(Protocol):
    """Atomically choose which fully-built snapshot is visible to readers."""

    async def publish(self, snapshot_id: str) -> None: ...

    async def active_snapshot_id(self) -> str | None: ...

