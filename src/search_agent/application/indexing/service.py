"""Parallel, rollback-safe creation of immutable retrieval snapshots."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable

from search_agent.domain import KnowledgeNode, Snapshot, SnapshotState, stable_id
from search_agent.ports import (
    ClockPort,
    EmbeddedNode,
    LexicalIndexPort,
    RevisionReaderPort,
    SnapshotCatalogPort,
    SnapshotPublicationPort,
    StructuralIndexPort,
    VectorIndexPort,
)

from .commands import BuildIndex, IndexBuildResult, IndexBuildStatus
from .errors import IndexBuildError, SnapshotPublishError
from .vectorizer import NodeVectorizer


class IndexingService:
    def __init__(
        self,
        sources: RevisionReaderPort,
        snapshots: SnapshotCatalogPort,
        publication: SnapshotPublicationPort,
        lexical: LexicalIndexPort,
        structural: StructuralIndexPort,
        clock: ClockPort,
        *,
        vector: VectorIndexPort | None = None,
        vectorizer: NodeVectorizer | None = None,
    ) -> None:
        if (vector is None) != (vectorizer is None):
            raise ValueError("vector index and vectorizer must be configured together")
        self._sources = sources
        self._snapshots = snapshots
        self._publication = publication
        self._lexical = lexical
        self._structural = structural
        self._clock = clock
        self._vector = vector
        self._vectorizer = vectorizer

    async def build(self, command: BuildIndex) -> IndexBuildResult:
        vector_enabled = command.build_vector and self._vector is not None
        snapshot_id = self._snapshot_id(command, vector_enabled)
        existing = await self._snapshots.snapshot_by_id(snapshot_id)
        if existing is not None and existing.state is SnapshotState.READY:
            if command.activate:
                await self._publish(snapshot_id)
            nodes = await self._load_nodes(command)
            return IndexBuildResult(
                IndexBuildStatus.REUSED, existing, len(nodes), vector_enabled
            )

        building = Snapshot(
            snapshot_id,
            self._clock.now(),
            SnapshotState.BUILDING,
            command.revisions,
        )
        await self._snapshots.save_snapshot(building)
        try:
            nodes = await self._load_nodes(command)
            if not nodes:
                raise IndexBuildError("snapshot has no knowledge nodes")
            embedded: tuple[EmbeddedNode, ...] = ()
            if vector_enabled:
                assert self._vectorizer is not None
                embedded = await self._vectorizer.vectorize(nodes)
        except Exception as error:
            await self._mark_failed(snapshot_id, command)
            if isinstance(error, IndexBuildError):
                raise
            raise IndexBuildError("snapshot preparation failed") from error

        builds: list[Awaitable[None]] = [
            self._lexical.build_snapshot(snapshot_id, nodes),
            self._structural.build_snapshot(snapshot_id, nodes),
        ]
        if vector_enabled:
            assert self._vector is not None
            builds.append(self._vector.build_snapshot(snapshot_id, embedded))
        outcomes = await asyncio.gather(*builds, return_exceptions=True)
        failures = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
        if failures:
            await self._mark_failed(snapshot_id, command)
            summary = "; ".join(str(failure) for failure in failures)
            raise IndexBuildError(f"snapshot build failed: {summary}")

        ready = Snapshot(snapshot_id, self._clock.now(), SnapshotState.READY, command.revisions)
        await self._snapshots.save_snapshot(ready)
        if command.activate:
            await self._publish(snapshot_id)
        return IndexBuildResult(IndexBuildStatus.BUILT, ready, len(nodes), vector_enabled)

    async def _load_nodes(self, command: BuildIndex) -> tuple[KnowledgeNode, ...]:
        groups = await asyncio.gather(
            *(self._sources.nodes_by_revision(item.revision_id) for item in command.revisions)
        )
        return tuple(node for group in groups for node in group)

    async def _mark_failed(self, snapshot_id: str, command: BuildIndex) -> None:
        await self._rollback(snapshot_id)
        failed = Snapshot(
            snapshot_id,
            self._clock.now(),
            SnapshotState.FAILED,
            command.revisions,
        )
        await self._snapshots.save_snapshot(failed)

    def _snapshot_id(self, command: BuildIndex, vector_enabled: bool) -> str:
        revision_ids = sorted(revision.revision_id for revision in command.revisions)
        vector_model = (
            self._vectorizer.model_id
            if vector_enabled and self._vectorizer is not None
            else "vector-disabled"
        )
        return stable_id("snapshot", *revision_ids, vector_model)

    async def _rollback(self, snapshot_id: str) -> None:
        cleanup: list[Awaitable[None]] = [
            self._lexical.drop_snapshot(snapshot_id),
            self._structural.drop_snapshot(snapshot_id),
        ]
        if self._vector is not None:
            cleanup.append(self._vector.drop_snapshot(snapshot_id))
        await asyncio.gather(*cleanup, return_exceptions=True)

    async def _publish(self, snapshot_id: str) -> None:
        try:
            await self._publication.publish(snapshot_id)
        except Exception as error:
            raise SnapshotPublishError(f"could not publish snapshot {snapshot_id}") from error
