"""Load durable state and dispatch bounded background maintenance jobs."""

from __future__ import annotations

import asyncio
from typing import Protocol

from search_agent.application.graph import BuildGraph, GraphBuildResult
from search_agent.application.memory import Sweep, SweepResult
from search_agent.domain import SnapshotState
from search_agent.ports import Job, RevisionReaderPort, SnapshotCatalogPort

from .errors import MaintenanceError, UnsupportedJobError


class GraphBuildUseCase(Protocol):
    async def build(self, command: BuildGraph) -> GraphBuildResult: ...


class MemorySweepUseCase(Protocol):
    async def sweep(self, command: Sweep | None = None) -> SweepResult: ...


MaintenanceResult = GraphBuildResult | SweepResult


class MaintenanceService:
    def __init__(
        self,
        snapshots: SnapshotCatalogPort,
        sources: RevisionReaderPort,
        memory: MemorySweepUseCase,
        graph: GraphBuildUseCase | None,
    ) -> None:
        self._snapshots = snapshots
        self._sources = sources
        self._memory = memory
        self._graph = graph

    async def handle(self, job: Job) -> MaintenanceResult:
        if job.kind == "memory.sweep":
            return await self._memory.sweep()
        if job.kind == "graph.refresh":
            return await self._refresh_graph(job)
        raise UnsupportedJobError(f"unsupported maintenance job: {job.kind}")

    async def _refresh_graph(self, job: Job) -> GraphBuildResult:
        if self._graph is None:
            raise MaintenanceError("graph maintenance is disabled")
        snapshot_id = dict(job.payload).get("snapshot_id")
        if snapshot_id is None:
            raise MaintenanceError("graph.refresh job requires snapshot_id")
        snapshot = await self._snapshots.snapshot_by_id(snapshot_id)
        if snapshot is None:
            raise MaintenanceError(f"snapshot was not found: {snapshot_id}")
        if snapshot.state is not SnapshotState.READY:
            raise MaintenanceError(f"snapshot is not ready: {snapshot_id}")
        groups = await asyncio.gather(
            *(
                self._sources.nodes_by_revision(revision.revision_id)
                for revision in snapshot.revisions
            )
        )
        nodes = tuple(node for group in groups for node in group)
        if not nodes:
            raise MaintenanceError(f"snapshot has no knowledge nodes: {snapshot_id}")
        return await self._graph.build(BuildGraph(snapshot_id, nodes))

