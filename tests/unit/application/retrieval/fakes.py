from __future__ import annotations

import asyncio
from collections.abc import Sequence

from search_agent.domain import Candidate, EvidenceView, Locator, Query, RetrievalRoute


def candidate(node_id: str, route: RetrievalRoute, rank: int) -> Candidate:
    return Candidate(
        EvidenceView(
            node_id,
            f"Evidence for {node_id}",
            Locator("source-1", "revision-1", "file:///guide.txt"),
        ),
        route,
        rank,
        raw_score=1.0 / rank,
        normalized_score=1.0 / rank,
    )


class PublicationStub:
    def __init__(self, snapshot_id: str | None = "snapshot-1") -> None:
        self.snapshot_id = snapshot_id

    async def publish(self, snapshot_id: str) -> None:
        self.snapshot_id = snapshot_id

    async def active_snapshot_id(self) -> str | None:
        return self.snapshot_id


class StepTimer:
    def __init__(self) -> None:
        self.value = 0.0

    def monotonic(self) -> float:
        self.value += 0.001
        return self.value


class RouteStub:
    def __init__(
        self,
        route: RetrievalRoute,
        values: Sequence[Candidate] = (),
        *,
        error: Exception | None = None,
        barrier: BuildBarrier | None = None,
    ) -> None:
        self.route = route
        self.values = tuple(values)
        self.error = error
        self.barrier = barrier
        self.calls = 0

    async def recall(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        self.calls += 1
        if self.barrier is not None:
            await self.barrier.enter()
        if self.error is not None:
            raise self.error
        return self.values[:limit]


class BuildBarrier:
    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.entered = 0
        self.event = asyncio.Event()

    async def enter(self) -> None:
        self.entered += 1
        if self.entered == self.expected:
            self.event.set()
        await asyncio.wait_for(self.event.wait(), timeout=0.5)

