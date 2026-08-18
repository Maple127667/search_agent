"""Hot retrieval route implementations backed only by capability ports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from search_agent.domain import (
    Candidate,
    EvidenceView,
    Locator,
    Query,
    RetrievalRoute,
)
from search_agent.ports import (
    EmbedderPort,
    LexicalIndexPort,
    MemoryStorePort,
    StructuralIndexPort,
    VectorIndexPort,
)

from .errors import RouteContractError


class RecallRoute(Protocol):
    @property
    def route(self) -> RetrievalRoute: ...

    async def recall(
        self, snapshot_id: str, query: Query, limit: int
    ) -> tuple[Candidate, ...]: ...


class LexicalRecall:
    route = RetrievalRoute.LEXICAL

    def __init__(self, index: LexicalIndexPort) -> None:
        self._index = index

    async def recall(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        return await self._index.search(snapshot_id, query, limit)


class StructuralRecall:
    route = RetrievalRoute.STRUCTURAL

    def __init__(self, index: StructuralIndexPort) -> None:
        self._index = index

    async def recall(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        return await self._index.search(snapshot_id, query, limit)


class SemanticRecall:
    route = RetrievalRoute.SEMANTIC

    def __init__(self, index: VectorIndexPort, embedder: EmbedderPort) -> None:
        self._index = index
        self._embedder = embedder

    async def recall(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        embeddings = await self._embedder.embed((query.original_text or query.text,))
        if len(embeddings) != 1:
            raise RouteContractError("semantic query embedding must return exactly one vector")
        embedding = embeddings[0]
        if embedding.model_id != self._embedder.model_id:
            raise RouteContractError("semantic query embedding used an unexpected model")
        if embedding.dimensions != self._embedder.dimensions:
            raise RouteContractError("semantic query embedding used an unexpected dimension")
        return await self._index.search(snapshot_id, query, embedding, limit)


class MemoryRecall:
    route = RetrievalRoute.MEMORY

    def __init__(self, memory: MemoryStorePort) -> None:
        self._memory = memory

    async def recall(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        del snapshot_id
        items = await self._memory.search(query, limit)
        scored = sorted(
            items,
            key=lambda item: (
                -(item.salience * item.confidence * item.priority_weight),
                item.memory_id,
            ),
        )[:limit]
        return tuple(
            Candidate(
                view=EvidenceView(
                    node_id=item.memory_id,
                    text=item.content,
                    locator=Locator(
                        source_id="memory",
                        revision_id=item.memory_id,
                        uri=f"memory://{item.memory_id}",
                    ),
                    title=item.kind.value,
                ),
                route=self.route,
                rank=rank,
                raw_score=item.salience * item.confidence * item.priority_weight,
                normalized_score=min(
                    1.0, item.salience * item.confidence * item.priority_weight
                ),
            )
            for rank, item in enumerate(scored, start=1)
        )


def validate_route_candidates(
    route: RetrievalRoute,
    candidates: Sequence[Candidate],
    limit: int,
) -> tuple[Candidate, ...]:
    values = tuple(candidates)
    if len(values) > limit:
        raise RouteContractError(f"{route.value} route exceeded its candidate limit")
    if any(candidate.route is not route for candidate in values):
        raise RouteContractError(f"{route.value} route returned candidates for another route")
    ranks = [candidate.rank for candidate in values]
    if len(ranks) != len(set(ranks)):
        raise RouteContractError(f"{route.value} route returned duplicate ranks")
    return values

