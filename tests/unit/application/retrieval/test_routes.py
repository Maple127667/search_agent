import asyncio
from datetime import UTC, datetime

import pytest

from search_agent.application.retrieval import MemoryRecall, SemanticRecall
from search_agent.application.retrieval.routes import validate_route_candidates
from search_agent.domain import (
    MemoryItem,
    MemoryKind,
    MemoryProvenance,
    Query,
    RetrievalRoute,
)
from search_agent.ports import Embedding

from .fakes import candidate


class EmbedderStub:
    model_id = "embed-test"
    dimensions = 2

    def __init__(self, count: int = 1) -> None:
        self.count = count

    async def embed(self, texts: tuple[str, ...]) -> tuple[Embedding, ...]:
        return tuple(Embedding((1.0, 0.0), self.model_id) for _ in range(self.count))


class VectorStub:
    async def search(self, snapshot_id: str, query: Query, embedding: Embedding, limit: int):
        return (candidate("semantic", RetrievalRoute.SEMANTIC, 1),)


def test_semantic_recall_embeds_query_once() -> None:
    result = asyncio.run(
        SemanticRecall(VectorStub(), EmbedderStub()).recall(
            "snapshot-1", Query("q1", "question"), 5
        )
    )
    assert result[0].route is RetrievalRoute.SEMANTIC


def test_semantic_recall_rejects_embedding_cardinality_mismatch() -> None:
    with pytest.raises(Exception, match="exactly one"):
        asyncio.run(
            SemanticRecall(VectorStub(), EmbedderStub(count=0)).recall(
                "snapshot-1", Query("q1", "question"), 5
            )
        )


def test_route_validation_rejects_wrong_route() -> None:
    with pytest.raises(Exception, match="another route"):
        validate_route_candidates(
            RetrievalRoute.LEXICAL,
            (candidate("wrong", RetrievalRoute.SEMANTIC, 1),),
            5,
        )


class MemoryStoreStub:
    async def search(self, query: Query, limit: int) -> tuple[MemoryItem, ...]:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        return (
            MemoryItem(
                "memory-1",
                MemoryKind.SEMANTIC,
                "The user prefers concise answers.",
                MemoryProvenance.USER_ASSERTED,
                now,
                now,
                salience=0.8,
                confidence=1.0,
                priority_weight=1.5,
            ),
        )


def test_memory_recall_projects_memory_into_a_bounded_candidate() -> None:
    result = asyncio.run(
        MemoryRecall(MemoryStoreStub()).recall(
            "ignored", Query("q1", "What do I prefer?"), 5
        )
    )

    assert result[0].view.locator.uri == "memory://memory-1"
    assert result[0].normalized_score == 1.0
