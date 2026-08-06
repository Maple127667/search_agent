import asyncio
from datetime import UTC, datetime

from search_agent.application.retrieval import FusedCandidate, GraphExpander
from search_agent.domain import (
    ContentFingerprint,
    KnowledgeNode,
    Locator,
    NodeKind,
    Query,
    RetrievalRoute,
    SourceRevision,
)
from search_agent.ports import GraphEdge

from .fakes import candidate


class GraphStoreStub:
    async def neighbors(self, snapshot_id: str, node_ids: tuple[str, ...], limit: int):
        return (
            GraphEdge("seed", "neighbor", "depends_on", 0.8),
            GraphEdge("outside", "unrelated", "related_to", 1.0),
        )


class KnowledgeStub:
    def __init__(self, node: KnowledgeNode) -> None:
        self.node = node

    async def nodes_by_ids(self, node_ids: list[str]):
        return (self.node,) if self.node.node_id in node_ids else ()


def test_graph_expansion_only_returns_neighbors_connected_to_hot_seeds() -> None:
    revision = SourceRevision(
        "revision-1",
        "source-1",
        ContentFingerprint.sha256_bytes(b"neighbor"),
        datetime(2026, 1, 1, tzinfo=UTC),
        8,
        "text@1",
    )
    neighbor = KnowledgeNode(
        "neighbor",
        NodeKind.PARAGRAPH,
        "Neighbor evidence",
        Locator("source-1", revision.revision_id, "file:///guide.txt"),
        1,
    )
    seed_candidate = candidate("seed", RetrievalRoute.LEXICAL, 1)
    seed = FusedCandidate(
        seed_candidate.view,
        score=1.0,
        routes=(RetrievalRoute.LEXICAL,),
        route_ranks=((RetrievalRoute.LEXICAL, 1),),
    )
    expander = GraphExpander(GraphStoreStub(), KnowledgeStub(neighbor))

    result = asyncio.run(
        expander.expand("snapshot-1", Query("q1", "relationship"), (seed,), 5)
    )

    assert [item.view.node_id for item in result] == ["neighbor"]
    assert result[0].route is RetrievalRoute.GRAPH
    assert result[0].normalized_score == 0.8

