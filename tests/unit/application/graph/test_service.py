import asyncio
from hashlib import sha256

from search_agent.application.graph import BuildGraph, EntityGraphBuilder, GraphService
from search_agent.domain import KnowledgeNode, Locator, NodeKind
from search_agent.ports import EntityProjection, ExtractedEntity

from .fakes import EntityExtractorStub, GraphStoreStub, ProjectionStoreStub


def node(node_id: str, text: str) -> KnowledgeNode:
    return KnowledgeNode(
        node_id,
        NodeKind.PARAGRAPH,
        text,
        Locator("source-1", "revision-1", "file:///guide.txt"),
        0,
    )


def test_service_reuses_unchanged_projection_and_extracts_only_delta() -> None:
    first = node("a", "Recovery uses a snapshot")
    second = node("b", "Snapshot verification")
    cached = EntityProjection(
        first.node_id,
        sha256(first.text.encode()).hexdigest(),
        (ExtractedEntity("Snapshot", "topic", 0.9),),
        "entity-test",
    )
    extractor = EntityExtractorStub(
        {second.node_id: (ExtractedEntity("snapshot", "topic", 0.9),)}
    )
    projections = ProjectionStoreStub((cached,))
    graph = GraphStoreStub()
    service = GraphService(extractor, projections, graph, EntityGraphBuilder())

    result = asyncio.run(service.build(BuildGraph("snapshot-1", (first, second))))

    assert result.reused_count == 1
    assert result.extracted_count == 1
    assert result.edge_count == 1
    assert extractor.calls == [("b",)]
    assert len(graph.snapshots["snapshot-1"]) == 1


def test_service_replaces_graph_with_empty_snapshot_for_no_nodes() -> None:
    extractor = EntityExtractorStub({})
    graph = GraphStoreStub()
    service = GraphService(extractor, ProjectionStoreStub(), graph, EntityGraphBuilder())

    result = asyncio.run(service.build(BuildGraph("snapshot-empty", ())))

    assert result.node_count == 0
    assert graph.snapshots["snapshot-empty"] == ()
