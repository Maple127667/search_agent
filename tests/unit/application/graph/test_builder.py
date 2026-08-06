from search_agent.application.graph import EntityGraphBuilder, GraphPolicy
from search_agent.ports import EntityProjection, ExtractedEntity


def projection(node_id: str, *entities: str) -> EntityProjection:
    return EntityProjection(
        node_id,
        f"digest-{node_id}",
        tuple(ExtractedEntity(name, "topic", 0.9) for name in entities),
        "entity-test",
    )


def test_builder_links_nodes_by_shared_normalized_entities() -> None:
    edges = EntityGraphBuilder().build(
        (projection("a", "Recovery Plan"), projection("b", " recovery  plan "))
    )

    assert len(edges) == 1
    assert edges[0].source_node_id == "a"
    assert edges[0].target_node_id == "b"
    assert "recovery plan" in edges[0].relation


def test_builder_ignores_overly_generic_entities_and_caps_degree() -> None:
    generic_policy = GraphPolicy(max_nodes_per_entity=2)
    generic = EntityGraphBuilder(generic_policy).build(
        (projection("a", "system"), projection("b", "system"), projection("c", "system"))
    )
    assert generic == ()

    capped_policy = GraphPolicy(max_edges_per_node=1)
    capped = EntityGraphBuilder(capped_policy).build(
        (projection("a", "x"), projection("b", "x"), projection("c", "x"))
    )
    assert len(capped) == 1

