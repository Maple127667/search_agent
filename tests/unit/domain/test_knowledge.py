import pytest

from search_agent.domain import EvidenceView, KnowledgeNode, Locator, NodeKind


def make_locator(**overrides: object) -> Locator:
    values: dict[str, object] = {
        "source_id": "source-1",
        "revision_id": "revision-1",
        "uri": "file:///examples/guide.md",
        "section_path": ("Operations", "Recovery"),
        "line_start": 10,
        "line_end": 12,
    }
    values.update(overrides)
    return Locator(**values)  # type: ignore[arg-type]


def test_locator_rejects_inverted_or_partial_ranges() -> None:
    with pytest.raises(ValueError, match="must not precede"):
        make_locator(line_start=12, line_end=10)

    with pytest.raises(ValueError, match="requires"):
        make_locator(line_start=None, line_end=10)


def test_knowledge_node_cannot_parent_itself() -> None:
    with pytest.raises(ValueError, match="own parent"):
        KnowledgeNode(
            node_id="node-1",
            kind=NodeKind.PARAGRAPH,
            text="Recovery requires a verified snapshot.",
            locator=make_locator(),
            ordinal=0,
            parent_id="node-1",
        )


def test_evidence_view_preserves_original_locator() -> None:
    node = KnowledgeNode(
        node_id="node-1",
        kind=NodeKind.PARAGRAPH,
        text="Recovery requires a verified snapshot.",
        locator=make_locator(),
        ordinal=2,
        title="Recovery",
    )

    view = EvidenceView.from_node(node, text="verified snapshot")

    assert view.node_id == node.node_id
    assert view.text == "verified snapshot"
    assert view.locator.uri == "file:///examples/guide.md"
    assert view.locator.line_start == 10

