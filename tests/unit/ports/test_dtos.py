from datetime import UTC, datetime
from math import inf

import pytest

from search_agent.domain import NodeKind
from search_agent.ports import (
    DomainEvent,
    Embedding,
    ExtractedBlock,
    ExtractedDocument,
    GraphEdge,
    Job,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRole,
    SourceSummary,
    SourceSummaryPage,
    TokenUsage,
)


def test_extracted_document_preserves_structured_blocks() -> None:
    block = ExtractedBlock(
        kind=NodeKind.PARAGRAPH,
        text="A verified snapshot is required.",
        ordinal=0,
        section_path=("Recovery",),
        line_start=4,
        line_end=5,
    )
    document = ExtractedDocument("Guide", "text/markdown", (block,), "markdown@1")

    assert document.blocks == (block,)
    assert document.extractor_id == "markdown@1"


def test_extracted_block_rejects_invalid_line_range() -> None:
    with pytest.raises(ValueError, match="requires"):
        ExtractedBlock(NodeKind.PARAGRAPH, "text", 0, line_end=2)


def test_embedding_requires_finite_values_and_reports_dimensions() -> None:
    embedding = Embedding((0.1, 0.2, 0.3), "embed-test")
    assert embedding.dimensions == 3

    with pytest.raises(ValueError, match="finite"):
        Embedding((inf,), "embed-test")


def test_graph_edge_rejects_self_reference() -> None:
    with pytest.raises(ValueError, match="itself"):
        GraphEdge("node-1", "node-1", "related_to")


def test_model_request_and_response_validate_usage() -> None:
    request = ModelRequest((ModelMessage(ModelRole.USER, "Answer this"),), temperature=0.2)
    response = ModelResponse("Answer", "test-model", TokenUsage(10, 4))

    assert request.messages[0].role is ModelRole.USER
    assert response.usage.total_tokens == 14

    with pytest.raises(ValueError, match="non-negative"):
        TokenUsage(input_tokens=-1)


def test_ops_dtos_freeze_payload_and_require_aware_time() -> None:
    event = DomainEvent(
        "event-1",
        "snapshot.published",
        datetime(2026, 1, 1, tzinfo=UTC),
        (("snapshot_id", "snapshot-1"),),
    )
    job = Job("job-1", "build-index", (("source_id", "source-1"),))

    assert event.payload == (("snapshot_id", "snapshot-1"),)
    assert job.attempts == 0

    with pytest.raises(ValueError, match="timezone-aware"):
        DomainEvent("event-2", "invalid", datetime(2026, 1, 1))


def test_source_summary_page_validates_utc_and_whole_snapshot_totals() -> None:
    observed_at = datetime(2026, 1, 1, tzinfo=UTC)
    item = SourceSummary(
        "Guide", "file:///examples/guide.md", "text/markdown", 2, observed_at, True
    )
    page = SourceSummaryPage((item,), total_sources=3, total_nodes=7)

    assert page.items == (item,)
    with pytest.raises(ValueError, match="timezone-aware"):
        SourceSummary(
            "Guide",
            "file:///examples/guide.md",
            "text/markdown",
            2,
            datetime(2026, 1, 1),
            True,
        )
    with pytest.raises(ValueError, match="total_sources"):
        SourceSummaryPage((item,), total_sources=0, total_nodes=2)
