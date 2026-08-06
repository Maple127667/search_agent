from datetime import UTC, datetime

import pytest

from search_agent.application.ingestion import (
    KnowledgeNormalizer,
    NormalizationError,
    NormalizationPolicy,
)
from search_agent.domain import ContentFingerprint, NodeKind, Source, SourceKind, SourceRevision
from search_agent.ports import ExtractedBlock, ExtractedDocument

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def source_and_revision() -> tuple[Source, SourceRevision]:
    source = Source("source-1", "file:///guide.txt", SourceKind.FILE, "Guide", "text/plain")
    revision = SourceRevision(
        "revision-1",
        source.source_id,
        ContentFingerprint.sha256_bytes(b"text"),
        NOW,
        4,
        "text@1",
    )
    return source, revision


def test_normalizer_chunks_long_blocks_with_overlap_and_exact_offsets() -> None:
    source, revision = source_and_revision()
    text = "First sentence. " * 30
    document = ExtractedDocument(
        "Guide",
        "text/plain",
        (ExtractedBlock(NodeKind.PARAGRAPH, text, 0, char_start=100),),
        "text@1",
    )
    normalizer = KnowledgeNormalizer(
        NormalizationPolicy(target_chars=100, max_chars=140, overlap_chars=20)
    )

    nodes = normalizer.normalize(source, revision, document)

    assert len(nodes) > 1
    assert all(len(node.text) <= 140 for node in nodes)
    assert nodes[0].locator.char_start == 100
    assert nodes[0].locator.char_end is not None
    assert nodes[1].locator.char_start < nodes[0].locator.char_end


def test_normalizer_links_paragraph_to_nearest_section() -> None:
    source, revision = source_and_revision()
    document = ExtractedDocument(
        "Guide",
        "text/plain",
        (
            ExtractedBlock(NodeKind.SECTION, "Recovery", 0, ("Recovery",)),
            ExtractedBlock(NodeKind.PARAGRAPH, "Use a snapshot.", 1, ("Recovery",)),
        ),
        "text@1",
    )

    section, paragraph = KnowledgeNormalizer().normalize(source, revision, document)

    assert paragraph.parent_id == section.node_id


def test_normalizer_rejects_empty_documents_and_duplicate_ordinals() -> None:
    source, revision = source_and_revision()
    with pytest.raises(NormalizationError, match="no knowledge blocks"):
        KnowledgeNormalizer().normalize(
            source, revision, ExtractedDocument(None, "text/plain", (), "text@1")
        )

    duplicate = ExtractedDocument(
        None,
        "text/plain",
        (
            ExtractedBlock(NodeKind.PARAGRAPH, "one", 0),
            ExtractedBlock(NodeKind.PARAGRAPH, "two", 0),
        ),
        "text@1",
    )
    with pytest.raises(NormalizationError, match="ordinals"):
        KnowledgeNormalizer().normalize(source, revision, duplicate)

