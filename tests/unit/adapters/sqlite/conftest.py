from datetime import UTC, datetime

from search_agent.domain import (
    ContentFingerprint,
    KnowledgeNode,
    Locator,
    NodeKind,
    Source,
    SourceKind,
    SourceRevision,
)


def source(*, source_id: str = "source-1", tags: str = "operations,verified") -> Source:
    return Source(
        source_id,
        f"file:///examples/{source_id}.md",
        SourceKind.FILE,
        "Example handbook",
        "text/markdown",
        (("tags", tags),),
    )


def revision(value: Source, *, revision_id: str = "revision-1") -> SourceRevision:
    return SourceRevision(
        revision_id,
        value.source_id,
        ContentFingerprint("sha256", "ab" * 32),
        datetime(2026, 1, 2, tzinfo=UTC),
        42,
        "test-extractor-v1",
        datetime(2026, 1, 1, tzinfo=UTC),
    )


def nodes(value: Source, item: SourceRevision) -> tuple[KnowledgeNode, ...]:
    return (
        KnowledgeNode(
            "node-backup",
            NodeKind.SECTION,
            "Keep two verified backup copies in separate regions.",
            Locator(
                value.source_id,
                item.revision_id,
                value.uri,
                ("Disaster Recovery", "Backups"),
                line_start=3,
                line_end=3,
            ),
            0,
            title="Backup Policy",
        ),
        KnowledgeNode(
            "node-restore",
            NodeKind.PARAGRAPH,
            "Test restoration every month and record the result.",
            Locator(
                value.source_id,
                item.revision_id,
                value.uri,
                ("Disaster Recovery", "Restore Tests"),
                line_start=5,
                line_end=5,
            ),
            1,
        ),
    )

