from datetime import UTC, datetime, timedelta

import pytest

from search_agent.domain import (
    ContentFingerprint,
    Snapshot,
    SnapshotState,
    Source,
    SourceKind,
    SourceRevision,
    freeze_metadata,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def make_revision(source_id: str = "source-1") -> SourceRevision:
    return SourceRevision(
        revision_id=f"revision-{source_id}",
        source_id=source_id,
        fingerprint=ContentFingerprint.sha256_bytes(source_id.encode()),
        observed_at=NOW,
        byte_size=10,
        extractor_version="plain-text@1",
    )


def test_source_normalizes_metadata_and_names() -> None:
    source = Source(
        source_id=" source-1 ",
        uri="file:///examples/guide.txt",
        kind=SourceKind.FILE,
        display_name=" Guide ",
        media_type="text/plain",
        metadata=freeze_metadata({"team": "search", "lang": "zh"}),
    )

    assert source.source_id == "source-1"
    assert source.display_name == "Guide"
    assert source.metadata == (("lang", "zh"), ("team", "search"))


def test_revision_requires_aware_time_and_non_negative_size() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        SourceRevision(
            revision_id="revision-1",
            source_id="source-1",
            fingerprint=ContentFingerprint.sha256_bytes(b"content"),
            observed_at=datetime(2026, 1, 1),
            byte_size=1,
            extractor_version="text@1",
        )

    with pytest.raises(ValueError, match="non-negative"):
        SourceRevision(
            revision_id="revision-1",
            source_id="source-1",
            fingerprint=ContentFingerprint.sha256_bytes(b"content"),
            observed_at=NOW,
            byte_size=-1,
            extractor_version="text@1",
        )


def test_snapshot_rejects_multiple_revisions_for_one_source() -> None:
    first = make_revision()
    second = SourceRevision(
        revision_id="revision-2",
        source_id=first.source_id,
        fingerprint=ContentFingerprint.sha256_bytes(b"changed"),
        observed_at=NOW + timedelta(minutes=1),
        byte_size=7,
        extractor_version="plain-text@1",
    )

    with pytest.raises(ValueError, match="multiple revisions"):
        Snapshot(
            snapshot_id="snapshot-1",
            created_at=NOW,
            state=SnapshotState.READY,
            revisions=(first, second),
        )


def test_snapshot_finds_revision_by_source() -> None:
    revision = make_revision()
    snapshot = Snapshot("snapshot-1", NOW, SnapshotState.READY, (revision,))

    assert snapshot.revision_for("source-1") is revision
    assert snapshot.revision_for("missing") is None
