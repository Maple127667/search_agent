"""Source identity, revision, and immutable index snapshot models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from hashlib import sha256

from ._validation import Metadata, as_utc, freeze_metadata, require_non_blank


class SourceKind(StrEnum):
    FILE = "file"
    URI = "uri"
    NOTE = "note"
    CONVERSATION = "conversation"


class SnapshotState(StrEnum):
    BUILDING = "building"
    READY = "ready"
    FAILED = "failed"
    RETIRED = "retired"


@dataclass(frozen=True, slots=True)
class ContentFingerprint:
    algorithm: str
    digest: str

    def __post_init__(self) -> None:
        algorithm = require_non_blank(self.algorithm, "algorithm").lower()
        digest = require_non_blank(self.digest, "digest").lower()
        if any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("digest must be lowercase hexadecimal")
        object.__setattr__(self, "algorithm", algorithm)
        object.__setattr__(self, "digest", digest)

    @classmethod
    def sha256_bytes(cls, content: bytes) -> ContentFingerprint:
        return cls(algorithm="sha256", digest=sha256(content).hexdigest())


@dataclass(frozen=True, slots=True)
class Source:
    source_id: str
    uri: str
    kind: SourceKind
    display_name: str
    media_type: str = "application/octet-stream"
    metadata: Metadata = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", require_non_blank(self.source_id, "source_id"))
        object.__setattr__(self, "uri", require_non_blank(self.uri, "uri"))
        object.__setattr__(
            self, "display_name", require_non_blank(self.display_name, "display_name")
        )
        object.__setattr__(self, "media_type", require_non_blank(self.media_type, "media_type"))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class SourceRevision:
    revision_id: str
    source_id: str
    fingerprint: ContentFingerprint
    observed_at: datetime
    byte_size: int
    extractor_version: str
    source_modified_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "revision_id", require_non_blank(self.revision_id, "revision_id")
        )
        object.__setattr__(self, "source_id", require_non_blank(self.source_id, "source_id"))
        object.__setattr__(self, "observed_at", as_utc(self.observed_at, "observed_at"))
        object.__setattr__(
            self,
            "extractor_version",
            require_non_blank(self.extractor_version, "extractor_version"),
        )
        if self.byte_size < 0:
            raise ValueError("byte_size must be non-negative")
        if self.source_modified_at is not None:
            object.__setattr__(
                self,
                "source_modified_at",
                as_utc(self.source_modified_at, "source_modified_at"),
            )


@dataclass(frozen=True, slots=True)
class Snapshot:
    snapshot_id: str
    created_at: datetime
    state: SnapshotState
    revisions: tuple[SourceRevision, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "snapshot_id", require_non_blank(self.snapshot_id, "snapshot_id")
        )
        object.__setattr__(self, "created_at", as_utc(self.created_at, "created_at"))
        object.__setattr__(self, "revisions", tuple(self.revisions))
        source_ids = [revision.source_id for revision in self.revisions]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("snapshot cannot contain multiple revisions for the same source")

    def revision_for(self, source_id: str) -> SourceRevision | None:
        return next(
            (revision for revision in self.revisions if revision.source_id == source_id),
            None,
        )

