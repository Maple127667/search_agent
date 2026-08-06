"""Input and output records for source ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from search_agent.domain import (
    KnowledgeNode,
    Metadata,
    Source,
    SourceKind,
    SourceRevision,
    freeze_metadata,
)


class IngestionStatus(StrEnum):
    CREATED = "created"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class IngestSource:
    uri: str
    display_name: str
    media_type: str
    kind: SourceKind
    content: bytes
    source_modified_at: datetime | None = None
    metadata: Metadata = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for field_name in ("uri", "display_name", "media_type"):
            value = getattr(self, field_name).strip()
            if not value:
                raise ValueError(f"{field_name} must not be blank")
            object.__setattr__(self, field_name, value)
        object.__setattr__(self, "content", bytes(self.content))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class IngestionResult:
    status: IngestionStatus
    source: Source
    revision: SourceRevision
    nodes: tuple[KnowledgeNode, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

