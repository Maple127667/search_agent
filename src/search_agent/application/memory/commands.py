"""Commands for mutable assistant memory lifecycle operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum

from search_agent.domain import MemoryKind, MemoryProvenance, Metadata, freeze_metadata


@dataclass(frozen=True, slots=True)
class Remember:
    content: str
    kind: MemoryKind
    provenance: MemoryProvenance
    salience: float = 0.7
    confidence: float = 1.0
    priority_weight: float = 1.0
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    ttl: timedelta | None = None
    pinned: bool = False
    metadata: Metadata = field(default_factory=tuple)

    def __post_init__(self) -> None:
        content = self.content.strip()
        if not content:
            raise ValueError("memory content must not be blank")
        if self.ttl is not None and self.ttl <= timedelta(0):
            raise ValueError("ttl must be positive")
        object.__setattr__(self, "content", content)
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))


class FeedbackKind(StrEnum):
    HELPFUL = "helpful"
    UNHELPFUL = "unhelpful"


@dataclass(frozen=True, slots=True)
class RecordFeedback:
    memory_id: str
    feedback: FeedbackKind


@dataclass(frozen=True, slots=True)
class RecordAccess:
    memory_id: str


@dataclass(frozen=True, slots=True)
class Forget:
    memory_id: str
    reason: str = "explicit"


@dataclass(frozen=True, slots=True)
class Promote:
    memory_id: str
    content: str | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class Sweep:
    page_size: int = 200

    def __post_init__(self) -> None:
        if self.page_size < 1:
            raise ValueError("page_size must be positive")

