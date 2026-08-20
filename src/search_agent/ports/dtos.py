"""Versionable DTOs that cross application-to-adapter boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from math import isfinite

from search_agent.domain import MemoryItem, Metadata, NodeKind, as_utc, freeze_metadata


def _non_blank(value: str, field_name: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} must not be blank")
    return value


@dataclass(frozen=True, slots=True)
class ExtractedBlock:
    kind: NodeKind
    text: str
    ordinal: int
    section_path: tuple[str, ...] = field(default_factory=tuple)
    title: str | None = None
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    metadata: Metadata = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _non_blank(self.text, "text"))
        if self.ordinal < 0:
            raise ValueError("ordinal must be non-negative")
        object.__setattr__(self, "section_path", tuple(self.section_path))
        if self.title is not None:
            object.__setattr__(self, "title", _non_blank(self.title, "title"))
        if self.page_number is not None and self.page_number < 1:
            raise ValueError("page_number must be positive")
        if self.line_start is not None and self.line_start < 1:
            raise ValueError("line_start must be positive")
        if self.line_end is not None and self.line_start is None:
            raise ValueError("line_end requires line_start")
        if (
            self.line_start is not None
            and self.line_end is not None
            and self.line_end < self.line_start
        ):
            raise ValueError("line_end must not precede line_start")
        if self.char_start is not None and self.char_start < 0:
            raise ValueError("char_start must be non-negative")
        if self.char_end is not None and self.char_start is None:
            raise ValueError("char_end requires char_start")
        if (
            self.char_start is not None
            and self.char_end is not None
            and self.char_end < self.char_start
        ):
            raise ValueError("char_end must not precede char_start")
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    title: str | None
    media_type: str
    blocks: tuple[ExtractedBlock, ...]
    extractor_id: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.title is not None:
            object.__setattr__(self, "title", _non_blank(self.title, "title"))
        object.__setattr__(self, "media_type", _non_blank(self.media_type, "media_type"))
        object.__setattr__(self, "extractor_id", _non_blank(self.extractor_id, "extractor_id"))
        object.__setattr__(self, "blocks", tuple(self.blocks))
        object.__setattr__(
            self,
            "warnings",
            tuple(_non_blank(warning, "warning") for warning in self.warnings),
        )


@dataclass(frozen=True, slots=True)
class Embedding:
    values: tuple[float, ...]
    model_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", _non_blank(self.model_id, "model_id"))
        values = tuple(float(value) for value in self.values)
        if not values:
            raise ValueError("embedding values must not be empty")
        if not all(isfinite(value) for value in values):
            raise ValueError("embedding values must be finite")
        object.__setattr__(self, "values", values)

    @property
    def dimensions(self) -> int:
        return len(self.values)


@dataclass(frozen=True, slots=True)
class EmbeddedNode:
    node_id: str
    embedding: Embedding

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _non_blank(self.node_id, "node_id"))


@dataclass(frozen=True, slots=True)
class GraphEdge:
    source_node_id: str
    target_node_id: str
    relation: str
    weight: float = 1.0
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for field_name in ("source_node_id", "target_node_id", "relation"):
            object.__setattr__(self, field_name, _non_blank(getattr(self, field_name), field_name))
        if self.source_node_id == self.target_node_id:
            raise ValueError("graph edge cannot point to itself")
        if not 0.0 < self.weight <= 1.0:
            raise ValueError("graph edge weight must be within (0, 1]")
        object.__setattr__(
            self,
            "evidence_ids",
            tuple(dict.fromkeys(_non_blank(value, "evidence_id") for value in self.evidence_ids)),
        )


@dataclass(frozen=True, slots=True)
class ExtractedEntity:
    name: str
    kind: str
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _non_blank(self.name, "name"))
        object.__setattr__(self, "kind", _non_blank(self.kind, "kind"))
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("entity confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class EntityProjection:
    node_id: str
    content_digest: str
    entities: tuple[ExtractedEntity, ...]
    extractor_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _non_blank(self.node_id, "node_id"))
        object.__setattr__(
            self,
            "content_digest",
            _non_blank(self.content_digest, "content_digest").lower(),
        )
        object.__setattr__(self, "extractor_id", _non_blank(self.extractor_id, "extractor_id"))
        object.__setattr__(self, "entities", tuple(self.entities))


class ModelRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class ModelMessage:
    role: ModelRole
    content: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "content", _non_blank(self.content, "content"))


@dataclass(frozen=True, slots=True)
class ModelRequest:
    messages: tuple[ModelMessage, ...]
    temperature: float = 0.0
    max_output_tokens: int = 2_048
    response_schema: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "messages", tuple(self.messages))
        if not self.messages:
            raise ValueError("model request requires at least one message")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if self.response_schema is not None:
            object.__setattr__(
                self,
                "response_schema",
                _non_blank(self.response_schema, "response_schema"),
            )


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts must be non-negative")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    model_id: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str = "stop"

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _non_blank(self.text, "text"))
        object.__setattr__(self, "model_id", _non_blank(self.model_id, "model_id"))
        object.__setattr__(
            self, "finish_reason", _non_blank(self.finish_reason, "finish_reason")
        )


@dataclass(frozen=True, slots=True)
class DomainEvent:
    event_id: str
    name: str
    occurred_at: datetime
    payload: Metadata = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", _non_blank(self.event_id, "event_id"))
        object.__setattr__(self, "name", _non_blank(self.name, "name"))
        if self.occurred_at.tzinfo is None or self.occurred_at.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")
        object.__setattr__(self, "payload", freeze_metadata(self.payload))


@dataclass(frozen=True, slots=True)
class Job:
    job_id: str
    kind: str
    payload: Metadata = field(default_factory=tuple)
    attempts: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_id", _non_blank(self.job_id, "job_id"))
        object.__setattr__(self, "kind", _non_blank(self.kind, "kind"))
        object.__setattr__(self, "payload", freeze_metadata(self.payload))
        if self.attempts < 0:
            raise ValueError("attempts must be non-negative")


@dataclass(frozen=True, slots=True)
class MemoryPage:
    items: tuple[MemoryItem, ...]
    next_cursor: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))
        if self.next_cursor is not None:
            object.__setattr__(
                self,
                "next_cursor",
                _non_blank(self.next_cursor, "next_cursor"),
            )


@dataclass(frozen=True, slots=True)
class SourceSummary:
    """Latest-revision view of one source and its active publication status."""

    display_name: str
    uri: str
    media_type: str
    node_count: int
    latest_observed_at: datetime
    is_published: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "display_name", _non_blank(self.display_name, "display_name"))
        object.__setattr__(self, "uri", _non_blank(self.uri, "uri"))
        object.__setattr__(self, "media_type", _non_blank(self.media_type, "media_type"))
        object.__setattr__(
            self,
            "latest_observed_at",
            as_utc(self.latest_observed_at, "latest_observed_at"),
        )
        if self.node_count < 0:
            raise ValueError("node_count must be non-negative")
        if not isinstance(self.is_published, bool):
            raise TypeError("is_published must be a boolean")


@dataclass(frozen=True, slots=True)
class SourceSummaryPage:
    """Bounded active-snapshot source summaries and whole-snapshot totals."""

    items: tuple[SourceSummary, ...]
    total_sources: int
    total_nodes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))
        if self.total_sources < len(self.items):
            raise ValueError("total_sources must cover every returned source")
        if self.total_nodes < sum(item.node_count for item in self.items):
            raise ValueError("total_nodes must cover every returned node")
