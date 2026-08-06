"""Canonical knowledge nodes and exact original-source locators."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from ._validation import Metadata, freeze_metadata, require_non_blank


class NodeKind(StrEnum):
    DOCUMENT = "document"
    SECTION = "section"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    CONVERSATION_TURN = "conversation_turn"


@dataclass(frozen=True, slots=True)
class Locator:
    source_id: str
    revision_id: str
    uri: str
    section_path: tuple[str, ...] = field(default_factory=tuple)
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", require_non_blank(self.source_id, "source_id"))
        object.__setattr__(
            self, "revision_id", require_non_blank(self.revision_id, "revision_id")
        )
        object.__setattr__(self, "uri", require_non_blank(self.uri, "uri"))
        object.__setattr__(
            self,
            "section_path",
            tuple(require_non_blank(part, "section_path part") for part in self.section_path),
        )
        self._validate_positive("page_number", self.page_number)
        self._validate_positive("line_start", self.line_start)
        self._validate_positive("line_end", self.line_end)
        self._validate_non_negative("char_start", self.char_start)
        self._validate_non_negative("char_end", self.char_end)
        self._validate_range("line", self.line_start, self.line_end)
        self._validate_range("char", self.char_start, self.char_end)

    @staticmethod
    def _validate_positive(field_name: str, value: int | None) -> None:
        if value is not None and value < 1:
            raise ValueError(f"{field_name} must be positive")

    @staticmethod
    def _validate_non_negative(field_name: str, value: int | None) -> None:
        if value is not None and value < 0:
            raise ValueError(f"{field_name} must be non-negative")

    @staticmethod
    def _validate_range(label: str, start: int | None, end: int | None) -> None:
        if end is not None and start is None:
            raise ValueError(f"{label}_end requires {label}_start")
        if start is not None and end is not None and end < start:
            raise ValueError(f"{label}_end must not precede {label}_start")


@dataclass(frozen=True, slots=True)
class KnowledgeNode:
    node_id: str
    kind: NodeKind
    text: str
    locator: Locator
    ordinal: int
    parent_id: str | None = None
    title: str | None = None
    metadata: Metadata = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", require_non_blank(self.node_id, "node_id"))
        object.__setattr__(self, "text", require_non_blank(self.text, "text"))
        if self.ordinal < 0:
            raise ValueError("ordinal must be non-negative")
        if self.parent_id is not None:
            object.__setattr__(
                self, "parent_id", require_non_blank(self.parent_id, "parent_id")
            )
            if self.parent_id == self.node_id:
                raise ValueError("a knowledge node cannot be its own parent")
        if self.title is not None:
            object.__setattr__(self, "title", require_non_blank(self.title, "title"))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class EvidenceView:
    node_id: str
    text: str
    locator: Locator
    title: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", require_non_blank(self.node_id, "node_id"))
        object.__setattr__(self, "text", require_non_blank(self.text, "text"))
        if self.title is not None:
            object.__setattr__(self, "title", require_non_blank(self.title, "title"))

    @classmethod
    def from_node(cls, node: KnowledgeNode, *, text: str | None = None) -> EvidenceView:
        return cls(
            node_id=node.node_id,
            text=node.text if text is None else text,
            locator=node.locator,
            title=node.title,
        )

