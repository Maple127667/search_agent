"""Convert extracted structure into stable, source-addressable knowledge nodes."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.domain import KnowledgeNode, Locator, NodeKind, Source, SourceRevision, stable_id
from search_agent.ports import ExtractedBlock, ExtractedDocument

from .errors import NormalizationError


@dataclass(frozen=True, slots=True)
class NormalizationPolicy:
    target_chars: int = 1_000
    max_chars: int = 1_600
    overlap_chars: int = 120

    def __post_init__(self) -> None:
        if self.target_chars < 100:
            raise ValueError("target_chars must be at least 100")
        if self.max_chars < self.target_chars:
            raise ValueError("max_chars must be at least target_chars")
        if not 0 <= self.overlap_chars < self.target_chars:
            raise ValueError("overlap_chars must be smaller than target_chars")


class KnowledgeNormalizer:
    def __init__(self, policy: NormalizationPolicy | None = None) -> None:
        self._policy = policy or NormalizationPolicy()

    def normalize(
        self,
        source: Source,
        revision: SourceRevision,
        document: ExtractedDocument,
    ) -> tuple[KnowledgeNode, ...]:
        if not document.blocks:
            raise NormalizationError("extractor returned no knowledge blocks")
        ordinals = [block.ordinal for block in document.blocks]
        if len(ordinals) != len(set(ordinals)):
            raise NormalizationError("extracted block ordinals must be unique")

        nodes: list[KnowledgeNode] = []
        section_parents: dict[tuple[str, ...], str] = {}
        for block in sorted(document.blocks, key=lambda item: item.ordinal):
            slices = self._chunk_slices(block.text)
            for chunk_index, (start, end) in enumerate(slices):
                text = block.text[start:end].strip()
                parent_id = self._nearest_parent(section_parents, block.section_path)
                node_id = stable_id(
                    "node",
                    revision.revision_id,
                    str(block.ordinal),
                    str(chunk_index),
                    text,
                )
                locator = self._locator(source, revision, block, start, end)
                metadata = (
                    *block.metadata,
                    ("chunk_count", str(len(slices))),
                    ("chunk_index", str(chunk_index)),
                    ("extractor_id", document.extractor_id),
                )
                node = KnowledgeNode(
                    node_id=node_id,
                    kind=block.kind,
                    text=text,
                    locator=locator,
                    ordinal=len(nodes),
                    parent_id=parent_id,
                    title=block.title if chunk_index == 0 else None,
                    metadata=metadata,
                )
                nodes.append(node)
                if block.kind is NodeKind.SECTION and chunk_index == 0:
                    section_parents[block.section_path] = node.node_id
        return tuple(nodes)

    @staticmethod
    def _nearest_parent(
        section_parents: dict[tuple[str, ...], str], section_path: tuple[str, ...]
    ) -> str | None:
        for length in range(len(section_path), 0, -1):
            parent = section_parents.get(section_path[:length])
            if parent is not None:
                return parent
        return None

    def _chunk_slices(self, text: str) -> tuple[tuple[int, int], ...]:
        content_start = len(text) - len(text.lstrip())
        content_end = len(text.rstrip())
        if content_start == content_end:
            raise NormalizationError("extracted block text must not be blank")
        if content_end - content_start <= self._policy.max_chars:
            return ((content_start, content_end),)

        slices: list[tuple[int, int]] = []
        cursor = content_start
        while cursor < content_end:
            upper = min(cursor + self._policy.max_chars, content_end)
            if upper < content_end:
                lower = min(cursor + self._policy.target_chars, upper)
                boundary = self._best_boundary(text, lower, upper)
                end = boundary if boundary > cursor else upper
            else:
                end = content_end
            slices.append((cursor, end))
            if end >= content_end:
                break
            cursor = max(cursor + 1, end - self._policy.overlap_chars)
            while cursor < content_end and text[cursor].isspace():
                cursor += 1
        return tuple(slices)

    @staticmethod
    def _best_boundary(text: str, lower: int, upper: int) -> int:
        for marker in (
            "\n\n",
            "\u3002",
            "\uff01",
            "\uff1f",
            ". ",
            "! ",
            "? ",
            "\n",
            " ",
        ):
            position = text.rfind(marker, lower, upper)
            if position >= lower:
                return position + len(marker)
        return upper

    @staticmethod
    def _locator(
        source: Source,
        revision: SourceRevision,
        block: ExtractedBlock,
        chunk_start: int,
        chunk_end: int,
    ) -> Locator:
        char_start = None if block.char_start is None else block.char_start + chunk_start
        char_end = None if block.char_start is None else block.char_start + chunk_end
        return Locator(
            source_id=source.source_id,
            revision_id=revision.revision_id,
            uri=source.uri,
            section_path=block.section_path,
            page_number=block.page_number,
            line_start=block.line_start,
            line_end=block.line_end,
            char_start=char_start,
            char_end=char_end,
        )
