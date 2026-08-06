from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from search_agent.domain import KnowledgeNode, NodeKind, Source, SourceRevision
from search_agent.ports import ExtractedBlock, ExtractedDocument


class FixedClock:
    def now(self) -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC)


class InMemorySourceCatalog:
    def __init__(self) -> None:
        self.sources: dict[str, Source] = {}
        self.revisions: dict[str, SourceRevision] = {}
        self.nodes: dict[str, tuple[KnowledgeNode, ...]] = {}
        self.commits = 0

    async def commit_ingestion(
        self, source: Source, revision: SourceRevision, nodes: Sequence[KnowledgeNode]
    ) -> None:
        self.sources[source.uri] = source
        self.revisions[revision.revision_id] = revision
        self.nodes[revision.revision_id] = tuple(nodes)
        self.commits += 1

    async def source_by_uri(self, uri: str) -> Source | None:
        return self.sources.get(uri)

    async def revision_by_fingerprint(
        self, source_id: str, algorithm: str, digest: str
    ) -> SourceRevision | None:
        return next(
            (
                revision
                for revision in self.revisions.values()
                if revision.source_id == source_id
                and revision.fingerprint.algorithm == algorithm
                and revision.fingerprint.digest == digest
            ),
            None,
        )

    async def nodes_by_revision(self, revision_id: str) -> tuple[KnowledgeNode, ...]:
        return self.nodes.get(revision_id, ())


class TextExtractor:
    extractor_id = "text@1"

    def __init__(self) -> None:
        self.calls = 0

    def supports(self, media_type: str, uri: str) -> bool:
        return media_type == "text/plain"

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        self.calls += 1
        text = content.decode("utf-8")
        return ExtractedDocument(
            title=source.display_name,
            media_type=source.media_type,
            blocks=(
                ExtractedBlock(
                    kind=NodeKind.PARAGRAPH,
                    text=text,
                    ordinal=0,
                    char_start=0,
                ),
            ),
            extractor_id=self.extractor_id,
        )
