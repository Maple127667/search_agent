import asyncio

import pytest

from search_agent.application.ingestion import (
    ExtractorRegistry,
    IngestionService,
    IngestionStatus,
    IngestSource,
    InvalidExtractionError,
    KnowledgeNormalizer,
)
from search_agent.domain import NodeKind, Source, SourceKind
from search_agent.ports import ExtractedBlock, ExtractedDocument

from .fakes import FixedClock, InMemorySourceCatalog, TextExtractor


def make_command(content: bytes = b"Use a verified snapshot.") -> IngestSource:
    return IngestSource(
        uri="file:///examples/guide.txt",
        display_name="Guide",
        media_type="text/plain",
        kind=SourceKind.FILE,
        content=content,
    )


def make_service(
    catalog: InMemorySourceCatalog, extractor: TextExtractor
) -> IngestionService:
    return IngestionService(
        catalog,
        FixedClock(),
        ExtractorRegistry((extractor,)),
        KnowledgeNormalizer(),
    )


def test_service_is_idempotent_for_unchanged_content() -> None:
    catalog = InMemorySourceCatalog()
    extractor = TextExtractor()
    service = make_service(catalog, extractor)

    first = asyncio.run(service.ingest(make_command()))
    second = asyncio.run(service.ingest(make_command()))

    assert first.status is IngestionStatus.CREATED
    assert second.status is IngestionStatus.UNCHANGED
    assert first.revision.revision_id == second.revision.revision_id
    assert second.nodes == first.nodes
    assert catalog.commits == 1
    assert extractor.calls == 1


class LyingExtractor(TextExtractor):
    async def extract(self, source: Source, content: bytes) -> ExtractedDocument:
        return ExtractedDocument(
            None,
            "text/plain",
            (ExtractedBlock(NodeKind.PARAGRAPH, "text", 0),),
            "different@1",
        )


def test_service_rejects_mismatched_extractor_identity() -> None:
    catalog = InMemorySourceCatalog()
    service = make_service(catalog, LyingExtractor())

    with pytest.raises(InvalidExtractionError, match="expected"):
        asyncio.run(service.ingest(make_command()))
    assert catalog.commits == 0

