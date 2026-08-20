"""Idempotent source ingestion use case."""

from __future__ import annotations

from search_agent.domain import ContentFingerprint, Source, SourceRevision, stable_id
from search_agent.ports import ClockPort, IngestionCatalogPort

from .commands import IngestionResult, IngestionStatus, IngestSource
from .errors import InvalidExtractionError
from .normalizer import KnowledgeNormalizer
from .registry import ExtractorRegistry


class IngestionService:
    def __init__(
        self,
        catalog: IngestionCatalogPort,
        clock: ClockPort,
        extractors: ExtractorRegistry,
        normalizer: KnowledgeNormalizer,
    ) -> None:
        self._catalog = catalog
        self._clock = clock
        self._extractors = extractors
        self._normalizer = normalizer

    async def ingest(self, command: IngestSource) -> IngestionResult:
        source = await self._source_for(command)
        fingerprint = ContentFingerprint.sha256_bytes(command.content)
        existing = await self._catalog.revision_by_fingerprint(
            source.source_id, fingerprint.algorithm, fingerprint.digest
        )
        if existing is not None:
            nodes = await self._catalog.nodes_by_revision(existing.revision_id)
            return IngestionResult(IngestionStatus.UNCHANGED, source, existing, nodes)

        extractor = self._extractors.select(command.media_type, command.uri)
        revision = SourceRevision(
            revision_id=stable_id(
                "revision",
                source.source_id,
                fingerprint.algorithm,
                fingerprint.digest,
                extractor.extractor_id,
            ),
            source_id=source.source_id,
            fingerprint=fingerprint,
            observed_at=self._clock.now(),
            byte_size=len(command.content),
            extractor_version=extractor.extractor_id,
            source_modified_at=command.source_modified_at,
        )
        document = await extractor.extract(source, command.content)
        if document.extractor_id != extractor.extractor_id:
            mismatch = (
                f"extractor returned id {document.extractor_id!r}; "
                f"expected {extractor.extractor_id!r}"
            )
            raise InvalidExtractionError(
                mismatch
            )
        nodes = self._normalizer.normalize(source, revision, document)
        await self._catalog.commit_ingestion(source, revision, nodes)
        return IngestionResult(
            IngestionStatus.CREATED,
            source,
            revision,
            nodes,
            document.warnings,
        )

    async def _source_for(self, command: IngestSource) -> Source:
        existing = await self._catalog.source_by_uri(command.uri)
        if existing is not None:
            return existing
        return Source(
            source_id=stable_id("source", command.kind.value, command.uri),
            uri=command.uri,
            kind=command.kind,
            display_name=command.display_name,
            media_type=command.media_type,
            metadata=command.metadata,
        )
