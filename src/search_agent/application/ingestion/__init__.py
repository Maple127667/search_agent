"""Source discovery-to-canonical-knowledge ingestion capability."""

from .commands import IngestionResult, IngestionStatus, IngestSource
from .errors import (
    IngestionError,
    InvalidExtractionError,
    NormalizationError,
    UnsupportedSourceError,
)
from .normalizer import KnowledgeNormalizer, NormalizationPolicy
from .registry import ExtractorRegistry
from .service import IngestionService

__all__ = [
    "ExtractorRegistry",
    "IngestSource",
    "IngestionError",
    "IngestionResult",
    "IngestionService",
    "IngestionStatus",
    "InvalidExtractionError",
    "KnowledgeNormalizer",
    "NormalizationError",
    "NormalizationPolicy",
    "UnsupportedSourceError",
]

