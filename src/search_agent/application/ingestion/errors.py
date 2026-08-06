"""Expected ingestion failures exposed to interfaces."""


class IngestionError(Exception):
    """Base class for ingestion failures."""


class UnsupportedSourceError(IngestionError):
    """Raised when no extractor accepts the source."""


class InvalidExtractionError(IngestionError):
    """Raised when extractor output violates its declared contract."""


class NormalizationError(IngestionError):
    """Raised when extracted content cannot produce canonical knowledge."""

