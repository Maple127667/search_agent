"""Cold graph build failures."""


class GraphBuildError(Exception):
    """Base class for cold graph failures."""


class EntityExtractionContractError(GraphBuildError):
    """Raised when an entity extractor returns incomplete or foreign projections."""

