"""Expected failures from snapshot construction and publication."""


class IndexingError(Exception):
    """Base class for indexing failures."""


class IndexBuildError(IndexingError):
    """Raised when one or more snapshot components fail to build."""


class EmbeddingContractError(IndexBuildError):
    """Raised when an embedder violates cardinality, model, or dimension contracts."""


class SnapshotPublishError(IndexingError):
    """Raised when a ready snapshot cannot be made visible."""

