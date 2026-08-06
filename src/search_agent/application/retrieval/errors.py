"""Expected retrieval planning and execution failures."""


class RetrievalError(Exception):
    """Base class for retrieval failures."""


class NoActiveSnapshotError(RetrievalError):
    """Raised when no immutable index snapshot is published."""


class RetrievalPlanningError(RetrievalError):
    """Raised when a plan cannot produce an executable recall path."""


class RetrievalUnavailableError(RetrievalError):
    """Raised when every configured recall route fails."""


class RouteContractError(RetrievalError):
    """Raised when a recall adapter returns invalid route-specific candidates."""

