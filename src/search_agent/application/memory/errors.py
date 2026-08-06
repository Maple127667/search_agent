"""Expected memory lifecycle failures."""


class MemoryError(Exception):
    """Base class for memory failures."""


class MemoryNotFoundError(MemoryError):
    """Raised when a requested memory does not exist."""


class MemoryStoreContractError(MemoryError):
    """Raised when store pagination cannot make progress."""

