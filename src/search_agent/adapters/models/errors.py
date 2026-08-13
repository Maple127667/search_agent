"""Model adapter failures separated into transport and response-contract classes.

``ModelProtocolError`` is defined in the ports layer so application services
can catch it without depending on adapters. It is re-exported here for
backwards-compatible imports within the adapters package.
"""

from search_agent.ports.errors import ModelProtocolError

__all__ = ["ModelProtocolError", "ModelTransportError"]


class ModelTransportError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

