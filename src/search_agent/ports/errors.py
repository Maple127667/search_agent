"""Port-level exceptions that application code may catch.

These exceptions describe contract violations raised by port implementations
(adapters). Defining them in the ports layer lets application services catch
them without depending on the adapters layer, preserving dependency direction.
"""

from __future__ import annotations


class ModelProtocolError(RuntimeError):
    """A model port implementation returned a success-status payload that
    violates the response contract (e.g. empty content, missing fields).

    Application services treat this as a retryable failure: the model was
    reachable but produced an unusable response, so the repair loop may
    attempt another call rather than bubbling a transport-level error.
    """


class ModelTransportError(RuntimeError):
    """A model port remained unavailable after its bounded transport retries.

    Application services do not repeat this as a format-repair attempt because
    the adapter already owns retry/backoff. Interfaces may map it to a stable
    availability status without importing the concrete model adapter.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
