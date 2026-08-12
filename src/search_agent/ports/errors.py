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
