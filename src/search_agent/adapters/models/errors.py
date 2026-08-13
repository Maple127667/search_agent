"""Model adapter failures separated into transport and response-contract classes.

Both exceptions are defined in the ports layer and re-exported here for
backwards-compatible imports within the adapters package.
"""

from search_agent.ports.errors import ModelProtocolError, ModelTransportError

__all__ = ["ModelProtocolError", "ModelTransportError"]

