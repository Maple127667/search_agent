"""Model adapter failures separated into transport and response-contract classes."""


class ModelTransportError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ModelProtocolError(RuntimeError):
    """The provider returned success HTTP status with an invalid payload."""

