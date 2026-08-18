from collections.abc import Mapping

from search_agent.adapters.models.transport import JsonObject
from search_agent.ports import ModelTransportError


class FakeTransport:
    def __init__(self, *responses: JsonObject) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def post(self, path: str, payload: Mapping[str, object]) -> JsonObject:
        self.calls.append((path, dict(payload)))
        return self.responses.pop(0)


class FlakyFormatTransport:
    """Rejects response_format with HTTP 400 once, then accepts the plain payload."""

    def __init__(self, response: JsonObject) -> None:
        self._response = response
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def post(self, path: str, payload: Mapping[str, object]) -> JsonObject:
        self.calls.append((path, dict(payload)))
        if "response_format" in payload:
            raise ModelTransportError(
                "model endpoint HTTP 400: This response_format type is unavailable now",
                status_code=400,
            )
        return self._response

