from collections.abc import Mapping

from search_agent.adapters.models.transport import JsonObject


class FakeTransport:
    def __init__(self, *responses: JsonObject) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def post(self, path: str, payload: Mapping[str, object]) -> JsonObject:
        self.calls.append((path, dict(payload)))
        return self.responses.pop(0)

