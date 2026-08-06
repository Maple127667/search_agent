import asyncio
import json

import pytest

from search_agent.adapters.models import (
    ChatModelConfig,
    ModelProtocolError,
    OpenAICompatibleChatModel,
    StructuredOutputMode,
)
from search_agent.ports import LanguageModelPort, ModelMessage, ModelRequest, ModelRole

from .fakes import FakeTransport


def request(schema: str | None = None) -> ModelRequest:
    return ModelRequest(
        (ModelMessage(ModelRole.USER, "answer from evidence"),),
        temperature=0.1,
        max_output_tokens=99,
        response_schema=schema,
    )


def test_chat_maps_structured_request_and_usage() -> None:
    transport = FakeTransport(
        {
            "model": "fast-2026",
            "choices": [
                {"message": {"content": '{"claims":[]}'}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        }
    )
    model = OpenAICompatibleChatModel(
        transport,
        ChatModelConfig("chat-fast", parameters={"seed": 7}),
    )

    response = asyncio.run(model.complete(request('{"type":"object"}')))

    assert isinstance(model, LanguageModelPort)
    assert response.text == '{"claims":[]}'
    assert response.model_id == "fast-2026"
    assert response.usage.total_tokens == 15
    path, payload = transport.calls[0]
    assert path == "chat/completions"
    assert payload["max_tokens"] == 99
    assert payload["seed"] == 7
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "search_agent_response",
            "strict": True,
            "schema": {"type": "object"},
        },
    }


def test_json_object_mode_and_multiblock_content() -> None:
    transport = FakeTransport(
        {
            "choices": [
                {"message": {"content": [{"text": "part one"}, {"text": " + two"}]}}
            ],
            "usage": {"input_tokens": 2, "output_tokens": 4},
        }
    )
    model = OpenAICompatibleChatModel(
        transport,
        ChatModelConfig("reasoner", StructuredOutputMode.JSON_OBJECT),
    )

    response = asyncio.run(model.complete(request('{"type":"object"}')))

    assert response.text == "part one + two"
    assert response.model_id == "reasoner"
    assert response.finish_reason == "unknown"
    assert transport.calls[0][1]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": [{}]},
        {"choices": [{"message": {"content": ""}}]},
        {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": "x"}},
    ],
)
def test_rejects_invalid_chat_contract(payload: dict[str, object]) -> None:
    model = OpenAICompatibleChatModel(FakeTransport(payload), ChatModelConfig("chat-fast"))
    with pytest.raises(ModelProtocolError):
        asyncio.run(model.complete(request()))


def test_rejects_invalid_schema_before_transport() -> None:
    transport = FakeTransport()
    model = OpenAICompatibleChatModel(transport, ChatModelConfig("chat-fast"))
    with pytest.raises(ValueError, match="valid JSON"):
        asyncio.run(model.complete(request("{")))
    with pytest.raises(ValueError, match="JSON object"):
        asyncio.run(model.complete(request(json.dumps([]))))

