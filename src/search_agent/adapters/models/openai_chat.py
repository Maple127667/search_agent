"""OpenAI-compatible Chat Completions implementation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from search_agent.ports import ModelRequest, ModelResponse, TokenUsage

from .errors import ModelProtocolError
from .transport import JsonObject, JsonTransport


class StructuredOutputMode(StrEnum):
    JSON_SCHEMA = "json_schema"
    JSON_OBJECT = "json_object"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class ChatModelConfig:
    model_id: str
    structured_output: StructuredOutputMode = StructuredOutputMode.JSON_SCHEMA
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be blank")
        object.__setattr__(self, "parameters", dict(self.parameters))


class OpenAICompatibleChatModel:
    def __init__(self, transport: JsonTransport, config: ChatModelConfig) -> None:
        self._transport = transport
        self._config = config

    @property
    def model_id(self) -> str:
        return self._config.model_id

    async def complete(self, request: ModelRequest) -> ModelResponse:
        payload: JsonObject = {
            "model": self.model_id,
            "messages": [
                {"role": message.role.value, "content": message.content}
                for message in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            **self._config.parameters,
        }
        if (
            request.response_schema
            and self._config.structured_output is not StructuredOutputMode.NONE
        ):
            payload["response_format"] = self._response_format(request.response_schema)
        response = await self._transport.post("chat/completions", payload)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ModelProtocolError("chat response requires at least one choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ModelProtocolError("chat choice is missing its message")
        content = self._content(message.get("content"))
        model = response.get("model", self.model_id)
        if not isinstance(model, str) or not model.strip():
            raise ModelProtocolError("chat response model identifier is invalid")
        finish_reason = choice.get("finish_reason") or "unknown"
        if not isinstance(finish_reason, str):
            finish_reason = "unknown"
        return ModelResponse(content, model, self._usage(response.get("usage")), finish_reason)

    def _response_format(self, schema_text: str) -> JsonObject:
        if self._config.structured_output is StructuredOutputMode.JSON_OBJECT:
            return {"type": "json_object"}
        try:
            schema = json.loads(schema_text)
        except json.JSONDecodeError as error:
            raise ValueError("response_schema must contain valid JSON") from error
        if not isinstance(schema, dict):
            raise ValueError("response_schema must contain a JSON object")
        return {
            "type": "json_schema",
            "json_schema": {"name": "search_agent_response", "strict": True, "schema": schema},
        }

    @staticmethod
    def _content(value: object) -> str:
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, dict):
                    part = item.get("text")
                    if isinstance(part, str):
                        parts.append(part)
            text = "".join(parts)
            if text.strip():
                return text
        raise ModelProtocolError("chat response message contains no text")

    @staticmethod
    def _usage(value: object) -> TokenUsage:
        if not isinstance(value, dict):
            return TokenUsage()
        input_tokens = value.get("prompt_tokens", value.get("input_tokens", 0))
        output_tokens = value.get("completion_tokens", value.get("output_tokens", 0))
        if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
            raise ModelProtocolError("chat token usage must contain integer counts")
        return TokenUsage(input_tokens, output_tokens)
