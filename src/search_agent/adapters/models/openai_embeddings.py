"""OpenAI-compatible batched embeddings implementation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from search_agent.ports import Embedding

from .errors import ModelProtocolError
from .transport import JsonTransport


@dataclass(frozen=True, slots=True)
class EmbeddingModelConfig:
    model_id: str
    dimensions: int
    batch_size: int = 64
    send_dimensions: bool = True

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be blank")
        if self.dimensions < 1 or self.batch_size < 1:
            raise ValueError("dimensions and batch_size must be positive")


class OpenAICompatibleEmbedder:
    def __init__(self, transport: JsonTransport, config: EmbeddingModelConfig) -> None:
        self._transport = transport
        self._config = config

    @property
    def model_id(self) -> str:
        return self._config.model_id

    @property
    def dimensions(self) -> int:
        return self._config.dimensions

    async def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        values = tuple(texts)
        if not values:
            return ()
        output: list[Embedding] = []
        for offset in range(0, len(values), self._config.batch_size):
            batch = values[offset : offset + self._config.batch_size]
            payload: dict[str, object] = {
                "model": self.model_id,
                "input": list(batch),
                "encoding_format": "float",
            }
            if self._config.send_dimensions:
                payload["dimensions"] = self.dimensions
            response = await self._transport.post("embeddings", payload)
            output.extend(self._parse(response.get("data"), len(batch)))
        return tuple(output)

    def _parse(self, value: object, expected: int) -> tuple[Embedding, ...]:
        if not isinstance(value, list) or len(value) != expected:
            raise ModelProtocolError("embedding response count does not match input count")
        indexed: list[tuple[int, Embedding]] = []
        for fallback_index, item in enumerate(value):
            if not isinstance(item, dict):
                raise ModelProtocolError("embedding response item must be an object")
            index = item.get("index", fallback_index)
            vector = item.get("embedding")
            if not isinstance(index, int) or not isinstance(vector, list):
                raise ModelProtocolError("embedding response item has invalid index or vector")
            if not all(isinstance(number, (int, float)) for number in vector):
                raise ModelProtocolError("embedding vector must contain only numbers")
            embedding = Embedding(tuple(float(number) for number in vector), self.model_id)
            if embedding.dimensions != self.dimensions:
                raise ModelProtocolError(
                    f"embedding dimension mismatch: expected {self.dimensions}, "
                    f"received {embedding.dimensions}"
                )
            indexed.append((index, embedding))
        indexed.sort(key=lambda pair: pair[0])
        if [index for index, _ in indexed] != list(range(expected)):
            raise ModelProtocolError("embedding response indexes are not contiguous")
        return tuple(embedding for _, embedding in indexed)
