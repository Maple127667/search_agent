import asyncio

import pytest

from search_agent.adapters.models import (
    EmbeddingModelConfig,
    ModelProtocolError,
    OpenAICompatibleEmbedder,
)
from search_agent.ports import EmbedderPort

from .fakes import FakeTransport


def test_batches_embeddings_and_restores_provider_index_order() -> None:
    transport = FakeTransport(
        {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        },
        {"data": [{"index": 0, "embedding": [0.5, 0.5]}]},
    )
    embedder = OpenAICompatibleEmbedder(
        transport, EmbeddingModelConfig("ali-text-embedding-v4", 2, batch_size=2)
    )

    result = asyncio.run(embedder.embed(("first", "second", "third")))

    assert isinstance(embedder, EmbedderPort)
    assert [embedding.values for embedding in result] == [
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.5),
    ]
    assert [call[1]["input"] for call in transport.calls] == [
        ["first", "second"],
        ["third"],
    ]
    assert all(call[1]["dimensions"] == 2 for call in transport.calls)
    assert asyncio.run(embedder.embed(())) == ()


def test_send_dimensions_false_omits_dimensions_param() -> None:
    """Gateways that reject the `dimensions` param (e.g. litellm for newer
    embedding models) must be able to opt out without losing native dim parity."""
    transport = FakeTransport(
        {"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
    )
    embedder = OpenAICompatibleEmbedder(
        transport,
        EmbeddingModelConfig("ali-text-embedding-v4", 2, send_dimensions=False),
    )

    asyncio.run(embedder.embed(("first",)))

    payload = transport.calls[0][1]
    assert "dimensions" not in payload
    assert payload["model"] == "ali-text-embedding-v4"
    assert payload["input"] == ["first"]


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{}],
        [{"index": 0, "embedding": [1.0]}],
        [{"index": 2, "embedding": [1.0, 0.0]}],
        [{"index": 0, "embedding": ["x", 0.0]}],
    ],
)
def test_rejects_invalid_embedding_contract(data: list[object]) -> None:
    embedder = OpenAICompatibleEmbedder(
        FakeTransport({"data": data}), EmbeddingModelConfig("embed-v1", 2)
    )
    with pytest.raises(ModelProtocolError):
        asyncio.run(embedder.embed(("value",)))
