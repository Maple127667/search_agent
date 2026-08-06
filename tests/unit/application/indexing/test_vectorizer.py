import asyncio

import pytest

from search_agent.application.indexing import (
    EmbeddingContractError,
    NodeVectorizer,
    VectorizationPolicy,
)

from .fakes import EmbedderStub, make_node, make_revision


def test_vectorizer_preserves_order_across_concurrent_batches() -> None:
    revision = make_revision()
    nodes = tuple(make_node(revision, index) for index in range(5))
    embedder = EmbedderStub()
    vectorizer = NodeVectorizer(embedder, VectorizationPolicy(batch_size=2, max_concurrency=2))

    embedded = asyncio.run(vectorizer.vectorize(nodes))

    assert [item.node_id for item in embedded] == [node.node_id for node in nodes]
    assert embedder.batch_sizes == [2, 2, 1]


def test_vectorizer_rejects_cardinality_mismatch() -> None:
    revision = make_revision()
    vectorizer = NodeVectorizer(EmbedderStub(wrong_count=True))

    with pytest.raises(EmbeddingContractError, match="vectors"):
        asyncio.run(vectorizer.vectorize((make_node(revision),)))

