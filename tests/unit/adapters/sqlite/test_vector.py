import asyncio

import pytest

from search_agent.adapters.sqlite import SqliteCatalog, SqliteDatabase, SqliteVectorIndex
from search_agent.domain import Query, RetrievalRoute
from search_agent.ports import EmbeddedNode, Embedding, VectorIndexPort

from .conftest import nodes, revision, source


def test_exact_cosine_search_round_trips_persistent_vectors() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        vector = SqliteVectorIndex(database)
        item_source = source()
        item_revision = revision(item_source)
        item_nodes = nodes(item_source, item_revision)
        asyncio.run(catalog.commit_ingestion(item_source, item_revision, item_nodes))
        asyncio.run(
            vector.build_snapshot(
                "snapshot-1",
                (
                    EmbeddedNode("node-backup", Embedding((1.0, 0.0), "embed-v1")),
                    EmbeddedNode("node-restore", Embedding((0.0, 1.0), "embed-v1")),
                ),
            )
        )

        result = asyncio.run(
            vector.search(
                "snapshot-1", Query("q1", "backup"), Embedding((0.9, 0.1), "embed-v1"), 2
            )
        )

        assert isinstance(vector, VectorIndexPort)
        assert [candidate.view.node_id for candidate in result] == [
            "node-backup",
            "node-restore",
        ]
        assert result[0].route is RetrievalRoute.SEMANTIC
        assert result[0].normalized_score == 1.0
        assert result[1].normalized_score == 0.0


def test_rejects_mixed_builds_and_mismatched_query_embeddings() -> None:
    with SqliteDatabase() as database:
        vector = SqliteVectorIndex(database)
        mixed = (
            EmbeddedNode("node-1", Embedding((1.0, 0.0), "embed-v1")),
            EmbeddedNode("node-2", Embedding((1.0,), "embed-v2")),
        )

        with pytest.raises(ValueError, match="one model and dimension"):
            asyncio.run(vector.build_snapshot("snapshot-1", mixed))

        asyncio.run(
            vector.build_snapshot(
                "snapshot-1", (EmbeddedNode("node-1", Embedding((1.0,), "embed-v1")),)
            )
        )
        with pytest.raises(ValueError, match="model mismatch"):
            asyncio.run(
                vector.search(
                    "snapshot-1", Query("q1", "x"), Embedding((1.0,), "embed-v2"), 1
                )
            )
        with pytest.raises(ValueError, match="dimension mismatch"):
            asyncio.run(
                vector.search(
                    "snapshot-1", Query("q2", "x"), Embedding((1.0, 0.0), "embed-v1"), 1
                )
            )


def test_empty_zero_and_dropped_snapshots_are_safe() -> None:
    with SqliteDatabase() as database:
        vector = SqliteVectorIndex(database)
        with pytest.raises(ValueError, match="at least one"):
            asyncio.run(vector.build_snapshot("snapshot-1", ()))
        assert (
            asyncio.run(
                vector.search(
                    "missing", Query("q1", "x"), Embedding((0.0, 0.0), "embed-v1"), 0
                )
            )
            == ()
        )
        asyncio.run(
            vector.build_snapshot(
                "snapshot-1", (EmbeddedNode("node-1", Embedding((0.0, 0.0), "embed-v1")),)
            )
        )
        asyncio.run(vector.drop_snapshot("snapshot-1"))
        assert (
            asyncio.run(
                vector.search(
                    "snapshot-1", Query("q2", "x"), Embedding((0.0, 0.0), "embed-v1"), 1
                )
            )
            == ()
        )
