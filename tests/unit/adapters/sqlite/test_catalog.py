import asyncio
from datetime import UTC, datetime

import pytest

from search_agent.adapters.sqlite import SqliteCatalog, SqliteDatabase
from search_agent.domain import Snapshot, SnapshotState
from search_agent.ports import CatalogPort

from .conftest import nodes, revision, source


def test_round_trips_source_revision_nodes_and_preserves_requested_order() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        item_source = source()
        item_revision = revision(item_source)
        item_nodes = nodes(item_source, item_revision)

        asyncio.run(catalog.commit_ingestion(item_source, item_revision, item_nodes))

        assert isinstance(catalog, CatalogPort)
        assert asyncio.run(catalog.source_by_uri(item_source.uri)) == item_source
        assert (
            asyncio.run(
                catalog.revision_by_fingerprint(
                    item_source.source_id,
                    item_revision.fingerprint.algorithm,
                    item_revision.fingerprint.digest,
                )
            )
            == item_revision
        )
        assert asyncio.run(catalog.nodes_by_revision(item_revision.revision_id)) == item_nodes
        assert asyncio.run(catalog.nodes_by_ids(("node-restore", "missing", "node-backup"))) == (
            item_nodes[1],
            item_nodes[0],
        )


def test_ingestion_rejects_cross_revision_nodes_atomically() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        item_source = source()
        item_revision = revision(item_source)
        wrong_node = nodes(item_source, item_revision)[0]
        wrong_revision = revision(item_source, revision_id="revision-other")

        with pytest.raises(ValueError, match="all nodes"):
            asyncio.run(catalog.commit_ingestion(item_source, wrong_revision, (wrong_node,)))
        assert asyncio.run(catalog.source_by_uri(item_source.uri)) is None


def test_round_trips_snapshot_revisions() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        item_source = source()
        item_revision = revision(item_source)
        asyncio.run(
            catalog.commit_ingestion(item_source, item_revision, nodes(item_source, item_revision))
        )
        snapshot = Snapshot(
            "snapshot-1",
            datetime(2026, 1, 3, tzinfo=UTC),
            SnapshotState.BUILDING,
            (item_revision,),
        )

        asyncio.run(catalog.save_snapshot(snapshot))

        assert asyncio.run(catalog.snapshot_by_id("snapshot-1")) == snapshot
        assert asyncio.run(catalog.snapshot_by_id("missing")) is None
        assert asyncio.run(catalog.active_snapshot()) is None
