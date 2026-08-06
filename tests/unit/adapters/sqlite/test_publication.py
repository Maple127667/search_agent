import asyncio
from datetime import UTC, datetime

import pytest

from search_agent.adapters.sqlite import SqliteCatalog, SqliteDatabase, SqliteSnapshotPublication
from search_agent.domain import Snapshot, SnapshotState
from search_agent.ports import SnapshotPublicationPort

from .conftest import nodes, revision, source


def test_only_ready_snapshot_can_be_atomically_published() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        publication = SqliteSnapshotPublication(database)
        item_source = source()
        item_revision = revision(item_source)
        asyncio.run(
            catalog.commit_ingestion(item_source, item_revision, nodes(item_source, item_revision))
        )
        building = Snapshot(
            "snapshot-1", datetime(2026, 1, 3, tzinfo=UTC), SnapshotState.BUILDING, (item_revision,)
        )
        asyncio.run(catalog.save_snapshot(building))

        assert isinstance(publication, SnapshotPublicationPort)
        with pytest.raises(ValueError, match="not ready"):
            asyncio.run(publication.publish("snapshot-1"))
        with pytest.raises(LookupError, match="unknown"):
            asyncio.run(publication.publish("missing"))

        ready = Snapshot(
            "snapshot-1", datetime(2026, 1, 4, tzinfo=UTC), SnapshotState.READY, (item_revision,)
        )
        asyncio.run(catalog.save_snapshot(ready))
        asyncio.run(publication.publish("snapshot-1"))
        assert asyncio.run(publication.active_snapshot_id()) == "snapshot-1"
        assert asyncio.run(catalog.active_snapshot()) == ready
