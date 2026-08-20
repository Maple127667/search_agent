import asyncio
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from search_agent.adapters.sqlite import SqliteCatalog, SqliteDatabase
from search_agent.domain import ContentFingerprint, Snapshot, SnapshotState, SourceRevision
from search_agent.ports import (
    CatalogPort,
    CorpusCatalogPort,
    IngestionCatalogPort,
    RevisionReaderPort,
)

from .conftest import nodes, revision, source


def test_round_trips_source_revision_nodes_and_preserves_requested_order() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        item_source = source()
        item_revision = revision(item_source)
        item_nodes = nodes(item_source, item_revision)

        asyncio.run(catalog.commit_ingestion(item_source, item_revision, item_nodes))

        assert isinstance(catalog, CatalogPort)
        assert isinstance(catalog, IngestionCatalogPort)
        assert isinstance(catalog, CorpusCatalogPort)
        assert isinstance(catalog, RevisionReaderPort)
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


def test_returns_only_latest_revision_for_each_source() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        item_source = source()
        first = revision(item_source)
        second = SourceRevision(
            "revision-2",
            item_source.source_id,
            ContentFingerprint("sha256", "cd" * 32),
            datetime(2026, 1, 3, tzinfo=UTC),
            43,
            "test-extractor-v1",
        )
        asyncio.run(catalog.commit_ingestion(item_source, first, nodes(item_source, first)))
        second_nodes = tuple(
            replace(
                node,
                node_id=f"{node.node_id}-v2",
                locator=replace(node.locator, revision_id=second.revision_id),
            )
            for node in nodes(item_source, first)
        )
        asyncio.run(catalog.commit_ingestion(item_source, second, second_nodes))

        assert asyncio.run(catalog.latest_revisions()) == (second,)


def test_source_summaries_use_snapshot_revision_and_preserve_same_names() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        item_source = source()
        first = revision(item_source)
        first_nodes = nodes(item_source, first)
        second = SourceRevision(
            "revision-current",
            item_source.source_id,
            ContentFingerprint("sha256", "ef" * 32),
            datetime(2026, 1, 4, tzinfo=UTC),
            44,
            "test-extractor-v1",
        )
        second_nodes = (
            replace(
                first_nodes[0],
                node_id="node-current",
                locator=replace(first_nodes[0].locator, revision_id=second.revision_id),
            ),
        )
        other_source = source(source_id="source-2")
        other_revision = revision(other_source, revision_id="revision-other")
        other_nodes = tuple(
            replace(
                node,
                node_id=f"{node.node_id}-other",
                locator=replace(
                    node.locator,
                    source_id=other_source.source_id,
                    revision_id=other_revision.revision_id,
                    uri=other_source.uri,
                ),
            )
            for node in nodes(other_source, other_revision)
        )
        asyncio.run(catalog.commit_ingestion(item_source, first, first_nodes))
        asyncio.run(catalog.commit_ingestion(item_source, second, second_nodes))
        asyncio.run(catalog.commit_ingestion(other_source, other_revision, other_nodes))
        snapshot = Snapshot(
            "snapshot-current",
            datetime(2026, 1, 5, tzinfo=UTC),
            SnapshotState.READY,
            (second, other_revision),
        )
        asyncio.run(catalog.save_snapshot(snapshot))

        page = asyncio.run(catalog.source_summaries("snapshot-current", 0, 1))
        second_page = asyncio.run(catalog.source_summaries("snapshot-current", 1, 1))

    assert page.total_sources == 2
    assert page.total_nodes == len(second_nodes) + len(other_nodes)
    assert len(page.items) == 1
    entry = page.items[0]
    assert entry.display_name == "Example handbook"
    assert entry.node_count in (len(second_nodes), len(other_nodes))
    assert second_page.items[0].uri != entry.uri


def test_source_summaries_are_empty_for_unknown_snapshot() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        page = asyncio.run(catalog.source_summaries("missing", 0, 100))
        assert page.items == ()
        assert page.total_sources == 0
        assert page.total_nodes == 0


def test_source_summaries_include_unpublished_latest_revisions() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        item_source = source()
        item_revision = revision(item_source)
        item_nodes = nodes(item_source, item_revision)
        asyncio.run(catalog.commit_ingestion(item_source, item_revision, item_nodes))

        page = asyncio.run(catalog.source_summaries(None, 0, 100))

    assert page.total_sources == 1
    assert page.total_nodes == len(item_nodes)
    assert page.items[0].display_name == item_source.display_name
    assert page.items[0].is_published is False
