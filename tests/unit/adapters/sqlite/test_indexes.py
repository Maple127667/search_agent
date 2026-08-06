import asyncio
from datetime import UTC, datetime

from search_agent.adapters.sqlite import (
    SqliteCatalog,
    SqliteDatabase,
    SqliteLexicalIndex,
    SqliteStructuralIndex,
)
from search_agent.domain import Query, QueryFilter, RetrievalRoute
from search_agent.ports import LexicalIndexPort, StructuralIndexPort

from .conftest import nodes, revision, source


def test_fts5_search_ranks_content_and_honors_filters() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        lexical = SqliteLexicalIndex(database)
        item_source = source()
        item_revision = revision(item_source)
        item_nodes = nodes(item_source, item_revision)
        asyncio.run(catalog.commit_ingestion(item_source, item_revision, item_nodes))
        asyncio.run(lexical.build_snapshot("snapshot-1", item_nodes))

        result = asyncio.run(lexical.search("snapshot-1", Query("q1", "verified backup"), 5))

        assert isinstance(lexical, LexicalIndexPort)
        assert [candidate.view.node_id for candidate in result] == ["node-backup"]
        assert result[0].route is RetrievalRoute.LEXICAL
        filtered = Query("q2", "backup", filters=QueryFilter(tags=("untrusted",)))
        assert asyncio.run(lexical.search("snapshot-1", filtered, 5)) == ()
        asyncio.run(lexical.drop_snapshot("snapshot-1"))
        assert asyncio.run(lexical.search("snapshot-1", Query("q3", "backup"), 5)) == ()


def test_structural_search_prefers_titles_and_honors_time_filter() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        structural = SqliteStructuralIndex(database)
        item_source = source()
        item_revision = revision(item_source)
        item_nodes = nodes(item_source, item_revision)
        asyncio.run(catalog.commit_ingestion(item_source, item_revision, item_nodes))
        asyncio.run(structural.build_snapshot("snapshot-1", item_nodes))

        result = asyncio.run(
            structural.search("snapshot-1", Query("q1", "backup policy section"), 5)
        )

        assert isinstance(structural, StructuralIndexPort)
        assert result[0].view.node_id == "node-backup"
        too_new = QueryFilter(modified_after=datetime(2026, 2, 1, tzinfo=UTC))
        assert (
            asyncio.run(structural.search("snapshot-1", Query("q2", "backup", filters=too_new), 5))
            == ()
        )
        asyncio.run(structural.drop_snapshot("snapshot-1"))
