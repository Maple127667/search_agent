import asyncio
from datetime import UTC, datetime

from search_agent.adapters.segmentation import JiebaSegmenter
from search_agent.adapters.sqlite import (
    SqliteCatalog,
    SqliteDatabase,
    SqliteLexicalIndex,
    SqliteStructuralIndex,
)
from search_agent.domain import (
    ContentFingerprint,
    KnowledgeNode,
    Locator,
    NodeKind,
    Query,
    QueryFilter,
    RetrievalRoute,
    Source,
    SourceKind,
    SourceRevision,
)
from search_agent.ports import LexicalIndexPort, StructuralIndexPort

from .conftest import nodes, revision, source


def _cjk_fixture() -> tuple[Source, SourceRevision, tuple[KnowledgeNode, ...]]:
    cjk_source = Source(
        "source-cn",
        "file:///examples/handbook-cn.md",
        SourceKind.FILE,
        "中文运维手册",
        "text/markdown",
        (),
    )
    cjk_revision = SourceRevision(
        "revision-cn",
        cjk_source.source_id,
        ContentFingerprint("sha256", "cd" * 32),
        datetime(2026, 1, 2, tzinfo=UTC),
        48,
        "test-extractor-v1",
        datetime(2026, 1, 1, tzinfo=UTC),
    )
    cjk_nodes = (
        KnowledgeNode(
            "node-recovery-drill",
            NodeKind.SECTION,
            "每季度执行恢复演练并记录结果",
            Locator(
                cjk_source.source_id,
                cjk_revision.revision_id,
                cjk_source.uri,
                ("灾难恢复", "恢复演练"),
                line_start=1,
                line_end=1,
            ),
            0,
            title="恢复演练",
        ),
    )
    return cjk_source, cjk_revision, cjk_nodes


def test_fts5_search_ranks_content_and_honors_filters() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        lexical = SqliteLexicalIndex(database, JiebaSegmenter())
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
        structural = SqliteStructuralIndex(database, JiebaSegmenter())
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


def test_fts5_matches_cjk_query() -> None:
    """jieba segmentation regression: word-level segmented CJK query must match via FTS5."""
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        lexical = SqliteLexicalIndex(database, JiebaSegmenter())
        cjk_source, cjk_revision, cjk_nodes = _cjk_fixture()
        asyncio.run(catalog.commit_ingestion(cjk_source, cjk_revision, cjk_nodes))
        asyncio.run(lexical.build_snapshot("snapshot-cn", cjk_nodes))

        result = asyncio.run(lexical.search("snapshot-cn", Query("q1", "恢复演练"), 5))

        assert len(result) >= 1
        assert result[0].view.node_id == "node-recovery-drill"
        assert result[0].route is RetrievalRoute.LEXICAL


def test_fts5_matches_short_cjk() -> None:
    """jieba segmentation regression: 2-char CJK query matches via FTS5 MATCH as a single term."""
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        lexical = SqliteLexicalIndex(database, JiebaSegmenter())
        cjk_source, cjk_revision, cjk_nodes = _cjk_fixture()
        asyncio.run(catalog.commit_ingestion(cjk_source, cjk_revision, cjk_nodes))
        asyncio.run(lexical.build_snapshot("snapshot-cn", cjk_nodes))

        result = asyncio.run(lexical.search("snapshot-cn", Query("q1", "演练"), 5))

        assert len(result) >= 1
        assert result[0].view.node_id == "node-recovery-drill"
        assert result[0].route is RetrievalRoute.LEXICAL


def test_fts5_preserves_short_identifiers_and_bounds_long_cjk_queries() -> None:
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        lexical = SqliteLexicalIndex(database, JiebaSegmenter())
        item_source = source()
        item_revision = revision(item_source)
        item_nodes = (
            KnowledgeNode(
                "node-identifiers",
                NodeKind.PARAGRAPH,
                "AI model V4 uses DB2 for the local catalog.",
                Locator(
                    item_source.source_id,
                    item_revision.revision_id,
                    item_source.uri,
                    ("Runtime",),
                    line_start=1,
                    line_end=1,
                ),
                0,
            ),
        )
        asyncio.run(catalog.commit_ingestion(item_source, item_revision, item_nodes))
        asyncio.run(lexical.build_snapshot("snapshot-identifiers", item_nodes))

        for query_text in ("AI", "V4", "DB2"):
            result = asyncio.run(
                lexical.search(
                    "snapshot-identifiers", Query(f"q-{query_text}", query_text), 5
                )
            )
            assert [candidate.view.node_id for candidate in result] == ["node-identifiers"]

        long_query = "".join(chr(0x4E00 + offset) for offset in range(1_105))
        assert (
            asyncio.run(
                lexical.search(
                    "snapshot-identifiers", Query("q-long-cjk", long_query), 5
                )
            )
            == ()
        )


def test_fts5_like_fallback_has_stable_ranking_across_repeated_queries() -> None:
    """Word segmentation routes 2-char CJK through the BM25 exact table, so ordering
    is relevance-based; the contract is that repeated queries stay deterministic."""
    with SqliteDatabase() as database:
        catalog = SqliteCatalog(database)
        lexical = SqliteLexicalIndex(database, JiebaSegmenter())
        cjk_source, cjk_revision, _ = _cjk_fixture()
        cjk_nodes = tuple(
            KnowledgeNode(
                node_id,
                NodeKind.PARAGRAPH,
                text,
                Locator(cjk_source.source_id, cjk_revision.revision_id, cjk_source.uri, ()),
                ordinal,
            )
            for ordinal, (node_id, text) in enumerate(
                (("node-b", "先执行恢复演练"), ("node-a", "再次执行恢复演练"))
            )
        )
        asyncio.run(catalog.commit_ingestion(cjk_source, cjk_revision, cjk_nodes))
        asyncio.run(lexical.build_snapshot("snapshot-cn", cjk_nodes))

        first = asyncio.run(lexical.search("snapshot-cn", Query("q1", "演练"), 5))
        second = asyncio.run(lexical.search("snapshot-cn", Query("q2", "演练"), 5))

        assert {candidate.view.node_id for candidate in first} == {"node-a", "node-b"}
        assert [candidate.view.node_id for candidate in first] == [
            candidate.view.node_id for candidate in second
        ]
