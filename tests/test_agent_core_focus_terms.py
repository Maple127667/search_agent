from pathlib import Path
from types import SimpleNamespace
import sqlite3

from search_agent.agent_core.focus_terms import (
    dynamic_focus_candidates,
    dynamic_focus_terms,
    fallback_focus_terms,
    metadata_focus_stats,
    term_in_hit,
)


def _write_focus_index(root: Path) -> None:
    conn = sqlite3.connect(root / "index.sqlite")
    try:
        conn.execute(
            """
            CREATE TABLE files (
                source_path TEXT,
                normalized_path TEXT,
                summary TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE tags (
                source_path TEXT,
                tag TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE symbols (
                source_path TEXT,
                symbol TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO files VALUES (?, ?, ?)",
            [
                ("design/colors.md", "design/colors.md.md", "Roboparty 标准色值 and brand tokens"),
                ("docs/overview.md", "docs/overview.md.md", "General project overview"),
                ("notes/random.md", "notes/random.md.md", "Unrelated notes"),
            ],
        )
        conn.executemany(
            "INSERT INTO tags VALUES (?, ?)",
            [
                ("design/colors.md", "标准色值"),
                ("design/colors.md", "roboparty"),
                ("docs/overview.md", "overview"),
            ],
        )
        conn.executemany(
            "INSERT INTO symbols VALUES (?, ?)",
            [
                ("design/colors.md", "PRIMARY_COLOR"),
                ("docs/overview.md", "OverviewSection"),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_fallback_focus_terms_extracts_generic_question_terms() -> None:
    terms = fallback_focus_terms("请帮我找 roboparty 标准色值是什么", english_stopwords={"what", "the"})

    assert "roboparty" in terms
    assert any("标准色值" in term for term in terms)


def test_dynamic_focus_terms_scores_index_tags_and_symbols(tmp_path: Path) -> None:
    _write_focus_index(tmp_path)

    terms = dynamic_focus_terms(
        tmp_path,
        "roboparty 标准色值是什么",
        {"intent": "qa", "subject": "roboparty 标准色值"},
        {},
        index_filename="index.sqlite",
        english_stopwords=frozenset(),
    )

    assert "标准色值" in terms
    assert "roboparty" in terms


def test_metadata_focus_stats_reports_sources_from_tags_and_symbols(tmp_path: Path) -> None:
    _write_focus_index(tmp_path)
    conn = sqlite3.connect(tmp_path / "index.sqlite")
    conn.row_factory = sqlite3.Row
    try:
        stats = metadata_focus_stats(conn, "PRIMARY_COLOR", limit=5)
    finally:
        conn.close()

    assert stats["symbol_count"] == 1
    assert stats["source_count"] == 1
    assert stats["sources"] == ["design/colors.md"]


def test_dynamic_focus_candidates_uses_matched_project_map_items() -> None:
    project_map = {
        "relevant_symbols": [
            {
                "source_path": "src/theme.py",
                "symbol": "PRIMARY_COLOR",
                "kind": "constant",
                "matched": True,
                "tags": ["design-token"],
            },
            {
                "source_path": "src/other.py",
                "symbol": "UNRELATED_SYMBOL",
                "matched": False,
            },
        ],
        "relevant_paths": [
            {
                "source_path": "docs/primary-color.md",
                "summary": "Primary color design token reference",
                "tags": ["palette"],
            }
        ],
    }

    terms = dynamic_focus_candidates("Where is primary color defined?", {"subject": "primary color"}, project_map)

    assert "primary_color" in terms
    assert "design-token" in terms
    assert "palette" in terms
    assert "unrelated_symbol" not in terms


def test_term_in_hit_checks_metadata_text_and_tags() -> None:
    hit = SimpleNamespace(
        source_path="design/colors.md",
        normalized_path="design/colors.md.md",
        summary="Brand palette",
        text="Primary color is #88AAFF.",
        tags=["标准色值", "roboparty"],
    )

    assert term_in_hit("标准色值", hit) is True
    assert term_in_hit("#88aaff", hit) is True
    assert term_in_hit("missing", hit) is False
