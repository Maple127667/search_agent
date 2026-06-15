from pathlib import Path
import sqlite3

from search_agent.agent_core.line_range import (
    aggregate_line_range,
    asks_line_range,
    parse_line_range_request,
    source_line_chunk_id,
    source_line_range_hit,
    span_start_line,
    strict_span_start_line,
)


def _build_index_noop(_root: Path) -> None:
    raise AssertionError("index should already exist")


def _write_minimal_index(root: Path) -> None:
    conn = sqlite3.connect(root / "index.sqlite")
    try:
        conn.execute("CREATE TABLE files (source_path TEXT, normalized_path TEXT)")
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id TEXT,
                source_path TEXT,
                normalized_path TEXT,
                span TEXT,
                text TEXT,
                tags TEXT,
                evidence_type TEXT
            )
            """
        )
        conn.execute("INSERT INTO files VALUES (?, ?)", ("docs/manual.md", "docs/manual.md.md"))
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "chunk-1",
                "docs/manual.md",
                "docs/manual.md.md",
                "L1-L5",
                "line 1\nline 2\nline 3\nline 4\nline 5",
                "doc markdown",
                "doc",
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_parse_line_range_request_supports_common_forms() -> None:
    assert asks_line_range("show lines 2-4 from docs/manual.md")
    assert parse_line_range_request("show lines 2-4 from docs/manual.md") == ("docs/manual.md", 2, 4)
    assert parse_line_range_request("docs\\manual.md:9-3") == ("docs/manual.md", 3, 9)
    assert parse_line_range_request("第 10 到 400 行 看 docs/manual.md") == ("docs/manual.md", 10, 310)
    assert parse_line_range_request("no line request") is None


def test_span_start_line_keeps_permissive_and_strict_semantics_separate() -> None:
    assert span_start_line("prefix L10") == 10
    assert strict_span_start_line("prefix L10") is None
    assert strict_span_start_line("L10-L12") == 10
    assert strict_span_start_line("metadata") is None


def test_aggregate_line_range_reads_exact_indexed_lines(tmp_path: Path) -> None:
    _write_minimal_index(tmp_path)

    hits, result = aggregate_line_range(
        tmp_path,
        "show docs/manual.md L2-L4",
        limit=4,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert result["mode"] == "line_range"
    assert result["found"] is True
    assert result["source_path"] == "docs/manual.md"
    assert result["ranges"][0]["span"] == "L2-L4"
    assert hits[0].chunk_id == "chunk-1:line_range:2-4"
    assert hits[0].text == "line 2\nline 3\nline 4"
    assert hits[0].tags == ["doc", "markdown"]


def test_aggregate_line_range_reports_missing_indexed_file(tmp_path: Path) -> None:
    _write_minimal_index(tmp_path)

    hits, result = aggregate_line_range(
        tmp_path,
        "show missing.md L1-L2",
        limit=4,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert hits == []
    assert result["found"] is False
    assert result["error"] == "file not found"


def test_source_line_range_hit_reads_live_source(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    source = tmp_path / "source"
    normalized.mkdir()
    source.mkdir()
    (source / "live.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    hit, result = source_line_range_hit(normalized, source, "live.py", 2, 3)

    assert hit is not None
    assert result["source_current"] is True
    assert hit.chunk_id == source_line_chunk_id("live.py", 2, 3, "b = 2\nc = 3")
    assert hit.source_path == "live.py"
    assert hit.normalized_path == "source://live.py"
    assert hit.span == "L2-L3"
    assert hit.evidence_type == "runtime_code"
    assert hit.text == "b = 2\nc = 3"
    assert "source_newer_than_index" in hit.tags


def test_aggregate_line_range_prefers_live_source_when_available(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    source = tmp_path / "source"
    normalized.mkdir()
    source.mkdir()
    (source / "manual.md").write_text("old\nlive\nsource\n", encoding="utf-8")

    hits, result = aggregate_line_range(
        normalized,
        "manual.md:2-2",
        source_root=source,
        limit=4,
        index_filename="index.sqlite",
        build_index_fn=lambda _root: None,
    )

    assert result["found"] is True
    assert result["source_current"] is True
    assert hits[0].normalized_path == "source://manual.md"
    assert hits[0].text == "live"
