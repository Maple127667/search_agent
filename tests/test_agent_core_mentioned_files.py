from pathlib import Path
import json
import sqlite3

from search_agent.agent_core.mentioned_files import (
    read_mentioned_files,
    read_mentioned_source_files,
    source_text_chunk,
    source_text_chunks,
)


def _build_index_noop(_root: Path) -> None:
    raise AssertionError("index should already exist")


def _write_mentioned_index(root: Path) -> None:
    conn = sqlite3.connect(root / "index.sqlite")
    try:
        conn.execute(
            """
            CREATE TABLE files (
                source_path TEXT,
                normalized_path TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id TEXT,
                source_path TEXT,
                normalized_path TEXT,
                span TEXT,
                text TEXT,
                summary TEXT,
                tags TEXT,
                evidence_type TEXT
            )
            """
        )
        conn.executemany(
            "INSERT INTO files VALUES (?, ?)",
            [
                ("docs/explicit.md", "docs/explicit.md.md"),
                ("docs/unique.md", "docs/unique.md.md"),
                ("other/duplicate.md", "other/duplicate.md.md"),
                ("docs/duplicate.md", "docs/duplicate.md.md"),
            ],
        )
        conn.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("c1", "docs/explicit.md", "docs/explicit.md.md", "L1-L2", "OLD-001", "explicit summary", "doc note", "doc"),
                ("c2", "docs/unique.md", "docs/unique.md.md", "L1", "UNIQUE", "unique summary", "doc", "doc"),
                ("c3", "docs/duplicate.md", "docs/duplicate.md.md", "L1", "DUP A", "dup summary", "doc", "doc"),
                ("c4", "other/duplicate.md", "other/duplicate.md.md", "L1", "DUP B", "dup summary", "doc", "doc"),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_read_mentioned_files_returns_index_hits_for_explicit_path_and_unique_basename(tmp_path: Path) -> None:
    _write_mentioned_index(tmp_path)

    hits = read_mentioned_files(
        tmp_path,
        "请阅读 docs/explicit.md 和 unique.md",
        limit=5,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert [hit.source_path for hit in hits] == ["docs/explicit.md", "docs/unique.md"]
    assert all(hit.reason == "mentioned_file" for hit in hits)
    assert hits[0].score == 145
    assert hits[0].tags == ["doc", "note"]


def test_read_mentioned_files_does_not_use_ambiguous_basename_without_path(tmp_path: Path) -> None:
    _write_mentioned_index(tmp_path)

    hits = read_mentioned_files(
        tmp_path,
        "请阅读 duplicate.md",
        limit=5,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert hits == []


def test_read_mentioned_files_prefers_live_stale_source(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    source = tmp_path / "source"
    normalized.mkdir()
    source.mkdir()
    _write_mentioned_index(normalized)
    live_file = source / "docs" / "explicit.md"
    live_file.parent.mkdir()
    live_file.write_text("# Note\n\n编号：CURRENT-999\n", encoding="utf-8")
    manifest = {
        "source_path": "docs/explicit.md",
        "normalized_path": "docs/explicit.md.md",
        "mtime_ns": 1,
    }
    manifest_path = normalized / "docs/explicit.md.manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    hits = read_mentioned_files(
        normalized,
        "请阅读 docs/explicit.md，里面的编号是什么？",
        source_root=source,
        limit=5,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert hits[0].source_path == "docs/explicit.md"
    assert hits[0].reason == "mentioned_source_file"
    assert hits[0].normalized_path == "source://docs/explicit.md"
    assert "CURRENT-999" in hits[0].text
    assert "source_newer_than_index" in hits[0].tags


def test_read_mentioned_source_files_skips_current_source(tmp_path: Path) -> None:
    normalized = tmp_path / "normalized"
    source = tmp_path / "source"
    normalized.mkdir()
    source.mkdir()
    live_file = source / "note.md"
    live_file.write_text("current", encoding="utf-8")
    manifest = {"mtime_ns": live_file.stat().st_mtime_ns + 10}
    (normalized / "note.md.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert read_mentioned_source_files(normalized, source, ["note.md"], limit=5) == []


def test_source_text_chunks_split_and_build_source_hits() -> None:
    text = "alpha\nbeta\ngamma\ndelta"
    chunks = source_text_chunks("note.md", text, evidence_type="doc", tags=["live"], limit=3, max_chars=12)

    assert [chunk.span for chunk in chunks] == ["L1-L3", "L4"]
    assert chunks[0].text == "alpha\nbeta\ngamma"
    assert chunks[0].reason == "mentioned_source_file"
    assert chunks[0].normalized_path == "source://note.md"

    one = source_text_chunk("note.md", 2, 2, "beta", "doc", ["tag"])
    assert one.span == "L2"
    assert one.tags == ["tag"]
