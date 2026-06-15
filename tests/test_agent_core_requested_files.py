from pathlib import Path
import sqlite3

from search_agent.agent_core.requested_files import candidate_files_for_requested_paths, lookup_requested_file_rows


def _create_index(root: Path, index_filename: str = "index.sqlite") -> Path:
    db_path = root / index_filename
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE files (
                source_path TEXT,
                normalized_path TEXT,
                evidence_type TEXT,
                summary TEXT,
                file_type TEXT,
                status TEXT
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO files(source_path, normalized_path, evidence_type, summary, file_type, status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                ("docs/spec.md", "normalized/docs/spec.md", "doc", "Spec summary", "markdown", "ok"),
                ("src/config.toml", "normalized/src/config.toml.md", "config", "Config summary", "toml", "ok"),
                ("archive/notes/report.txt", "normalized/archive/notes/report.txt.md", "", "", "text", "ok"),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _clean_path(value: str) -> str:
    return value.strip().replace("\\", "/").strip("/")


def test_candidate_files_for_requested_paths_matches_exact_and_normalized_paths(tmp_path: Path) -> None:
    _create_index(tmp_path)

    candidates, unresolved = candidate_files_for_requested_paths(
        tmp_path,
        ["docs/spec.md", "normalized/src/config.toml.md"],
        index_filename="index.sqlite",
        clean_path=_clean_path,
        reason="need details",
    )

    assert unresolved == []
    assert [item["source_path"] for item in candidates] == ["docs/spec.md", "src/config.toml"]
    assert candidates[0]["confidence"] == 100
    assert candidates[0]["reason"] == "llm requested file mirror: need details"
    assert candidates[1]["evidence_type"] == "config"


def test_candidate_files_for_requested_paths_uses_basename_fallback_and_reports_unresolved(tmp_path: Path) -> None:
    _create_index(tmp_path)

    candidates, unresolved = candidate_files_for_requested_paths(
        tmp_path,
        ["report.txt", "missing.md", "   "],
        index_filename="index.sqlite",
        clean_path=_clean_path,
    )

    assert [item["source_path"] for item in candidates] == ["archive/notes/report.txt"]
    assert candidates[0]["evidence_type"] == "generic"
    assert unresolved == ["missing.md"]


def test_candidate_files_for_requested_paths_without_index_returns_original_paths(tmp_path: Path) -> None:
    candidates, unresolved = candidate_files_for_requested_paths(
        tmp_path,
        ["docs/spec.md"],
        index_filename="index.sqlite",
        clean_path=_clean_path,
    )

    assert candidates == []
    assert unresolved == ["docs/spec.md"]


def test_lookup_requested_file_rows_dedupes_source_path(tmp_path: Path) -> None:
    db_path = _create_index(tmp_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = lookup_requested_file_rows(conn, "src/config.toml.md")
    finally:
        conn.close()

    assert [row["source_path"] for row in rows] == ["src/config.toml"]
