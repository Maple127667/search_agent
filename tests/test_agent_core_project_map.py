from pathlib import Path
import sqlite3

from search_agent.agent_core.project_map import build_project_map, project_map_paths, project_map_symbols


def _build_index_noop(_root: Path) -> None:
    raise AssertionError("index should already exist")


def _write_project_map_index(root: Path) -> None:
    conn = sqlite3.connect(root / "index.sqlite")
    try:
        conn.execute(
            """
            CREATE TABLE files (
                source_path TEXT,
                normalized_path TEXT,
                file_type TEXT,
                evidence_type TEXT,
                summary TEXT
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
        conn.execute(
            """
            CREATE TABLE symbols (
                source_path TEXT,
                symbol TEXT,
                kind TEXT,
                line INTEGER
            )
            """
        )
        files = [
            ("src/control.py", "src/control.py.md", "py", "runtime_code", "Control runtime apply_safety_limit"),
            ("tests/test_control.py", "tests/test_control.py.md", "py", "test", "Control tests apply_safety_limit"),
            ("README.md", "README.md.md", "md", "doc", "Project docs"),
        ]
        conn.executemany("INSERT INTO files VALUES (?, ?, ?, ?, ?)", files)
        chunks = [
            ("c1", "src/control.py", "src/control.py.md", "L1", "def apply_safety_limit(): pass", "code", "py", "runtime_code"),
            ("c2", "tests/test_control.py", "tests/test_control.py.md", "L1", "def test_apply_safety_limit(): pass", "test", "py", "test"),
            ("c3", "README.md", "README.md.md", "L1", "docs", "doc", "md", "doc"),
        ]
        conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", chunks)
        symbols = [
            ("src/control.py", "apply_safety_limit", "function", 1),
            ("tests/test_control.py", "test_apply_safety_limit", "function", 1),
            ("src/control.py", "MAX_TORQUE", "config_key", 4),
        ]
        conn.executemany("INSERT INTO symbols VALUES (?, ?, ?, ?)", symbols)
        conn.commit()
    finally:
        conn.close()


def test_build_project_map_counts_and_relevant_items(tmp_path: Path) -> None:
    _write_project_map_index(tmp_path)

    result = build_project_map(
        tmp_path,
        terms=["apply_safety_limit"],
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert result["file_count"] == 3
    assert result["chunk_count"] == 3
    assert result["evidence_types"] == [
        {"evidence_type": "doc", "count": 1},
        {"evidence_type": "runtime_code", "count": 1},
        {"evidence_type": "test", "count": 1},
    ]
    assert {"file_type": "py", "count": 2} in result["file_types"]
    assert [item["source_path"] for item in result["relevant_paths"]] == [
        "src/control.py",
        "tests/test_control.py",
    ]
    assert [item["symbol"] for item in result["relevant_symbols"]] == [
        "apply_safety_limit",
        "test_apply_safety_limit",
    ]
    assert all(item["matched"] is True for item in result["relevant_symbols"])


def test_project_map_paths_without_terms_uses_priority_order(tmp_path: Path) -> None:
    _write_project_map_index(tmp_path)
    conn = sqlite3.connect(tmp_path / "index.sqlite")
    conn.row_factory = sqlite3.Row
    try:
        paths = project_map_paths(conn, [])
    finally:
        conn.close()

    assert [item["source_path"] for item in paths] == ["src/control.py", "tests/test_control.py", "README.md"]
    assert paths[0]["summary"] == "Control runtime apply_safety_limit"


def test_project_map_symbols_falls_back_when_no_term_matches(tmp_path: Path) -> None:
    _write_project_map_index(tmp_path)
    conn = sqlite3.connect(tmp_path / "index.sqlite")
    conn.row_factory = sqlite3.Row
    try:
        symbols = project_map_symbols(conn, ["NoSuchSymbol"])
    finally:
        conn.close()

    assert [item["symbol"] for item in symbols] == [
        "MAX_TORQUE",
        "apply_safety_limit",
        "test_apply_safety_limit",
    ]
    assert all(item["matched"] is False for item in symbols)


def test_build_project_map_creates_index_when_missing(tmp_path: Path) -> None:
    called = {"value": False}

    def build(root: Path) -> None:
        called["value"] = True
        _write_project_map_index(root)

    result = build_project_map(tmp_path, terms=[], index_filename="index.sqlite", build_index_fn=build)

    assert called["value"] is True
    assert result["file_count"] == 3
