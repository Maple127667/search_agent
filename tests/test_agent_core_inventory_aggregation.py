from pathlib import Path
import sqlite3

from search_agent.agent_core.inventory_aggregation import (
    aggregate_file_inventory,
    aggregate_symbol_inventory,
    file_inventory_directory,
    file_inventory_filter,
    inventory_all_chunks,
    inventory_scan,
    row_to_search_hit,
    symbol_inventory_kind_filter,
    symbol_inventory_source_patterns,
)


def _build_index_noop(_root: Path) -> None:
    raise AssertionError("index should already exist")


def _write_inventory_index(root: Path) -> None:
    conn = sqlite3.connect(root / "index.sqlite")
    try:
        conn.execute(
            """
            CREATE TABLE files (
                source_path TEXT,
                normalized_path TEXT,
                evidence_type TEXT,
                file_type TEXT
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
            ("driver.py", "driver.py.md", "runtime_code", "py"),
            ("tests/test_driver.py", "tests/test_driver.py.md", "test", "py"),
            ("README.md", "README.md.md", "doc", "md"),
            ("driver.py.manifest.json", "driver.py.manifest.json", "generic", "json"),
        ]
        conn.executemany("INSERT INTO files VALUES (?, ?, ?, ?)", files)
        chunks = [
            ("c1", "driver.py", "driver.py.md", "L1-L2", "def send_torque(value):\n    return value", "driver summary", "py runtime", "runtime_code"),
            ("c2", "tests/test_driver.py", "tests/test_driver.py.md", "L1-L2", "def test_send_torque():\n    assert True", "test summary", "py test", "test"),
            ("c3", "README.md", "README.md.md", "L1", "Project notes mention Python.", "readme summary", "doc", "doc"),
            ("c4", "driver.py.manifest.json", "driver.py.manifest.json", "metadata", "{}", "manifest", "manifest", "generic"),
        ]
        conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", chunks)
        symbols = [
            ("driver.py", "send_torque", "function", 1),
            ("tests/test_driver.py", "driver", "import", 1),
        ]
        conn.executemany("INSERT INTO symbols VALUES (?, ?, ?, ?)", symbols)
        conn.commit()
    finally:
        conn.close()


def test_aggregate_file_inventory_lists_python_files_and_skips_runtime_artifacts(tmp_path: Path) -> None:
    _write_inventory_index(tmp_path)

    hits, result = aggregate_file_inventory(
        tmp_path,
        "What Python files are in this project?",
        limit=10,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert result["mode"] == "file_inventory"
    assert result["filter"] == "python_files"
    assert [item["source_path"] for item in result["files"]] == ["driver.py", "tests/test_driver.py"]
    assert [hit.reason for hit in hits] == ["file_inventory", "file_inventory"]
    assert hits[0].evidence_type == "runtime_code"


def test_aggregate_file_inventory_filters_directory(tmp_path: Path) -> None:
    _write_inventory_index(tmp_path)

    hits, result = aggregate_file_inventory(
        tmp_path,
        "List files under tests",
        limit=10,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
    )

    assert result["filter"] == "directory:tests"
    assert [hit.source_path for hit in hits] == ["tests/test_driver.py"]


def test_aggregate_symbol_inventory_filters_symbols_by_file_and_kind(tmp_path: Path) -> None:
    _write_inventory_index(tmp_path)

    hits, result = aggregate_symbol_inventory(
        tmp_path,
        "What functions are in driver.py?",
        limit=10,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
        english_stopwords={"what", "are", "in"},
    )

    assert result["mode"] == "symbol_inventory"
    assert result["filter"] == "function"
    assert result["sources"] == ["driver.py", "tests/test_driver.py", "driver.py.manifest.json"]
    assert result["symbols"] == [{"source_path": "driver.py", "symbol": "send_torque", "kind": "function", "line": 1}]
    assert [hit.source_path for hit in hits] == ["driver.py", "driver.py.manifest.json", "tests/test_driver.py"]


def test_inventory_scan_and_all_chunks_use_row_to_search_hit(tmp_path: Path) -> None:
    _write_inventory_index(tmp_path)

    hits = inventory_scan(
        tmp_path,
        ["torque"],
        limit=5,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
        relevance_scorer=lambda text: 10 if "torque" in text else 0,
    )
    assert [hit.source_path for hit in hits] == ["driver.py", "tests/test_driver.py"]
    assert all(hit.reason == "inventory_scan" for hit in hits)

    all_hits = inventory_all_chunks(tmp_path, limit=2, index_filename="index.sqlite", build_index_fn=_build_index_noop)
    assert len(all_hits) == 4
    assert all_hits[0].reason == "inventory_all_chunks"

    conn = sqlite3.connect(tmp_path / "index.sqlite")
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", ("c1",)).fetchone()
    finally:
        conn.close()
    hit = row_to_search_hit(row, score=99, reason="manual")
    assert hit.source_path == "driver.py"
    assert hit.tags == ["py", "runtime"]
    assert hit.score == 99
    assert hit.reason == "manual"


def test_inventory_helper_parsers() -> None:
    assert file_inventory_directory("List files under src/robot") == "src/robot"
    assert file_inventory_filter("show config files")[0] == "config_files"
    assert symbol_inventory_source_patterns("What imports are in test_driver.py?", english_stopwords={"what", "are", "in"}) == [
        "test_driver.py"
    ]
    assert symbol_inventory_kind_filter("show imports and config keys") == ["config_key", "import"]
