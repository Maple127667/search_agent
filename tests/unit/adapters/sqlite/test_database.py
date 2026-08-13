import sqlite3
from pathlib import Path

import pytest

from search_agent.adapters.sqlite import SqliteDatabase
from search_agent.adapters.sqlite.migrations import migrate


def _fts_tokenizer(connection: sqlite3.Connection, table: str) -> str:
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    assert row is not None
    sql = str(row[0])
    if "trigram" in sql:
        return "trigram"
    if "unicode61" in sql:
        return "unicode61"
    raise AssertionError(f"unknown tokenizer for {table}: {sql}")


def test_transaction_commits_and_rolls_back() -> None:
    with SqliteDatabase() as database:
        with database.transaction() as connection:
            connection.execute("CREATE TABLE example(value TEXT UNIQUE)")
            connection.execute("INSERT INTO example VALUES ('kept')")

        with pytest.raises(sqlite3.IntegrityError), database.transaction() as connection:
            connection.execute("INSERT INTO example VALUES ('rolled-back')")
            connection.execute("INSERT INTO example VALUES ('kept')")

        with database.read() as connection:
            values = connection.execute("SELECT value FROM example ORDER BY value").fetchall()
        assert [row["value"] for row in values] == ["kept"]


def test_file_database_persists_schema(tmp_path: Path) -> None:
    path = tmp_path / "knowledge.sqlite"
    with SqliteDatabase(path) as database, database.read() as connection:
        assert connection.execute("SELECT count(*) FROM sources").fetchone()[0] == 0

    with SqliteDatabase(path) as reopened, reopened.read() as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_fresh_database_uses_versioned_dual_lexical_schema() -> None:
    with SqliteDatabase() as database, database.read() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert _fts_tokenizer(connection, "lexical_documents") == "unicode61"
        assert _fts_tokenizer(connection, "lexical_trigrams") == "trigram"
        assert _fts_tokenizer(connection, "memory_documents") == "unicode61"


def test_migrates_pre_versioned_trigram_indexes_without_losing_rows(tmp_path: Path) -> None:
    path = tmp_path / "pre-versioned.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(
        """CREATE TABLE memories (
               memory_id TEXT PRIMARY KEY,
               kind TEXT NOT NULL,
               content TEXT NOT NULL,
               provenance TEXT NOT NULL,
               created_at TEXT NOT NULL,
               last_accessed_at TEXT NOT NULL,
               salience REAL NOT NULL,
               confidence REAL NOT NULL,
               priority_weight REAL NOT NULL,
               evidence_ids_json TEXT NOT NULL,
               expires_at TEXT,
               pinned INTEGER NOT NULL,
               metadata_json TEXT NOT NULL
           );
           CREATE VIRTUAL TABLE lexical_documents USING fts5(
               snapshot_id UNINDEXED, node_id UNINDEXED, title, text, tokenize='trigram'
           );
           CREATE VIRTUAL TABLE memory_documents USING fts5(
               memory_id UNINDEXED, content, tokenize='trigram'
           );
           INSERT INTO lexical_documents VALUES (
               'snapshot-1', 'node-1', 'Guide', 'AI V4 恢复演练'
           );
           INSERT INTO memories VALUES (
               'memory-1', 'semantic', 'Prefer AI', 'user_asserted',
               '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
               0.8, 0.9, 1.0, '[]', NULL, 0, '{}'
           );
           INSERT INTO memory_documents VALUES ('memory-1', 'Prefer AI');"""
    )
    connection.close()

    with SqliteDatabase(path) as database, database.read() as migrated:
        assert migrated.execute("PRAGMA user_version").fetchone()[0] == 1
        assert _fts_tokenizer(migrated, "lexical_documents") == "unicode61"
        assert _fts_tokenizer(migrated, "lexical_trigrams") == "trigram"
        assert _fts_tokenizer(migrated, "memory_documents") == "unicode61"
        assert migrated.execute(
            "SELECT node_id FROM lexical_documents WHERE lexical_documents MATCH 'AI'"
        ).fetchone()[0] == "node-1"
        assert migrated.execute(
            "SELECT node_id FROM lexical_trigrams WHERE lexical_trigrams MATCH '恢复演'"
        ).fetchone()[0] == "node-1"
        assert migrated.execute(
            "SELECT memory_id FROM memory_documents WHERE memory_documents MATCH 'AI'"
        ).fetchone()[0] == "memory-1"

    with SqliteDatabase(path) as reopened, reopened.read() as connection_after_reopen:
        assert connection_after_reopen.execute(
            "SELECT COUNT(*) FROM lexical_documents"
        ).fetchone()[0] == 1


def test_failed_migration_rolls_back_schema_version_and_existing_table() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE lexical_documents(snapshot_id TEXT, node_id TEXT)"
    )
    connection.execute(
        "INSERT INTO lexical_documents VALUES ('snapshot-old', 'node-old')"
    )
    connection.commit()

    with pytest.raises(sqlite3.OperationalError, match="no such column"):
        migrate(connection)

    assert connection.execute("PRAGMA user_version").fetchone()[0] == 0
    assert connection.execute(
        "SELECT snapshot_id, node_id FROM lexical_documents"
    ).fetchone() == ("snapshot-old", "node-old")
    connection.close()
