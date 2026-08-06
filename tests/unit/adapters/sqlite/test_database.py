import sqlite3
from pathlib import Path

import pytest

from search_agent.adapters.sqlite import SqliteDatabase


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
