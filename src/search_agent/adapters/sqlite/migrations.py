"""Versioned SQLite migrations for durable and derived state."""

from __future__ import annotations

import sqlite3

CURRENT_SCHEMA_VERSION = 1

_LEXICAL_EXACT_SCHEMA = """CREATE VIRTUAL TABLE lexical_documents USING fts5(
    snapshot_id UNINDEXED,
    node_id UNINDEXED,
    title,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
)"""

_LEXICAL_TRIGRAM_SCHEMA = """CREATE VIRTUAL TABLE lexical_trigrams USING fts5(
    snapshot_id UNINDEXED,
    node_id UNINDEXED,
    title,
    text,
    tokenize = 'trigram'
)"""

_MEMORY_SCHEMA = """CREATE VIRTUAL TABLE memory_documents USING fts5(
    memory_id UNINDEXED,
    content,
    tokenize = 'unicode61 remove_diacritics 2'
)"""


def migrate(connection: sqlite3.Connection) -> None:
    """Upgrade an opened database atomically to the current schema version."""

    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if version > CURRENT_SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema version {version} is newer than supported "
            f"version {CURRENT_SCHEMA_VERSION}"
        )
    while version < CURRENT_SCHEMA_VERSION:
        if version == 0:
            _migrate_0_to_1(connection)
            version = 1
            continue
        raise RuntimeError(f"no SQLite migration registered for schema version {version}")


def _migrate_0_to_1(connection: sqlite3.Connection) -> None:
    """Restore exact-token FTS and add a separate CJK trigram projection.

    Version zero covers both the original unicode61 schema and the briefly
    published trigram-only schema. FTS tables are derived state, so rebuilding
    them leaves source, revision, node, memory, and active-snapshot records intact.
    """

    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute("DROP TABLE IF EXISTS temp._lexical_migration_v1")
        connection.execute(
            """CREATE TEMP TABLE _lexical_migration_v1 AS
               SELECT snapshot_id, node_id, title, text FROM lexical_documents"""
        )
        connection.execute("DROP TABLE IF EXISTS lexical_trigrams")
        connection.execute("DROP TABLE lexical_documents")
        connection.execute(_LEXICAL_EXACT_SCHEMA)
        connection.execute(_LEXICAL_TRIGRAM_SCHEMA)
        connection.execute(
            """INSERT INTO lexical_documents(snapshot_id, node_id, title, text)
               SELECT snapshot_id, node_id, title, text FROM _lexical_migration_v1"""
        )
        connection.execute(
            """INSERT INTO lexical_trigrams(snapshot_id, node_id, title, text)
               SELECT snapshot_id, node_id, title, text FROM _lexical_migration_v1"""
        )
        connection.execute("DROP TABLE _lexical_migration_v1")

        connection.execute("DROP TABLE memory_documents")
        connection.execute(_MEMORY_SCHEMA)
        connection.execute(
            """INSERT INTO memory_documents(memory_id, content)
               SELECT memory_id, content FROM memories"""
        )
        connection.execute("PRAGMA user_version = 1")
    except BaseException:
        connection.rollback()
        raise
    else:
        connection.commit()
