"""Connection ownership, migrations, and transaction serialization."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from .migrations import migrate

_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    uri TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    display_name TEXT NOT NULL,
    media_type TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS revisions (
    revision_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    fingerprint_algorithm TEXT NOT NULL,
    fingerprint_digest TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    extractor_version TEXT NOT NULL,
    source_modified_at TEXT,
    UNIQUE(source_id, fingerprint_algorithm, fingerprint_digest)
);
CREATE TABLE IF NOT EXISTS knowledge_nodes (
    node_id TEXT PRIMARY KEY,
    revision_id TEXT NOT NULL REFERENCES revisions(revision_id),
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    parent_id TEXT,
    title TEXT,
    uri TEXT NOT NULL,
    section_path_json TEXT NOT NULL,
    page_number INTEGER,
    line_start INTEGER,
    line_end INTEGER,
    char_start INTEGER,
    char_end INTEGER,
    metadata_json TEXT NOT NULL,
    UNIQUE(revision_id, ordinal)
);
CREATE INDEX IF NOT EXISTS ix_nodes_revision ON knowledge_nodes(revision_id, ordinal);
CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshot_revisions (
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL REFERENCES revisions(revision_id),
    ordinal INTEGER NOT NULL,
    PRIMARY KEY(snapshot_id, revision_id)
);
CREATE TABLE IF NOT EXISTS active_snapshot (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS lexical_documents USING fts5(
    snapshot_id UNINDEXED,
    node_id UNINDEXED,
    title,
    text,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS lexical_trigrams USING fts5(
    snapshot_id UNINDEXED,
    node_id UNINDEXED,
    title,
    text,
    tokenize = 'trigram'
);
CREATE TABLE IF NOT EXISTS structural_documents (
    snapshot_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT,
    section_path_json TEXT NOT NULL,
    PRIMARY KEY(snapshot_id, node_id)
);
CREATE INDEX IF NOT EXISTS ix_structural_snapshot ON structural_documents(snapshot_id);
CREATE TABLE IF NOT EXISTS vector_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    dimensions INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS vector_embeddings (
    snapshot_id TEXT NOT NULL REFERENCES vector_snapshots(snapshot_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    values_blob BLOB NOT NULL,
    PRIMARY KEY(snapshot_id, node_id)
);
CREATE TABLE IF NOT EXISTS memories (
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
CREATE VIRTUAL TABLE IF NOT EXISTS memory_documents USING fts5(
    memory_id UNINDEXED,
    content,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS entity_projections (
    node_id TEXT PRIMARY KEY,
    content_digest TEXT NOT NULL,
    entities_json TEXT NOT NULL,
    extractor_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS graph_edges (
    snapshot_id TEXT NOT NULL,
    source_node_id TEXT NOT NULL,
    target_node_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight REAL NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    PRIMARY KEY(snapshot_id, source_node_id, target_node_id, relation)
);
CREATE INDEX IF NOT EXISTS ix_graph_source ON graph_edges(snapshot_id, source_node_id);
CREATE INDEX IF NOT EXISTS ix_graph_target ON graph_edges(snapshot_id, target_node_id);
CREATE TABLE IF NOT EXISTS domain_events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    status TEXT NOT NULL,
    reserved_at TEXT,
    last_error TEXT
);
"""


class SqliteDatabase:
    """Own one SQLite connection; adapters sharing it share atomic visibility."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(
            self.path,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = RLock()
        with self._lock:
            self._connection.executescript(_SCHEMA)
            migrate(self._connection)
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = NORMAL")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                self._connection.rollback()
                raise
            else:
                self._connection.commit()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._connection

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> SqliteDatabase:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
