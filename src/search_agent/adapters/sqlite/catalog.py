"""Transactional SQLite source, revision, node, and snapshot catalog."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime

from search_agent.domain import KnowledgeNode, Snapshot, Source, SourceRevision
from search_agent.ports import SourceSummary, SourceSummaryPage

from .codec import (
    dump_pairs,
    dump_strings,
    node_from_row,
    revision_from_row,
    snapshot_from_rows,
    source_from_row,
)
from .database import SqliteDatabase


class SqliteCatalog:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    async def commit_ingestion(
        self, source: Source, revision: SourceRevision, nodes: Sequence[KnowledgeNode]
    ) -> None:
        if revision.source_id != source.source_id:
            raise ValueError("revision does not belong to source")
        if any(node.locator.revision_id != revision.revision_id for node in nodes):
            raise ValueError("all nodes must belong to the committed revision")
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source_id) DO UPDATE SET
                     uri=excluded.uri, kind=excluded.kind,
                     display_name=excluded.display_name, media_type=excluded.media_type,
                     metadata_json=excluded.metadata_json""",
                (
                    source.source_id,
                    source.uri,
                    source.kind.value,
                    source.display_name,
                    source.media_type,
                    dump_pairs(source.metadata),
                ),
            )
            connection.execute(
                """INSERT INTO revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(revision_id) DO NOTHING""",
                (
                    revision.revision_id,
                    revision.source_id,
                    revision.fingerprint.algorithm,
                    revision.fingerprint.digest,
                    revision.observed_at.isoformat(),
                    revision.byte_size,
                    revision.extractor_version,
                    revision.source_modified_at.isoformat()
                    if revision.source_modified_at
                    else None,
                ),
            )
            connection.executemany(
                """INSERT INTO knowledge_nodes VALUES (
                     ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                   ) ON CONFLICT(node_id) DO NOTHING""",
                [self._node_values(node) for node in nodes],
            )

    async def source_by_uri(self, uri: str) -> Source | None:
        with self._database.read() as connection:
            row = connection.execute("SELECT * FROM sources WHERE uri = ?", (uri,)).fetchone()
        return None if row is None else source_from_row(row)

    async def revision_by_fingerprint(
        self, source_id: str, algorithm: str, digest: str
    ) -> SourceRevision | None:
        with self._database.read() as connection:
            row = connection.execute(
                """SELECT * FROM revisions
                   WHERE source_id = ? AND fingerprint_algorithm = ?
                     AND fingerprint_digest = ?""",
                (source_id, algorithm, digest),
            ).fetchone()
        return None if row is None else revision_from_row(row)

    async def nodes_by_revision(self, revision_id: str) -> tuple[KnowledgeNode, ...]:
        with self._database.read() as connection:
            rows = connection.execute(
                "SELECT * FROM knowledge_nodes WHERE revision_id = ? ORDER BY ordinal",
                (revision_id,),
            ).fetchall()
        return tuple(node_from_row(row) for row in rows)

    async def latest_revisions(self) -> tuple[SourceRevision, ...]:
        with self._database.read() as connection:
            rows = connection.execute(
                """SELECT current.* FROM revisions AS current
                   WHERE NOT EXISTS (
                     SELECT 1 FROM revisions AS newer
                     WHERE newer.source_id = current.source_id AND (
                       newer.observed_at > current.observed_at OR (
                         newer.observed_at = current.observed_at
                         AND newer.revision_id > current.revision_id
                       )
                     )
                   )
                   ORDER BY current.source_id"""
            ).fetchall()
        return tuple(revision_from_row(row) for row in rows)

    async def source_summaries(
        self, snapshot_id: str | None, offset: int, limit: int
    ) -> SourceSummaryPage:
        """Page every latest source revision and mark active-snapshot membership."""

        if offset < 0 or limit < 1:
            raise ValueError("source summary page requires non-negative offset and positive limit")
        current_sources = """WITH latest_revisions AS (
            SELECT current.* FROM revisions AS current
             WHERE NOT EXISTS (
               SELECT 1 FROM revisions AS newer
                WHERE newer.source_id = current.source_id AND (
                  newer.observed_at > current.observed_at OR (
                    newer.observed_at = current.observed_at
                    AND newer.revision_id > current.revision_id
                  )
                )
             )
        ), current_sources AS (
            SELECT s.source_id AS source_id,
                   s.display_name AS display_name,
                   s.uri AS uri,
                   s.media_type AS media_type,
                   r.observed_at AS latest_observed_at,
                   COUNT(k.node_id) AS node_count,
                   CASE WHEN sr.revision_id IS NULL THEN 0 ELSE 1 END AS is_published
              FROM latest_revisions AS r
              JOIN sources AS s ON s.source_id = r.source_id
              LEFT JOIN knowledge_nodes AS k ON k.revision_id = r.revision_id
              LEFT JOIN snapshot_revisions AS sr
                ON sr.snapshot_id = ? AND sr.revision_id = r.revision_id
             GROUP BY s.source_id, r.revision_id
        )"""
        with self._database.read() as connection:
            totals = connection.execute(
                current_sources
                + """ SELECT COUNT(*) AS total_sources,
                              COALESCE(SUM(node_count), 0) AS total_nodes
                         FROM current_sources""",
                (snapshot_id,),
            ).fetchall()
            rows = connection.execute(
                current_sources
                + """ SELECT display_name, uri, media_type, node_count,
                              latest_observed_at, is_published
                         FROM current_sources
                        ORDER BY display_name, uri, source_id
                        LIMIT ? OFFSET ?""",
                (snapshot_id, limit, offset),
            ).fetchall()
        items = tuple(
            SourceSummary(
                display_name=row["display_name"],
                uri=row["uri"],
                media_type=row["media_type"],
                node_count=int(row["node_count"]),
                latest_observed_at=datetime.fromisoformat(row["latest_observed_at"]),
                is_published=bool(row["is_published"]),
            )
            for row in rows
        )
        return SourceSummaryPage(
            items,
            total_sources=int(totals[0]["total_sources"]),
            total_nodes=int(totals[0]["total_nodes"]),
        )

    async def nodes_by_ids(self, node_ids: Sequence[str]) -> tuple[KnowledgeNode, ...]:
        if not node_ids:
            return ()
        placeholders = ",".join("?" for _ in node_ids)
        with self._database.read() as connection:
            rows = connection.execute(
                f"SELECT * FROM knowledge_nodes WHERE node_id IN ({placeholders})",
                tuple(node_ids),
            ).fetchall()
        by_id = {row["node_id"]: node_from_row(row) for row in rows}
        return tuple(by_id[node_id] for node_id in node_ids if node_id in by_id)

    async def save_snapshot(self, snapshot: Snapshot) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO snapshots VALUES (?, ?, ?)
                   ON CONFLICT(snapshot_id) DO UPDATE SET
                     created_at=excluded.created_at, state=excluded.state""",
                (snapshot.snapshot_id, snapshot.created_at.isoformat(), snapshot.state.value),
            )
            connection.execute(
                "DELETE FROM snapshot_revisions WHERE snapshot_id = ?", (snapshot.snapshot_id,)
            )
            connection.executemany(
                "INSERT INTO snapshot_revisions VALUES (?, ?, ?)",
                [
                    (snapshot.snapshot_id, revision.revision_id, ordinal)
                    for ordinal, revision in enumerate(snapshot.revisions)
                ],
            )

    async def active_snapshot(self) -> Snapshot | None:
        with self._database.read() as connection:
            row = connection.execute(
                """SELECT snapshots.* FROM active_snapshot
                   JOIN snapshots USING(snapshot_id) WHERE singleton = 1"""
            ).fetchone()
        return None if row is None else await self._snapshot(row)

    async def snapshot_by_id(self, snapshot_id: str) -> Snapshot | None:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT * FROM snapshots WHERE snapshot_id = ?", (snapshot_id,)
            ).fetchone()
        return None if row is None else await self._snapshot(row)

    async def _snapshot(self, row: sqlite3.Row) -> Snapshot:
        with self._database.read() as connection:
            revisions = connection.execute(
                """SELECT revisions.* FROM snapshot_revisions
                   JOIN revisions USING(revision_id)
                   WHERE snapshot_id = ? ORDER BY ordinal""",
                (row["snapshot_id"],),
            ).fetchall()
        return snapshot_from_rows(
            row, tuple(revision_from_row(revision) for revision in revisions)
        )

    @staticmethod
    def _node_values(node: KnowledgeNode) -> tuple[object, ...]:
        locator = node.locator
        return (
            node.node_id,
            locator.revision_id,
            locator.source_id,
            node.kind.value,
            node.text,
            node.ordinal,
            node.parent_id,
            node.title,
            locator.uri,
            dump_strings(locator.section_path),
            locator.page_number,
            locator.line_start,
            locator.line_end,
            locator.char_start,
            locator.char_end,
            dump_pairs(node.metadata),
        )
