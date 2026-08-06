"""Cached entity projections and atomically replaceable cold graph snapshots."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

from search_agent.ports import EntityProjection, ExtractedEntity, GraphEdge

from .database import SqliteDatabase


class SqliteEntityProjectionStore:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    async def get_many(self, node_ids: Sequence[str]) -> tuple[EntityProjection, ...]:
        if not node_ids:
            return ()
        placeholders = ",".join("?" for _ in node_ids)
        with self._database.read() as connection:
            rows = connection.execute(
                f"SELECT * FROM entity_projections WHERE node_id IN ({placeholders})",
                tuple(node_ids),
            ).fetchall()
        by_id = {str(row["node_id"]): self._projection(row) for row in rows}
        return tuple(by_id[node_id] for node_id in node_ids if node_id in by_id)

    async def upsert_many(self, projections: Sequence[EntityProjection]) -> None:
        with self._database.transaction() as connection:
            connection.executemany(
                """INSERT INTO entity_projections VALUES (?, ?, ?, ?)
                   ON CONFLICT(node_id) DO UPDATE SET
                     content_digest=excluded.content_digest,
                     entities_json=excluded.entities_json,
                     extractor_id=excluded.extractor_id""",
                [self._projection_values(projection) for projection in projections],
            )

    async def prune_except(self, node_ids: Sequence[str]) -> int:
        with self._database.transaction() as connection:
            if node_ids:
                placeholders = ",".join("?" for _ in node_ids)
                result = connection.execute(
                    f"DELETE FROM entity_projections WHERE node_id NOT IN ({placeholders})",
                    tuple(node_ids),
                )
            else:
                result = connection.execute("DELETE FROM entity_projections")
        return result.rowcount

    @staticmethod
    def _projection_values(projection: EntityProjection) -> tuple[str, ...]:
        entities = [
            {"name": entity.name, "kind": entity.kind, "confidence": entity.confidence}
            for entity in projection.entities
        ]
        return (
            projection.node_id,
            projection.content_digest,
            json.dumps(entities, ensure_ascii=False, separators=(",", ":")),
            projection.extractor_id,
        )

    @staticmethod
    def _projection(row: sqlite3.Row) -> EntityProjection:
        entities = tuple(
            ExtractedEntity(item["name"], item["kind"], item["confidence"])
            for item in json.loads(row["entities_json"])
        )
        return EntityProjection(
            row["node_id"], row["content_digest"], entities, row["extractor_id"]
        )


class SqliteGraphStore:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    async def replace_snapshot(self, snapshot_id: str, edges: Sequence[GraphEdge]) -> None:
        with self._database.transaction() as connection:
            connection.execute("DELETE FROM graph_edges WHERE snapshot_id = ?", (snapshot_id,))
            connection.executemany(
                "INSERT INTO graph_edges VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        snapshot_id,
                        edge.source_node_id,
                        edge.target_node_id,
                        edge.relation,
                        edge.weight,
                        json.dumps(edge.evidence_ids, ensure_ascii=False, separators=(",", ":")),
                    )
                    for edge in edges
                ],
            )

    async def neighbors(
        self, snapshot_id: str, node_ids: Sequence[str], limit: int
    ) -> tuple[GraphEdge, ...]:
        if not node_ids or limit < 1:
            return ()
        placeholders = ",".join("?" for _ in node_ids)
        parameters = (snapshot_id, *node_ids, *node_ids, limit)
        with self._database.read() as connection:
            rows = connection.execute(
                f"""SELECT * FROM graph_edges
                    WHERE snapshot_id = ? AND (
                        source_node_id IN ({placeholders})
                        OR target_node_id IN ({placeholders})
                    )
                    ORDER BY weight DESC, source_node_id, target_node_id, relation
                    LIMIT ?""",
                parameters,
            ).fetchall()
        return tuple(self._edge(row) for row in rows)

    async def drop_snapshot(self, snapshot_id: str) -> None:
        with self._database.transaction() as connection:
            connection.execute("DELETE FROM graph_edges WHERE snapshot_id = ?", (snapshot_id,))

    @staticmethod
    def _edge(row: sqlite3.Row) -> GraphEdge:
        return GraphEdge(
            row["source_node_id"],
            row["target_node_id"],
            row["relation"],
            row["weight"],
            tuple(json.loads(row["evidence_ids_json"])),
        )

