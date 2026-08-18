"""Durable tiered-memory store with lexical recall and deletion-safe cursors."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime

from search_agent.domain import MemoryItem, MemoryKind, MemoryProvenance, Query
from search_agent.ports import MemoryPage
from search_agent.ports.segmentation import SegmentationPort

from .codec import dump_pairs, load_pairs
from .database import SqliteDatabase


class SqliteMemoryStore:
    def __init__(self, database: SqliteDatabase, segmenter: SegmentationPort) -> None:
        self._database = database
        self._segmenter = segmenter

    async def upsert(self, item: MemoryItem) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(memory_id) DO UPDATE SET
                     kind=excluded.kind, content=excluded.content,
                     provenance=excluded.provenance, created_at=excluded.created_at,
                     last_accessed_at=excluded.last_accessed_at,
                     salience=excluded.salience, confidence=excluded.confidence,
                     priority_weight=excluded.priority_weight,
                     evidence_ids_json=excluded.evidence_ids_json,
                     expires_at=excluded.expires_at, pinned=excluded.pinned,
                     metadata_json=excluded.metadata_json""",
                self._values(item),
            )
            connection.execute(
                "DELETE FROM memory_documents WHERE memory_id = ?", (item.memory_id,)
            )
            connection.execute(
                "INSERT INTO memory_documents VALUES (?, ?)",
                (item.memory_id, self._segmenter.segment_for_fts(item.content)),
            )

    async def get(self, memory_id: str) -> MemoryItem | None:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return None if row is None else self._from_row(row)

    async def search(self, query: Query, limit: int) -> tuple[MemoryItem, ...]:
        expression = self._expression(query.text)
        if not expression or limit < 1:
            return ()
        with self._database.read() as connection:
            rows = connection.execute(
                """SELECT memories.*,
                          -bm25(memory_documents, 0.0, 1.0) AS lexical_score
                   FROM memory_documents JOIN memories USING(memory_id)
                   WHERE memory_documents MATCH ?
                   ORDER BY lexical_score DESC, memories.memory_id
                   LIMIT ?""",
                (expression, limit),
            ).fetchall()
        return tuple(self._from_row(row) for row in rows)

    async def delete(self, memory_id: str) -> bool:
        with self._database.transaction() as connection:
            connection.execute("DELETE FROM memory_documents WHERE memory_id = ?", (memory_id,))
            result = connection.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
        return result.rowcount > 0

    async def scan(self, cursor: str | None, limit: int) -> MemoryPage:
        if limit < 1:
            raise ValueError("scan limit must be positive")
        with self._database.read() as connection:
            rows = connection.execute(
                """SELECT * FROM memories WHERE memory_id > ?
                   ORDER BY memory_id LIMIT ?""",
                (cursor or "", limit + 1),
            ).fetchall()
        page_rows = rows[:limit]
        next_cursor = str(page_rows[-1]["memory_id"]) if len(rows) > limit else None
        return MemoryPage(tuple(self._from_row(row) for row in page_rows), next_cursor)

    @staticmethod
    def _values(item: MemoryItem) -> tuple[object, ...]:
        return (
            item.memory_id,
            item.kind.value,
            item.content,
            item.provenance.value,
            item.created_at.isoformat(),
            item.last_accessed_at.isoformat(),
            item.salience,
            item.confidence,
            item.priority_weight,
            json.dumps(item.evidence_ids, ensure_ascii=False, separators=(",", ":")),
            item.expires_at.isoformat() if item.expires_at else None,
            int(item.pinned),
            dump_pairs(item.metadata),
        )

    @staticmethod
    def _from_row(row: sqlite3.Row) -> MemoryItem:
        expires = row["expires_at"]
        return MemoryItem(
            memory_id=row["memory_id"],
            kind=MemoryKind(row["kind"]),
            content=row["content"],
            provenance=MemoryProvenance(row["provenance"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
            salience=row["salience"],
            confidence=row["confidence"],
            priority_weight=row["priority_weight"],
            evidence_ids=tuple(json.loads(row["evidence_ids_json"])),
            expires_at=None if expires is None else datetime.fromisoformat(expires),
            pinned=bool(row["pinned"]),
            metadata=load_pairs(row["metadata_json"]),
        )

    def _expression(self, text: str) -> str:
        terms = self._segmenter.segment_terms(text)
        return " OR ".join(f'"{t.replace(chr(34), chr(34) * 2)}"' for t in terms)
