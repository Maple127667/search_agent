"""Persistent exact cosine vector index for deterministic local deployments."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

from search_agent.domain import Candidate, Query, RetrievalRoute
from search_agent.ports import EmbeddedNode, Embedding

from .database import SqliteDatabase
from .search_support import CandidateHydrator


class SqliteVectorIndex:
    """Exact scan favors correctness; replace this port with ANN at larger scale."""

    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database
        self._hydrator = CandidateHydrator(database)

    async def build_snapshot(self, snapshot_id: str, nodes: Sequence[EmbeddedNode]) -> None:
        if not nodes:
            raise ValueError("vector snapshot requires at least one embedding")
        model_ids = {node.embedding.model_id for node in nodes}
        dimensions = {node.embedding.dimensions for node in nodes}
        if len(model_ids) != 1 or len(dimensions) != 1:
            raise ValueError("all snapshot embeddings must use one model and dimension")
        model_id = next(iter(model_ids))
        dimension = next(iter(dimensions))
        with self._database.transaction() as connection:
            connection.execute("DELETE FROM vector_snapshots WHERE snapshot_id = ?", (snapshot_id,))
            connection.execute(
                "INSERT INTO vector_snapshots VALUES (?, ?, ?)",
                (snapshot_id, model_id, dimension),
            )
            connection.executemany(
                "INSERT INTO vector_embeddings VALUES (?, ?, ?)",
                [
                    (snapshot_id, node.node_id, self._encode(node.embedding.values))
                    for node in nodes
                ],
            )

    async def search(
        self, snapshot_id: str, query: Query, embedding: Embedding, limit: int
    ) -> tuple[Candidate, ...]:
        if limit < 1:
            return ()
        with self._database.read() as connection:
            snapshot = connection.execute(
                "SELECT model_id, dimensions FROM vector_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            if snapshot is None:
                return ()
            self._validate_query(snapshot["model_id"], snapshot["dimensions"], embedding)
            rows = connection.execute(
                "SELECT node_id, values_blob FROM vector_embeddings WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchall()
        scored = [
            (str(row["node_id"]), self._cosine(embedding.values, self._decode(row["values_blob"])))
            for row in rows
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return self._hydrator.hydrate(scored, query, RetrievalRoute.SEMANTIC, limit)

    async def drop_snapshot(self, snapshot_id: str) -> None:
        with self._database.transaction() as connection:
            connection.execute("DELETE FROM vector_snapshots WHERE snapshot_id = ?", (snapshot_id,))

    @staticmethod
    def _validate_query(model_id: str, dimensions: int, embedding: Embedding) -> None:
        if embedding.model_id != model_id:
            raise ValueError(
                f"embedding model mismatch: snapshot={model_id!r}, query={embedding.model_id!r}"
            )
        if embedding.dimensions != dimensions:
            raise ValueError(
                f"embedding dimension mismatch: snapshot={dimensions}, query={embedding.dimensions}"
            )

    @staticmethod
    def _encode(values: tuple[float, ...]) -> bytes:
        return struct.pack(f"<{len(values)}f", *values)

    @staticmethod
    def _decode(value: bytes) -> tuple[float, ...]:
        if len(value) % 4:
            raise ValueError("stored embedding has invalid byte length")
        return struct.unpack(f"<{len(value) // 4}f", value)

    @staticmethod
    def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        numerator = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return numerator / (left_norm * right_norm)
