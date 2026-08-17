"""Exact heading, section-path, and node-kind structural index."""

from __future__ import annotations

import json
from collections.abc import Sequence

from search_agent.domain import Candidate, KnowledgeNode, Query, RetrievalRoute
from search_agent.ports.segmentation import SegmentationPort

from .database import SqliteDatabase
from .search_support import CandidateHydrator


class SqliteStructuralIndex:
    def __init__(self, database: SqliteDatabase, segmenter: SegmentationPort) -> None:
        self._database = database
        self._hydrator = CandidateHydrator(database)
        self._segmenter = segmenter

    async def build_snapshot(self, snapshot_id: str, nodes: Sequence[KnowledgeNode]) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "DELETE FROM structural_documents WHERE snapshot_id = ?", (snapshot_id,)
            )
            connection.executemany(
                "INSERT INTO structural_documents VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        snapshot_id,
                        node.node_id,
                        node.kind.value,
                        node.title,
                        json.dumps(node.locator.section_path, ensure_ascii=False),
                    )
                    for node in nodes
                ],
            )

    async def search(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        terms = self._segmenter.segment_weighted(query.text)
        if not terms or limit < 1:
            return ()
        total_weight = sum(weight for _, weight in terms)
        with self._database.read() as connection:
            rows = connection.execute(
                """SELECT node_id, kind, title, section_path_json
                   FROM structural_documents WHERE snapshot_id = ?""",
                (snapshot_id,),
            ).fetchall()
        scored: list[tuple[str, float]] = []
        for row in rows:
            title = (row["title"] or "").casefold()
            path = " ".join(json.loads(row["section_path_json"])).casefold()
            kind = str(row["kind"]).replace("_", " ").casefold()
            score = 0.0
            for term, weight in terms:
                if term in title:
                    score += weight * 2.0
                elif term in path:
                    score += weight
                elif term in kind:
                    score += weight * 0.5
            if score > 0:
                scored.append((str(row["node_id"]), score / total_weight))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return self._hydrator.hydrate(scored, query, RetrievalRoute.STRUCTURAL, limit)

    async def drop_snapshot(self, snapshot_id: str) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "DELETE FROM structural_documents WHERE snapshot_id = ?", (snapshot_id,)
            )
