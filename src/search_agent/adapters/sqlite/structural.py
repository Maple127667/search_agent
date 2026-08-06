"""Exact heading, section-path, and node-kind structural index."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from search_agent.domain import Candidate, KnowledgeNode, Query, RetrievalRoute

from .database import SqliteDatabase
from .search_support import CandidateHydrator

_TERM = re.compile(r"[\w]+", re.UNICODE)


class SqliteStructuralIndex:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database
        self._hydrator = CandidateHydrator(database)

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
        terms = tuple(dict.fromkeys(term.casefold() for term in _TERM.findall(query.text)))
        if not terms or limit < 1:
            return ()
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
            score = sum(
                2.0 if term in title else 1.0 if term in path else 0.5 if term in kind else 0.0
                for term in terms
            )
            if score > 0:
                scored.append((str(row["node_id"]), score / len(terms)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return self._hydrator.hydrate(scored, query, RetrievalRoute.STRUCTURAL, limit)

    async def drop_snapshot(self, snapshot_id: str) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "DELETE FROM structural_documents WHERE snapshot_id = ?", (snapshot_id,)
            )
