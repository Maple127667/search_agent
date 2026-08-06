"""SQLite FTS5 BM25 lexical index."""

from __future__ import annotations

import re
from collections.abc import Sequence

from search_agent.domain import Candidate, KnowledgeNode, Query, RetrievalRoute

from .database import SqliteDatabase
from .search_support import CandidateHydrator

_TERM = re.compile(r"[\w]+", re.UNICODE)


class SqliteLexicalIndex:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database
        self._hydrator = CandidateHydrator(database)

    async def build_snapshot(self, snapshot_id: str, nodes: Sequence[KnowledgeNode]) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "DELETE FROM lexical_documents WHERE snapshot_id = ?", (snapshot_id,)
            )
            connection.executemany(
                "INSERT INTO lexical_documents VALUES (?, ?, ?, ?)",
                [(snapshot_id, node.node_id, node.title or "", node.text) for node in nodes],
            )

    async def search(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        expression = self._expression(query.text)
        if not expression or limit < 1:
            return ()
        with self._database.read() as connection:
            rows = connection.execute(
                """SELECT node_id, -bm25(lexical_documents, 0.0, 0.0, 2.0, 1.0) AS score
                   FROM lexical_documents
                   WHERE lexical_documents MATCH ? AND snapshot_id = ?
                   ORDER BY bm25(lexical_documents, 0.0, 0.0, 2.0, 1.0)
                   LIMIT ?""",
                (expression, snapshot_id, max(limit * 4, 20)),
            ).fetchall()
        scored = tuple((str(row["node_id"]), float(row["score"])) for row in rows)
        return self._hydrator.hydrate(scored, query, RetrievalRoute.LEXICAL, limit)

    async def drop_snapshot(self, snapshot_id: str) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "DELETE FROM lexical_documents WHERE snapshot_id = ?", (snapshot_id,)
            )

    @staticmethod
    def _expression(text: str) -> str:
        terms = tuple(dict.fromkeys(term.casefold() for term in _TERM.findall(text)))
        return " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
