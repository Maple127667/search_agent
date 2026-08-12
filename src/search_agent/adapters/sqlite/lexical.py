"""SQLite FTS5 BM25 lexical index."""

from __future__ import annotations

import re
from collections.abc import Sequence

from search_agent.domain import Candidate, KnowledgeNode, Query, RetrievalRoute

from .database import SqliteDatabase
from .search_support import CandidateHydrator

_TERM = re.compile(r"[\w]+", re.UNICODE)
_CJK = re.compile(r"[\u4e00-\u9fff]+")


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
        if limit < 1:
            return ()
        expression = self._expression(query.text)
        with self._database.read() as connection:
            rows = connection.execute(
                """SELECT node_id, -bm25(lexical_documents, 0.0, 0.0, 2.0, 1.0) AS score
                   FROM lexical_documents
                   WHERE lexical_documents MATCH ? AND snapshot_id = ?
                   ORDER BY bm25(lexical_documents, 0.0, 0.0, 2.0, 1.0)
                   LIMIT ?""",
                (expression, snapshot_id, max(limit * 4, 20)),
            ).fetchall() if expression else []
            if not rows:
                like_patterns = self._like_patterns(query.text)
                if not like_patterns:
                    return ()
                clauses = " OR ".join(
                    "text LIKE ? ESCAPE '\\'" for _ in like_patterns
                )
                rows = connection.execute(
                    f"""SELECT DISTINCT node_id, -1.0 AS score
                        FROM lexical_documents
                        WHERE snapshot_id = ? AND ({clauses})
                        LIMIT ?""",
                    [snapshot_id, *like_patterns, max(limit * 4, 20)],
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
        """Build an FTS5 trigram MATCH expression from query text.

        CJK runs of 3+ characters are split into overlapping 3-character
        trigrams so the trigram tokenizer can match them. Shorter CJK runs
        (1-2 chars) cannot produce trigrams and are left to the LIKE fallback
        in :meth:`search`. Non-CJK tokens are passed through unchanged.
        """
        terms: list[str] = []
        for token in _TERM.findall(text):
            lowered = token.casefold()
            cjk_segments = _CJK.findall(lowered)
            if cjk_segments:
                for segment in cjk_segments:
                    for i in range(len(segment) - 2):
                        terms.append(segment[i : i + 3])
                residual = _CJK.sub("", lowered)
                if residual:
                    terms.append(residual)
            else:
                terms.append(lowered)
        unique = tuple(dict.fromkeys(terms))
        return " OR ".join(f'"{t.replace(chr(34), chr(34) * 2)}"' for t in unique)

    @staticmethod
    def _like_patterns(text: str) -> list[str]:
        """Build LIKE patterns for the CJK fallback when MATCH returns nothing.

        Splits CJK runs into overlapping 2-character bigrams so that natural
        language questions (where the whole sentence won't appear verbatim in
        any document) still match via individual meaningful terms like
        "摄取", "流程", "步骤".
        """
        segments = _CJK.findall(text)
        if not segments:
            return []
        bigrams: list[str] = []
        seen: set[str] = set()
        for segment in segments:
            for i in range(len(segment) - 1):
                bigram = segment[i : i + 2]
                if bigram not in seen:
                    seen.add(bigram)
                    escaped = bigram.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                    bigrams.append(f"%{escaped}%")
        return bigrams
