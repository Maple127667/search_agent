"""SQLite FTS5 BM25 lexical index with segmented exact tokens and CJK trigram recall."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence

from search_agent.domain import Candidate, KnowledgeNode, Query, RetrievalRoute
from search_agent.ports.segmentation import SegmentationPort

from .database import SqliteDatabase
from .search_support import CandidateHydrator

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_MAX_QUERY_TERMS = 32
_MAX_SHORT_CJK_PATTERNS = 8


class SqliteLexicalIndex:
    def __init__(self, database: SqliteDatabase, segmenter: SegmentationPort) -> None:
        self._database = database
        self._hydrator = CandidateHydrator(database)
        self._segmenter = segmenter

    async def build_snapshot(self, snapshot_id: str, nodes: Sequence[KnowledgeNode]) -> None:
        """Index segmented words for BM25 exact recall and raw text for trigram recall.

        The exact table stores segmenter output so word-level (especially CJK)
        queries rank meaningfully under bm25; the trigram table stores the raw
        text so substring recall keeps working for any character run.
        """
        with self._database.transaction() as connection:
            exact_values = [
                (
                    snapshot_id,
                    node.node_id,
                    self._segmenter.segment_for_fts(node.title or ""),
                    self._segmenter.segment_for_fts(node.text),
                )
                for node in nodes
            ]
            raw_values = [
                (snapshot_id, node.node_id, node.title or "", node.text) for node in nodes
            ]
            for table, values in (
                ("lexical_documents", exact_values),
                ("lexical_trigrams", raw_values),
            ):
                connection.execute(f"DELETE FROM {table} WHERE snapshot_id = ?", (snapshot_id,))
                connection.executemany(f"INSERT INTO {table} VALUES (?, ?, ?, ?)", values)

    async def search(self, snapshot_id: str, query: Query, limit: int) -> tuple[Candidate, ...]:
        if limit < 1:
            return ()
        exact_expression = self._exact_expression(query.text)
        trigram_expression = self._trigram_expression(query.text)
        short_patterns = self._short_cjk_patterns(query.text)
        pool_limit = max(limit * 4, 20)
        with self._database.read() as connection:
            exact = self._fts_rows(
                connection,
                "lexical_documents",
                snapshot_id,
                exact_expression,
                pool_limit,
            )
            trigrams = self._fts_rows(
                connection,
                "lexical_trigrams",
                snapshot_id,
                trigram_expression,
                pool_limit,
            )
            short_cjk = self._like_rows(
                connection, snapshot_id, short_patterns, pool_limit
            )
        scored = self._merge_ranked(exact, trigrams, short_cjk)
        return self._hydrator.hydrate(scored, query, RetrievalRoute.LEXICAL, limit)

    async def drop_snapshot(self, snapshot_id: str) -> None:
        with self._database.transaction() as connection:
            for table in ("lexical_documents", "lexical_trigrams"):
                connection.execute(f"DELETE FROM {table} WHERE snapshot_id = ?", (snapshot_id,))

    def _exact_expression(self, text: str) -> str:
        """Use segmented terms (words) as the exact identifier baseline."""

        terms: list[str] = []
        for term in self._segmenter.segment_terms(text):
            if term not in terms:
                terms.append(term)
            if len(terms) == _MAX_QUERY_TERMS:
                break
        return _quoted_or(terms)

    @staticmethod
    def _trigram_expression(text: str) -> str:
        """Return a bounded OR expression for CJK substring recall."""

        terms: list[str] = []
        for segment in _CJK.findall(text):
            for offset in range(len(segment) - 2):
                term = segment[offset : offset + 3]
                if term not in terms:
                    terms.append(term)
                if len(terms) == _MAX_QUERY_TERMS:
                    return _quoted_or(terms)
        return _quoted_or(terms)

    @staticmethod
    def _short_cjk_patterns(text: str) -> tuple[str, ...]:
        """Use bounded LIKE only for runs too short for the trigram tokenizer."""

        patterns: list[str] = []
        for segment in _CJK.findall(text):
            if len(segment) > 2:
                continue
            escaped = (
                segment.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            pattern = f"%{escaped}%"
            if pattern not in patterns:
                patterns.append(pattern)
            if len(patterns) == _MAX_SHORT_CJK_PATTERNS:
                break
        return tuple(patterns)

    @staticmethod
    def _fts_rows(
        connection: sqlite3.Connection,
        table: str,
        snapshot_id: str,
        expression: str,
        limit: int,
    ) -> tuple[str, ...]:
        if not expression:
            return ()
        rows = connection.execute(
            f"""SELECT node_id
                  FROM {table}
                 WHERE {table} MATCH ? AND snapshot_id = ?
                 ORDER BY bm25({table}, 0.0, 0.0, 2.0, 1.0), node_id
                 LIMIT ?""",
            (expression, snapshot_id, limit),
        ).fetchall()
        return tuple(str(row["node_id"]) for row in rows)

    @staticmethod
    def _like_rows(
        connection: sqlite3.Connection,
        snapshot_id: str,
        patterns: Sequence[str],
        limit: int,
    ) -> tuple[str, ...]:
        """LIKE runs against the raw-text trigram table, which preserves originals."""

        if not patterns:
            return ()
        clauses = " OR ".join(
            "(title LIKE ? ESCAPE '\\' OR text LIKE ? ESCAPE '\\')" for _ in patterns
        )
        parameters = [value for pattern in patterns for value in (pattern, pattern)]
        rows = connection.execute(
            f"""SELECT DISTINCT node_id
                  FROM lexical_trigrams
                 WHERE snapshot_id = ? AND ({clauses})
                 ORDER BY node_id
                 LIMIT ?""",
            [snapshot_id, *parameters, limit],
        ).fetchall()
        return tuple(str(row["node_id"]) for row in rows)

    @staticmethod
    def _merge_ranked(
        exact: Sequence[str], trigrams: Sequence[str], short_cjk: Sequence[str]
    ) -> tuple[tuple[str, float], ...]:
        scores: dict[str, float] = {}
        for rows, weight in ((exact, 1.0), (trigrams, 0.8), (short_cjk, 0.6)):
            for rank, node_id in enumerate(rows, start=1):
                scores[node_id] = scores.get(node_id, 0.0) + weight / (60 + rank)
        return tuple(sorted(scores.items(), key=lambda item: (-item[1], item[0])))


def _quoted_or(terms: Sequence[str]) -> str:
    return " OR ".join(
        f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms
    )
