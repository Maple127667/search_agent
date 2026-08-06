"""Candidate hydration and query-filter handling shared by SQLite indexes."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

from search_agent.domain import Candidate, Query, RetrievalRoute

from .codec import load_pairs, view_from_row
from .database import SqliteDatabase


class CandidateHydrator:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    def hydrate(
        self,
        scored: Sequence[tuple[str, float]],
        query: Query,
        route: RetrievalRoute,
        limit: int,
    ) -> tuple[Candidate, ...]:
        if not scored or limit < 1:
            return ()
        node_ids = tuple(node_id for node_id, _ in scored)
        placeholders = ",".join("?" for _ in node_ids)
        with self._database.read() as connection:
            rows = connection.execute(
                f"""SELECT knowledge_nodes.*, sources.media_type AS source_media_type,
                           sources.metadata_json AS source_metadata_json,
                           revisions.source_modified_at
                    FROM knowledge_nodes
                    JOIN sources USING(source_id)
                    JOIN revisions USING(revision_id)
                    WHERE node_id IN ({placeholders})""",
                node_ids,
            ).fetchall()
        by_id: dict[str, sqlite3.Row] = {row["node_id"]: row for row in rows}
        filtered = [
            (node_id, score, by_id[node_id])
            for node_id, score in scored
            if node_id in by_id and self._matches(by_id[node_id], query)
        ][:limit]
        if not filtered:
            return ()
        maximum = max(score for _, score, _ in filtered)
        minimum = min(score for _, score, _ in filtered)
        spread = maximum - minimum
        return tuple(
            Candidate(
                view_from_row(row),
                route,
                rank,
                score,
                1.0 if spread == 0 else (score - minimum) / spread,
            )
            for rank, (node_id, score, row) in enumerate(filtered, start=1)
        )

    @staticmethod
    def _matches(row: sqlite3.Row, query: Query) -> bool:
        filters = query.filters
        if filters.source_ids and row["source_id"] not in filters.source_ids:
            return False
        if filters.media_types and row["source_media_type"] not in filters.media_types:
            return False
        metadata = dict(load_pairs(row["source_metadata_json"]))
        source_tags = {tag.strip() for tag in metadata.get("tags", "").split(",") if tag.strip()}
        if filters.tags and not set(filters.tags).issubset(source_tags):
            return False
        modified_text = row["source_modified_at"]
        if filters.modified_after is not None and (
            modified_text is None or modified_text < filters.modified_after.isoformat()
        ):
            return False
        return not (
            filters.modified_before is not None
            and modified_text is not None
            and modified_text > filters.modified_before.isoformat()
        )
