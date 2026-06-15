from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import sqlite3


CleanPathFn = Callable[[str], str]


def candidate_files_for_requested_paths(
    root: Path,
    paths: list[str],
    *,
    index_filename: str,
    clean_path: CleanPathFn,
    reason: str = "",
) -> tuple[list[dict[str, Any]], list[str]]:
    db_path = root / index_filename
    if not db_path.exists():
        return [], paths
    candidates: list[dict[str, Any]] = []
    unresolved: list[str] = []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        for requested in paths:
            clean = clean_path(requested)
            if not clean:
                continue
            rows = lookup_requested_file_rows(conn, clean)
            if not rows:
                unresolved.append(clean)
                continue
            for row in rows:
                candidates.append(
                    {
                        "source_path": row["source_path"],
                        "normalized_path": row["normalized_path"],
                        "evidence_type": row["evidence_type"] or "generic",
                        "summary": row["summary"] or "",
                        "score": 260,
                        "confidence": 100,
                        "threshold": 0,
                        "reason": f"llm requested file mirror: {reason}".strip(),
                    }
                )
    finally:
        conn.close()
    return candidates, unresolved


def lookup_requested_file_rows(conn: sqlite3.Connection, clean_path: str) -> list[sqlite3.Row]:
    normalized = clean_path.removesuffix(".md")
    patterns = [normalized, clean_path]
    rows: list[sqlite3.Row] = []
    seen: set[str] = set()
    for value in patterns:
        query_rows = conn.execute(
            """
            SELECT source_path, normalized_path, evidence_type, summary, file_type, status
            FROM files
            WHERE source_path = ?
               OR normalized_path = ?
               OR source_path LIKE ?
               OR normalized_path LIKE ?
            LIMIT 8
            """,
            (value, value, f"%/{value}", f"%/{value}.md"),
        ).fetchall()
        for row in query_rows:
            key = str(row["source_path"])
            if key not in seen:
                seen.add(key)
                rows.append(row)
    if rows:
        return rows
    basename = Path(normalized).name
    if not basename:
        return []
    query_rows = conn.execute(
        """
        SELECT source_path, normalized_path, evidence_type, summary, file_type, status
        FROM files
        WHERE source_path LIKE ? OR normalized_path LIKE ?
        LIMIT 8
        """,
        (f"%/{basename}", f"%/{basename}.md"),
    ).fetchall()
    return list(query_rows)


__all__ = ["candidate_files_for_requested_paths", "lookup_requested_file_rows"]
