from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import sqlite3


BuildIndexFn = Callable[[Path], Any]


def build_project_map(
    root: Path,
    *,
    terms: list[str],
    index_filename: str,
    build_index_fn: BuildIndexFn,
) -> dict[str, Any]:
    db_path = root / index_filename
    if not db_path.exists():
        build_index_fn(root)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        file_count = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        evidence_types = [
            {"evidence_type": str(row["evidence_type"] or ""), "count": int(row["count"])}
            for row in conn.execute(
                """
                SELECT evidence_type, COUNT(*) AS count
                FROM chunks
                GROUP BY evidence_type
                ORDER BY count DESC, evidence_type
                """
            )
        ]
        file_types = [
            {"file_type": str(row["file_type"] or ""), "count": int(row["count"])}
            for row in conn.execute(
                """
                SELECT file_type, COUNT(*) AS count
                FROM files
                GROUP BY file_type
                ORDER BY count DESC, file_type
                LIMIT 12
                """
            )
        ]
        relevant_paths = project_map_paths(conn, terms)
        relevant_symbols = project_map_symbols(conn, terms)
    finally:
        conn.close()
    return {
        "file_count": file_count,
        "chunk_count": chunk_count,
        "evidence_types": evidence_types,
        "file_types": file_types,
        "relevant_paths": relevant_paths,
        "relevant_symbols": relevant_symbols,
    }


def project_map_paths(conn: sqlite3.Connection, terms: list[str]) -> list[dict[str, Any]]:
    if not terms:
        rows = conn.execute(
            """
            SELECT source_path, file_type, evidence_type, summary
            FROM files
            ORDER BY
              CASE evidence_type
                WHEN 'runtime_code' THEN 0
                WHEN 'test' THEN 1
                WHEN 'config' THEN 2
                WHEN 'doc' THEN 3
                ELSE 4
              END,
              source_path
            LIMIT 12
            """
        ).fetchall()
    else:
        patterns = [f"%{term}%" for term in terms[:8]]
        rows = []
        seen: set[str] = set()
        for pattern in patterns:
            for row in conn.execute(
                """
                SELECT source_path, file_type, evidence_type, summary
                FROM files
                WHERE source_path LIKE ?
                   OR normalized_path LIKE ?
                   OR summary LIKE ?
                ORDER BY
                  CASE evidence_type
                    WHEN 'runtime_code' THEN 0
                    WHEN 'test' THEN 1
                    WHEN 'config' THEN 2
                    WHEN 'doc' THEN 3
                    ELSE 4
                  END,
                  source_path
                LIMIT 8
                """,
                (pattern, pattern, pattern),
            ):
                key = str(row["source_path"])
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
                if len(rows) >= 12:
                    break
            if len(rows) >= 12:
                break
    return [
        {
            "source_path": str(row["source_path"]),
            "file_type": str(row["file_type"] or ""),
            "evidence_type": str(row["evidence_type"] or ""),
            "summary": str(row["summary"] or "")[:180],
        }
        for row in rows[:12]
    ]


def project_map_symbols(conn: sqlite3.Connection, terms: list[str]) -> list[dict[str, Any]]:
    rows = []
    seen: set[tuple[str, str]] = set()
    matched_symbols = False
    if terms:
        for term in terms[:8]:
            pattern = f"%{term}%"
            for row in conn.execute(
                """
                SELECT source_path, symbol, kind, line
                FROM symbols
                WHERE symbol LIKE ?
                ORDER BY kind, line, source_path, symbol
                LIMIT 8
                """,
                (pattern,),
            ):
                key = (str(row["source_path"]), str(row["symbol"]))
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
                    matched_symbols = True
                if len(rows) >= 12:
                    break
            if len(rows) >= 12:
                break
    if not rows:
        rows = conn.execute(
            """
            SELECT source_path, symbol, kind, line
            FROM symbols
            ORDER BY kind, line, source_path, symbol
            LIMIT 12
            """
        ).fetchall()
    return [
        {
            "source_path": str(row["source_path"]),
            "symbol": str(row["symbol"]),
            "kind": str(row["kind"] or "symbol"),
            "line": int(row["line"] or 0),
            "matched": matched_symbols,
        }
        for row in rows[:12]
    ]


__all__ = ["build_project_map", "project_map_paths", "project_map_symbols"]
