from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable
import re
import sqlite3

from ..retrieval import SearchHit


BuildIndexFn = Callable[[Path], Any]
RelevanceScorer = Callable[[str], float]


def aggregate_file_inventory(
    root: Path,
    question: str,
    *,
    limit: int,
    index_filename: str,
    build_index_fn: BuildIndexFn,
) -> tuple[list[SearchHit], dict[str, Any]]:
    db_path = root / index_filename
    if not db_path.exists():
        build_index_fn(root)
    filter_name, where_sql, params = file_inventory_filter(question)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT c.*
            FROM chunks c
            JOIN files f ON f.source_path = c.source_path
            WHERE {where_sql}
            ORDER BY
              CASE c.evidence_type
                WHEN 'runtime_code' THEN 0
                WHEN 'test' THEN 1
                WHEN 'config' THEN 2
                WHEN 'doc' THEN 3
                ELSE 4
              END,
              c.source_path,
              c.span
            LIMIT ?
            """,
            (*params, max(limit * 4, 80)),
        ).fetchall()
    finally:
        conn.close()
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for row in rows:
        source_path = str(row["source_path"])
        if source_path in seen or source_path.endswith((".manifest.json", ".attributes.json")):
            continue
        seen.add(source_path)
        hits.append(row_to_search_hit(row, score=120, reason="file_inventory"))
        if len(hits) >= limit:
            break
    return hits, {
        "mode": "file_inventory",
        "filter": filter_name,
        "count": len(hits),
        "files": [
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "summary": hit.summary,
            }
            for hit in hits[:50]
        ],
    }


def aggregate_symbol_inventory(
    root: Path,
    question: str,
    *,
    limit: int,
    index_filename: str,
    build_index_fn: BuildIndexFn,
    english_stopwords: Iterable[str] = (),
) -> tuple[list[SearchHit], dict[str, Any]]:
    db_path = root / index_filename
    if not db_path.exists():
        build_index_fn(root)
    source_patterns = symbol_inventory_source_patterns(question, english_stopwords=english_stopwords)
    kind_filter = symbol_inventory_kind_filter(question)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        sources = symbol_inventory_sources(conn, source_patterns, limit=12)
        if sources:
            placeholders = ",".join("?" for _ in sources)
            kind_sql = ""
            params: list[Any] = [*sources]
            if kind_filter:
                kind_placeholders = ",".join("?" for _ in kind_filter)
                kind_sql = f" AND kind IN ({kind_placeholders})"
                params.extend(kind_filter)
            symbol_rows = conn.execute(
                f"""
                SELECT source_path, symbol, kind, line
                FROM symbols
                WHERE source_path IN ({placeholders}){kind_sql}
                ORDER BY source_path, line, kind, symbol
                LIMIT ?
                """,
                (*params, max(limit * 4, 80)),
            ).fetchall()
            chunk_rows = conn.execute(
                f"""
                SELECT *
                FROM chunks
                WHERE source_path IN ({placeholders})
                ORDER BY source_path, span
                LIMIT ?
                """,
                (*sources, max(len(sources) * 2, 12)),
            ).fetchall()
        else:
            symbol_rows = []
            chunk_rows = []
    finally:
        conn.close()
    hits: list[SearchHit] = []
    seen_sources: set[str] = set()
    for row in chunk_rows:
        source_path = str(row["source_path"])
        if source_path in seen_sources:
            continue
        seen_sources.add(source_path)
        hits.append(row_to_search_hit(row, score=130, reason="symbol_inventory"))
    symbols = [
        {
            "source_path": str(row["source_path"]),
            "symbol": str(row["symbol"]),
            "kind": str(row["kind"] or "symbol"),
            "line": int(row["line"] or 0),
        }
        for row in symbol_rows
    ]
    return hits[:limit], {
        "mode": "symbol_inventory",
        "filter": ",".join(kind_filter) if kind_filter else "all_symbols",
        "sources": sources,
        "count": len(symbols),
        "symbols": symbols[:80],
    }


def inventory_scan(
    root: Path,
    terms: list[str],
    *,
    limit: int,
    index_filename: str,
    build_index_fn: BuildIndexFn,
    relevance_scorer: RelevanceScorer,
) -> list[SearchHit]:
    db_path = root / index_filename
    if not db_path.exists():
        build_index_fn(root)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            ORDER BY source_path, span
            LIMIT ?
            """,
            (max(limit * 20, 200),),
        ).fetchall()
    finally:
        conn.close()
    hits: list[SearchHit] = []
    for row in rows:
        haystack = " ".join(
            [
                str(row["source_path"] or ""),
                str(row["normalized_path"] or ""),
                str(row["summary"] or ""),
                str(row["tags"] or ""),
                str(row["text"] or "")[:4000],
            ]
        )
        relevance = relevance_scorer(haystack)
        if relevance <= 0:
            continue
        hits.append(row_to_search_hit(row, score=50 + relevance, reason="inventory_scan"))
    return sorted(hits, key=lambda item: item.score, reverse=True)[:limit]


def inventory_all_chunks(
    root: Path,
    *,
    limit: int,
    index_filename: str,
    build_index_fn: BuildIndexFn,
) -> list[SearchHit]:
    db_path = root / index_filename
    if not db_path.exists():
        build_index_fn(root)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            ORDER BY source_path, span
            LIMIT ?
            """,
            (max(limit, 200),),
        ).fetchall()
    finally:
        conn.close()
    return [row_to_search_hit(row, score=50, reason="inventory_all_chunks") for row in rows]


def row_to_search_hit(row: sqlite3.Row, *, score: float, reason: str) -> SearchHit:
    return SearchHit(
        chunk_id=str(row["chunk_id"]),
        source_path=str(row["source_path"]),
        normalized_path=str(row["normalized_path"]),
        span=str(row["span"] or ""),
        text=str(row["text"] or ""),
        summary=str(row["summary"] or ""),
        tags=[item for item in str(row["tags"] or "").split() if item],
        evidence_type=str(row["evidence_type"] or ""),
        score=score,
        reason=reason,
    )


def symbol_inventory_sources(conn: sqlite3.Connection, patterns: list[str], *, limit: int) -> list[str]:
    rows = []
    seen: set[str] = set()
    if patterns:
        for pattern in patterns:
            like = f"%{pattern}%"
            for row in conn.execute(
                """
                SELECT source_path
                FROM files
                WHERE source_path LIKE ? OR normalized_path LIKE ?
                ORDER BY length(source_path), source_path
                LIMIT ?
                """,
                (like, like, limit),
            ):
                source_path = str(row["source_path"])
                if source_path not in seen:
                    seen.add(source_path)
                    rows.append(source_path)
                if len(rows) >= limit:
                    return rows
    return rows


def symbol_inventory_source_patterns(question: str, *, english_stopwords: Iterable[str] = ()) -> list[str]:
    patterns = re.findall(r"[\w./\\-]+\.[A-Za-z0-9]{1,8}", question)
    if patterns:
        return _dedupe_strings([item.replace("\\", "/") for item in patterns], limit=8)
    stopwords = {item.casefold() for item in english_stopwords}
    ignored = {"functions", "function", "classes", "class", "symbols", "symbol", "methods", "method", "list"}
    basenames = [
        token
        for token in re.findall(r"[A-Za-z0-9_-]+", question)
        if token.casefold() not in stopwords and token.casefold() not in ignored
    ]
    return _dedupe_strings(basenames, limit=4)


def symbol_inventory_kind_filter(question: str) -> list[str]:
    lowered = question.casefold()
    kinds: list[str] = []
    if any(marker in lowered for marker in ("function", "functions", "method", "methods", "函数", "方法")):
        kinds.append("function")
    if any(marker in lowered for marker in ("class", "classes", "类")):
        kinds.append("class")
    if any(marker in lowered for marker in ("config", "key", "keys", "配置", "键")):
        kinds.append("config_key")
    if any(marker in lowered for marker in ("import", "imports", "导入")):
        kinds.append("import")
    return _dedupe_strings(kinds, limit=6)


def file_inventory_filter(question: str) -> tuple[str, str, tuple[Any, ...]]:
    lowered = question.casefold()
    directory = file_inventory_directory(question)
    if directory:
        return (
            f"directory:{directory}",
            "(f.source_path = ? OR f.source_path LIKE ?)",
            (directory, f"{directory}/%"),
        )
    if any(marker in lowered for marker in ("python", ".py", "py files", "py 文件", "python 文件")):
        return "python_files", "(f.file_type = ? OR f.source_path LIKE ?)", ("py", "%.py")
    if any(marker in lowered for marker in ("test file", "test files", "tests", "测试文件", "测试")):
        return "test_files", "(f.evidence_type = ? OR f.source_path LIKE ? OR f.source_path LIKE ?)", ("test", "%test%", "%tests/%")
    if any(marker in lowered for marker in ("config", "configuration", "配置")):
        return (
            "config_files",
            "(f.evidence_type = ? OR f.file_type IN ('yaml','yml','json','toml','ini','env'))",
            ("config",),
        )
    if any(marker in lowered for marker in ("doc", "docs", "document", "文档")):
        return (
            "doc_files",
            "(f.evidence_type = ? OR f.file_type IN ('md','pdf','docx','doc','rtf','pptx'))",
            ("doc",),
        )
    return "all_files", "1 = 1", ()


def file_inventory_directory(question: str) -> str:
    patterns = [
        r"\b(?:under|inside|within|in)\s+([A-Za-z0-9_./\\-]+/?)(?=\s|$|[?.!,])",
        r"(?:目录|文件夹)\s*([A-Za-z0-9_./\\-]+/?)(?=\s|$|[?.!,])",
    ]
    candidates: list[str] = []
    for pattern in patterns:
        candidates.extend(match.group(1) for match in re.finditer(pattern, question, re.IGNORECASE))
    candidates.extend(
        token
        for token in re.findall(r"[A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)+/?", question)
        if "." not in Path(token.rstrip("/\\")).name
    )
    ignored = {"this", "project", "repo", "repository", "files", "file", "folder", "directory"}
    for candidate in candidates:
        cleaned = candidate.strip().strip("`'\".,;:?!()[]{}").replace("\\", "/").strip("/")
        if not cleaned or cleaned.casefold() in ignored:
            continue
        parts = [part for part in cleaned.split("/") if part and part.casefold() not in ignored]
        if parts:
            return "/".join(parts)
    return ""


def _dedupe_strings(values: list[str], *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


__all__ = [
    "aggregate_file_inventory",
    "aggregate_symbol_inventory",
    "file_inventory_directory",
    "file_inventory_filter",
    "inventory_all_chunks",
    "inventory_scan",
    "row_to_search_hit",
    "symbol_inventory_kind_filter",
    "symbol_inventory_source_patterns",
    "symbol_inventory_sources",
]
