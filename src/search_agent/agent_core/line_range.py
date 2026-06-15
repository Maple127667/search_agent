from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import hashlib
import re
import sqlite3

from ..retrieval import SearchHit
from .source_file_reader import read_source_text, resolve_source_file
from .source_grep import SOURCE_GREP_EXTENSIONS, source_newer_than_index, source_path_evidence_type


BuildIndexFn = Callable[[Path], Any]


def asks_line_range(question: str) -> bool:
    return parse_line_range_request(question) is not None


def parse_line_range_request(question: str) -> tuple[str, int, int] | None:
    path_pattern = r"([\w./\\-]+\.[A-Za-z0-9]{1,8})"
    range_patterns = [
        rf"(?:lines?|line)\s+(\d+)\s*(?:-|to|~|～)\s*(\d+)\s+(?:of|from)\s+{path_pattern}",
        rf"{path_pattern}\s+(?:L|line\s*)(\d+)\s*(?:-|to|~|～)\s*(?:L|line\s*)?(\d+)",
        rf"{path_pattern}:(\d+)\s*(?:-|to|~|～)\s*(\d+)",
        rf"(?:第)?\s*(\d+)\s*(?:-|到|至|~|～)\s*(\d+)\s*行.*?{path_pattern}",
    ]
    for index, pattern in enumerate(range_patterns):
        match = re.search(pattern, question, re.IGNORECASE)
        if not match:
            continue
        if index in {0, 3}:
            start_line = int(match.group(1))
            end_line = int(match.group(2))
            path = match.group(3)
        else:
            path = match.group(1)
            start_line = int(match.group(2))
            end_line = int(match.group(3))
        if start_line > end_line:
            start_line, end_line = end_line, start_line
        if end_line - start_line > 300:
            end_line = start_line + 300
        return path.replace("\\", "/"), start_line, end_line
    return None


def aggregate_line_range(
    root: Path,
    question: str,
    *,
    source_root: Path | None = None,
    limit: int,
    index_filename: str,
    build_index_fn: BuildIndexFn,
) -> tuple[list[SearchHit], dict[str, Any]]:
    request = parse_line_range_request(question)
    if request is None:
        return [], {"mode": "line_range", "found": False, "error": "line range not parsed"}
    requested_path, start_line, end_line = request
    if source_root is not None:
        source_hit, source_result = source_line_range_hit(root, source_root, requested_path, start_line, end_line)
        if source_hit is not None:
            return [source_hit], source_result
    db_path = root / index_filename
    if not db_path.exists():
        build_index_fn(root)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        source_path = resolve_source_path(conn, requested_path)
        if not source_path:
            return [], {
                "mode": "line_range",
                "found": False,
                "requested_path": requested_path,
                "start_line": start_line,
                "end_line": end_line,
                "error": "file not found",
            }
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            WHERE source_path = ?
            ORDER BY span
            LIMIT ?
            """,
            (source_path, max(limit * 4, 80)),
        ).fetchall()
    finally:
        conn.close()
    hits: list[SearchHit] = []
    for row in rows:
        chunk_start = span_start_line(str(row["span"] or ""))
        chunk_end = span_end_line(str(row["span"] or ""))
        if chunk_start is None or chunk_end is None or chunk_end < start_line or chunk_start > end_line:
            continue
        text_lines = str(row["text"] or "").splitlines()
        local_start = max(start_line, chunk_start)
        local_end = min(end_line, chunk_start + max(len(text_lines), 1) - 1, chunk_end)
        first_index = max(0, local_start - chunk_start)
        last_index = max(first_index, local_end - chunk_start)
        selected = text_lines[first_index : last_index + 1]
        if not selected:
            continue
        span = f"L{local_start}" if local_start == local_end else f"L{local_start}-L{local_end}"
        hits.append(
            SearchHit(
                chunk_id=f"{row['chunk_id']}:line_range:{local_start}-{local_end}",
                source_path=str(row["source_path"]),
                normalized_path=str(row["normalized_path"]),
                span=span,
                text="\n".join(selected),
                summary=f"Requested line range {span} from {row['source_path']}",
                tags=[item for item in str(row["tags"] or "").split() if item],
                evidence_type=str(row["evidence_type"] or ""),
                score=260,
                reason="line_range",
            )
        )
    return hits, {
        "mode": "line_range",
        "found": bool(hits),
        "requested_path": requested_path,
        "source_path": source_path,
        "start_line": start_line,
        "end_line": end_line,
        "ranges": [
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "text": hit.text,
            }
            for hit in hits[:10]
        ],
    }


def source_line_range_hit(
    normalized_root: Path,
    source_root: Path,
    requested_path: str,
    start_line: int,
    end_line: int,
) -> tuple[SearchHit | None, dict[str, Any]]:
    source_file = resolve_source_file(source_root, requested_path)
    if source_file is None:
        return None, {}
    if source_file.suffix.casefold() not in SOURCE_GREP_EXTENSIONS:
        return None, {}
    try:
        text_result = read_source_text(source_file)
    except OSError:
        return None, {}
    lines = text_result.splitlines()
    if not lines:
        return None, {}
    local_start = max(1, start_line)
    local_end = min(len(lines), end_line)
    if local_start > local_end:
        return None, {}
    selected = lines[local_start - 1 : local_end]
    relative_path = source_file.relative_to(source_root).as_posix()
    span = f"L{local_start}" if local_start == local_end else f"L{local_start}-L{local_end}"
    text = "\n".join(selected)
    tags = ["line_range", "source_line_range", "live_source"]
    if source_newer_than_index(normalized_root, source_file, relative_path):
        tags.append("source_newer_than_index")
    hit = SearchHit(
        chunk_id=source_line_chunk_id(relative_path, local_start, local_end, text),
        source_path=relative_path,
        normalized_path=f"source://{relative_path}",
        span=span,
        text=text,
        summary=f"Live source line range {span} from {relative_path}",
        tags=tags,
        evidence_type=source_path_evidence_type(relative_path),
        score=320,
        reason="line_range",
    )
    return hit, {
        "mode": "line_range",
        "found": True,
        "requested_path": requested_path,
        "source_path": relative_path,
        "start_line": start_line,
        "end_line": end_line,
        "source_current": True,
        "ranges": [
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "text": hit.text,
            }
        ],
    }


def resolve_source_path(conn: sqlite3.Connection, requested_path: str) -> str:
    normalized = requested_path.replace("\\", "/").casefold()
    rows = conn.execute(
        """
        SELECT source_path
        FROM files
        WHERE lower(replace(source_path, '\\', '/')) = ?
           OR lower(replace(normalized_path, '\\', '/')) = ?
           OR lower(source_path) LIKE ?
        ORDER BY length(source_path), source_path
        LIMIT 1
        """,
        (normalized, normalized, f"%{Path(requested_path).name.casefold()}"),
    ).fetchall()
    return str(rows[0]["source_path"]) if rows else ""


def source_line_chunk_id(source_path: str, start_line: int, end_line: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_path}:{start_line}:{end_line}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"src_line_{digest}"


def span_start_line(span: str) -> int | None:
    match = re.search(r"L(\d+)", span)
    return int(match.group(1)) if match else None


def strict_span_start_line(span: str) -> int | None:
    text = str(span or "")
    if not text.startswith("L"):
        return None
    first = text[1:].split("-", 1)[0]
    try:
        return int(first)
    except ValueError:
        return None


def span_end_line(span: str) -> int | None:
    matches = re.findall(r"L(\d+)", span)
    if matches:
        return int(matches[-1])
    return span_start_line(span)


__all__ = [
    "aggregate_line_range",
    "asks_line_range",
    "parse_line_range_request",
    "resolve_source_path",
    "source_line_chunk_id",
    "source_line_range_hit",
    "span_end_line",
    "span_start_line",
    "strict_span_start_line",
]
