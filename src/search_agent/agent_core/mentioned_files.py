from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import sqlite3

from ..retrieval import SearchHit
from .inventory_aggregation import row_to_search_hit
from .line_range import source_line_chunk_id
from .source_file_reader import read_source_text, resolve_source_file
from .source_grep import source_grep_file_allowed, source_grep_path_filters, source_newer_than_index, source_path_evidence_type


BuildIndexFn = Callable[[Path], Any]


def read_mentioned_files(
    root: Path,
    question: str,
    *,
    source_root: Path | None = None,
    limit: int,
    index_filename: str,
    build_index_fn: BuildIndexFn,
) -> list[SearchHit]:
    db_path = root / index_filename
    if not db_path.exists():
        build_index_fn(root)
    normalized_question = question.replace("\\", "/").casefold()
    explicit_paths = source_grep_path_filters(question)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        file_rows = conn.execute(
            """
            SELECT source_path, normalized_path
            FROM files
            ORDER BY source_path
            """
        ).fetchall()
        basename_counts: dict[str, int] = {}
        for row in file_rows:
            basename = Path(str(row["source_path"] or "")).name.casefold()
            if basename:
                basename_counts[basename] = basename_counts.get(basename, 0) + 1
        mentioned_sources: list[str] = []
        for row in file_rows:
            source_path = str(row["source_path"] or "")
            normalized_path = str(row["normalized_path"] or "")
            source_folded = source_path.casefold()
            normalized_folded = normalized_path.casefold()
            basename = Path(source_path).name.casefold()
            if source_folded and source_folded in normalized_question:
                mentioned_sources.append(source_path)
            elif normalized_folded and normalized_folded in normalized_question:
                mentioned_sources.append(source_path)
            elif basename and basename_counts.get(basename, 0) == 1 and basename in normalized_question:
                mentioned_sources.append(source_path)
        mentioned_sources = _dedupe_strings([*mentioned_sources, *explicit_paths], limit=8)
        rows: list[sqlite3.Row] = []
        for source_path in mentioned_sources:
            rows.extend(
                conn.execute(
                    """
                    SELECT *
                    FROM chunks
                    WHERE source_path = ?
                    ORDER BY span
                    LIMIT ?
                    """,
                    (source_path, max(1, limit // max(len(mentioned_sources), 1))),
                ).fetchall()
            )
    finally:
        conn.close()
    source_hits = read_mentioned_source_files(root, source_root, mentioned_sources, limit=limit) if source_root is not None else []
    hits = [row_to_search_hit(row, score=145, reason="mentioned_file_context") for row in rows[:limit]]
    normalized_hits = [
        SearchHit(
            chunk_id=hit.chunk_id,
            source_path=hit.source_path,
            normalized_path=hit.normalized_path,
            span=hit.span,
            text=hit.text,
            summary=hit.summary,
            tags=hit.tags,
            evidence_type=hit.evidence_type,
            score=hit.score,
            reason="mentioned_file",
        )
        for hit in hits
    ]
    merged: dict[str, SearchHit] = {}
    for hit in [*source_hits, *normalized_hits]:
        current = merged.get(hit.chunk_id)
        if current is None or hit.score > current.score:
            merged[hit.chunk_id] = hit
    return sorted(merged.values(), key=lambda item: item.score, reverse=True)[:limit]


def read_mentioned_source_files(
    normalized_root: Path,
    source_root: Path | None,
    mentioned_sources: list[str],
    *,
    limit: int,
) -> list[SearchHit]:
    if source_root is None or not source_root.exists() or not mentioned_sources:
        return []
    hits: list[SearchHit] = []
    for requested_path in mentioned_sources[:8]:
        source_file = resolve_source_file(source_root, requested_path)
        if source_file is None or not source_grep_file_allowed(source_root, source_file):
            continue
        relative_path = source_file.relative_to(source_root).as_posix()
        if not source_newer_than_index(normalized_root, source_file, relative_path):
            continue
        try:
            text = read_source_text(source_file)
        except OSError:
            continue
        tags = ["mentioned_file", "mentioned_source_file", "live_source", "source_newer_than_index"]
        evidence_type = source_path_evidence_type(relative_path)
        hits.extend(
            source_text_chunks(
                relative_path,
                text,
                evidence_type=evidence_type,
                tags=tags,
                limit=max(1, limit - len(hits)),
            )
        )
        if len(hits) >= limit:
            break
    return hits[:limit]


def source_text_chunks(
    source_path: str,
    text: str,
    *,
    evidence_type: str,
    tags: list[str],
    limit: int,
    max_chars: int = 2400,
) -> list[SearchHit]:
    lines = text.splitlines()
    chunks: list[SearchHit] = []
    buffer: list[str] = []
    start_line = 1
    for index, line in enumerate(lines, start=1):
        if not buffer:
            start_line = index
        buffer.append(line)
        if sum(len(item) + 1 for item in buffer) >= max_chars:
            chunk_text = "\n".join(buffer).strip()
            if chunk_text:
                chunks.append(source_text_chunk(source_path, start_line, index, chunk_text, evidence_type, tags))
            buffer = []
            if len(chunks) >= limit:
                return chunks
    if buffer and len(chunks) < limit:
        chunk_text = "\n".join(buffer).strip()
        if chunk_text:
            chunks.append(source_text_chunk(source_path, start_line, len(lines), chunk_text, evidence_type, tags))
    return chunks


def source_text_chunk(source_path: str, start_line: int, end_line: int, text: str, evidence_type: str, tags: list[str]) -> SearchHit:
    span = f"L{start_line}" if start_line == end_line else f"L{start_line}-L{end_line}"
    return SearchHit(
        chunk_id=source_line_chunk_id(source_path, start_line, end_line, text),
        source_path=source_path,
        normalized_path=f"source://{source_path}",
        span=span,
        text=text,
        summary=f"Current source file content {span} from {source_path}",
        tags=tags,
        evidence_type=evidence_type,
        score=240,
        reason="mentioned_source_file",
    )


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
    "read_mentioned_files",
    "read_mentioned_source_files",
    "source_text_chunk",
    "source_text_chunks",
]
