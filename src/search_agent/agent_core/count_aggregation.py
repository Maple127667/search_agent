from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import re

from ..retrieval import SearchHit
from .inventory_aggregation import inventory_all_chunks, inventory_scan
from .line_range import span_start_line


BuildIndexFn = Callable[[Path], Any]
RelevanceScorer = Callable[[str], float]


def aggregate_count(
    root: Path,
    question: str,
    existing_hits: list[SearchHit],
    analysis: dict[str, Any],
    *,
    subject: str,
    terms: list[str],
    limit: int,
    index_filename: str,
    build_index_fn: BuildIndexFn,
    relevance_scorer: RelevanceScorer,
) -> tuple[list[SearchHit], dict[str, Any]]:
    inventory_hits = inventory_scan(
        root,
        terms,
        limit=limit,
        index_filename=index_filename,
        build_index_fn=build_index_fn,
        relevance_scorer=relevance_scorer,
    )
    candidates = [*existing_hits, *inventory_hits]
    if looks_like_week_count_question(question, analysis):
        if not candidates:
            candidates = inventory_all_chunks(
                root,
                limit=max(limit, 200),
                index_filename=index_filename,
                build_index_fn=build_index_fn,
            )
        week_hits, week_aggregation = aggregate_week_count(
            question,
            candidates,
            analysis,
            subject=subject,
            terms=terms,
            limit=limit,
            relevance_scorer=relevance_scorer,
        )
        if week_aggregation["count"] > 0:
            return week_hits, week_aggregation
    by_file: dict[str, SearchHit] = {}
    for hit in candidates:
        relevance = relevance_scorer(" ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)]))
        if relevance <= 0:
            continue
        scored = SearchHit(
            chunk_id=hit.chunk_id,
            source_path=hit.source_path,
            normalized_path=hit.normalized_path,
            span=hit.span,
            text=hit.text,
            summary=hit.summary,
            tags=hit.tags,
            evidence_type=hit.evidence_type,
            score=max(hit.score, 80 + relevance),
            reason="aggregate_evidence",
        )
        current = by_file.get(scored.source_path)
        if current is None or scored.score > current.score:
            by_file[scored.source_path] = scored
    hits = sorted(by_file.values(), key=lambda item: item.score, reverse=True)[:limit]
    return hits, {
        "mode": "count_distinct_source_path",
        "subject": subject,
        "unit": analysis.get("unit") or "",
        "count": len(hits),
        "files": [
            {"source_path": hit.source_path, "span": hit.span, "summary": hit.summary, "score": hit.score}
            for hit in hits[:20]
        ],
    }


def looks_like_week_count_question(question: str, analysis: dict[str, Any]) -> bool:
    text = " ".join([question, str(analysis.get("subject") or ""), str(analysis.get("unit") or "")]).casefold()
    return any(marker in text for marker in ("周", "week", "weekly", "w周"))


def aggregate_week_count(
    question: str,
    candidates: list[SearchHit],
    analysis: dict[str, Any],
    *,
    subject: str,
    terms: list[str],
    limit: int,
    relevance_scorer: RelevanceScorer,
) -> tuple[list[SearchHit], dict[str, Any]]:
    by_marker: dict[str, dict[str, Any]] = {}
    by_file: dict[str, SearchHit] = {}
    for hit in candidates:
        haystack = " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)])
        relevance = relevance_scorer(haystack)
        markers = week_markers("\n".join([hit.source_path, hit.summary, hit.text]), source_path=hit.source_path, span=hit.span)
        if not markers:
            continue
        if relevance <= 0:
            relevance = 1.0
        current = by_file.get(hit.source_path)
        if current is None or hit.score > current.score:
            by_file[hit.source_path] = SearchHit(
                chunk_id=hit.chunk_id,
                source_path=hit.source_path,
                normalized_path=hit.normalized_path,
                span=hit.span,
                text=hit.text,
                summary=hit.summary,
                tags=hit.tags,
                evidence_type=hit.evidence_type,
                score=max(hit.score, 92 + relevance),
                reason="aggregate_evidence:aggregate_week_count",
            )
        for marker in markers:
            existing = by_marker.get(marker["key"])
            if existing is None or hit.score > float(existing.get("score") or 0):
                by_marker[marker["key"]] = {**marker, "score": max(hit.score, 92 + relevance)}
    hits = sorted(by_file.values(), key=lambda item: item.score, reverse=True)[:limit]
    items = sorted(
        by_marker.values(),
        key=lambda item: (str(item.get("source_path") or ""), int(item.get("line") or 0), str(item.get("label") or "")),
    )
    return hits, {
        "mode": "count_distinct_week_marker",
        "method": "按周标记去重计数",
        "subject": subject,
        "unit": analysis.get("unit") or "周",
        "count": len(items),
        "items": [
            {
                "label": item.get("label"),
                "source_path": item.get("source_path"),
                "span": item.get("span"),
                "line": item.get("line"),
                "text": item.get("text"),
            }
            for item in items[:50]
        ],
        "files": [
            {"source_path": hit.source_path, "span": hit.span, "summary": hit.summary, "score": hit.score}
            for hit in hits[:20]
        ],
    }


def week_markers(text: str, *, source_path: str, span: str) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    start_line = span_start_line(span) or 1
    date_patterns: list[tuple[str, str]] = [
        ("date", r"\b(20\d{2})[-_/](0?[1-9]|1[0-2])[-_/]([0-3]?\d)\b"),
    ]
    specific_patterns: list[tuple[str, str]] = [
        ("iso_week", r"\b(20\d{2})[-_/ ]?W(?:eek)?[-_ ]?([0-5]?\d)\b"),
        ("cn_year_week", r"(20\d{2})\s*年\s*第?\s*([0-5]?\d)\s*周"),
    ]
    generic_patterns: list[tuple[str, str]] = [
        ("cn_week", r"第\s*([0-5]?\d)\s*周"),
        ("en_week", r"\bweek\s*([0-5]?\d)\b"),
        ("compact_week", r"\bW([0-5]?\d)\b"),
    ]
    for offset, line in enumerate(text.splitlines(), start=0):
        stripped = line.strip()
        if not stripped:
            continue
        line_specific_weeks: set[int] = set()
        for _kind, pattern in date_patterns:
            for match in re.finditer(pattern, stripped, flags=re.IGNORECASE):
                year = int(match.group(1))
                month = int(match.group(2))
                day = int(match.group(3))
                if day < 1 or day > 31:
                    continue
                key = f"{year:04d}-{month:02d}-{day:02d}"
                markers.append(
                    {
                        "key": key,
                        "label": key,
                        "source_path": source_path,
                        "span": span,
                        "line": start_line + offset,
                        "text": stripped[:220],
                    }
                )
        for _kind, pattern in specific_patterns:
            for match in re.finditer(pattern, stripped, flags=re.IGNORECASE):
                year = match.group(1)
                week = int(match.group(2))
                line_specific_weeks.add(week)
                key = f"{year}-W{week:02d}"
                label = key
                markers.append(
                    {
                        "key": key,
                        "label": label,
                        "source_path": source_path,
                        "span": span,
                        "line": start_line + offset,
                        "text": stripped[:220],
                    }
                )
        for _kind, pattern in generic_patterns:
            for match in re.finditer(pattern, stripped, flags=re.IGNORECASE):
                week = int(match.group(1))
                if week in line_specific_weeks:
                    continue
                key = f"{source_path}:W{week:02d}"
                label = f"第{week}周"
                markers.append(
                    {
                        "key": key,
                        "label": label,
                        "source_path": source_path,
                        "span": span,
                        "line": start_line + offset,
                        "text": stripped[:220],
                    }
                )
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for marker in markers:
        key = str(marker["key"])
        if key in seen:
            continue
        seen.add(key)
        result.append(marker)
    return result


__all__ = [
    "aggregate_count",
    "aggregate_week_count",
    "looks_like_week_count_question",
    "week_markers",
]
