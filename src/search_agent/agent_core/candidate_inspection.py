from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
import hashlib

from ..retrieval import SearchHit


InspectPathFn = Callable[[Path, str], dict[str, Any]]
RelevanceScorer = Callable[[str], float]
PathMentionedFn = Callable[[str], bool]


def inspect_candidate_files(
    root: Path,
    candidates: list[dict[str, Any]],
    *,
    terms: list[str],
    wants_structure: bool,
    inspect_path_fn: InspectPathFn,
    relevance_scorer: RelevanceScorer,
    path_mentioned_fn: PathMentionedFn,
    limit: int,
    max_workers: int = 6,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    if not candidates:
        return [], []
    selected_candidates = candidates[:limit]
    if len(selected_candidates) <= 1:
        inspected_items = [
            inspect_candidate_file(
                root,
                selected_candidates[0],
                terms=terms,
                wants_structure=wants_structure,
                inspect_path_fn=inspect_path_fn,
                relevance_scorer=relevance_scorer,
                path_mentioned_fn=path_mentioned_fn,
            )
        ] if selected_candidates else []
    else:
        inspected_by_index: dict[int, tuple[list[SearchHit], dict[str, Any] | None]] = {}
        with ThreadPoolExecutor(max_workers=min(len(selected_candidates), max_workers)) as executor:
            futures = {
                executor.submit(
                    inspect_candidate_file,
                    root,
                    candidate,
                    terms=terms,
                    wants_structure=wants_structure,
                    inspect_path_fn=inspect_path_fn,
                    relevance_scorer=relevance_scorer,
                    path_mentioned_fn=path_mentioned_fn,
                ): index
                for index, candidate in enumerate(selected_candidates)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    inspected_by_index[index] = future.result()
                except Exception:
                    inspected_by_index[index] = ([], None)
        inspected_items = [inspected_by_index[index] for index in sorted(inspected_by_index)]
    hits: list[SearchHit] = []
    inspections: list[dict[str, Any]] = []
    for item_hits, inspection in inspected_items:
        hits.extend(item_hits)
        if inspection:
            inspections.append(inspection)
    return hits, inspections


def inspect_candidate_file(
    root: Path,
    candidate: dict[str, Any],
    *,
    terms: list[str],
    wants_structure: bool,
    inspect_path_fn: InspectPathFn,
    relevance_scorer: RelevanceScorer,
    path_mentioned_fn: PathMentionedFn,
) -> tuple[list[SearchHit], dict[str, Any] | None]:
    source_path = str(candidate.get("source_path") or "")
    if not source_path:
        return [], None
    try:
        inspected = inspect_path_fn(root, source_path)
    except FileNotFoundError:
        return [], None
    manifest = inspected.get("manifest") or {}
    attrs = inspected.get("attributes") or {}
    if not manifest or not attrs:
        return [], None
    tags = _string_list(attrs.get("tags"))[:30]
    chunks = [item for item in attrs.get("chunks") or [] if isinstance(item, dict)]
    relevant_chunks = relevant_file_chunks(chunks, relevance_scorer, limit=4)
    symbols = symbol_preview(attrs.get("symbol_details") or [], limit=16)
    config_keys = _string_list(attrs.get("config_keys"))[:16]
    imports = _string_list(attrs.get("imports"))[:12]
    segments = attrs.get("segments") or []
    chunk_preview = [
        {
            "span": str(chunk.get("span") or ""),
            "evidence_type": str(chunk.get("evidence_type") or ""),
            "summary": str(chunk.get("summary") or "")[:180],
        }
        for chunk in (relevant_chunks or chunks[:8])
    ]
    inspection = {
        "source_path": str(manifest.get("source_path") or source_path),
        "normalized_path": str(manifest.get("normalized_path") or candidate.get("normalized_path") or ""),
        "file_type": str(manifest.get("file_type") or ""),
        "status": str(manifest.get("status") or ""),
        "summary": str(manifest.get("summary") or attrs.get("summary") or "")[:300],
        "tags": tags[:16],
        "chunk_count": len(chunks),
        "symbols": symbols[:8],
        "config_keys": config_keys[:8],
        "imports": imports[:8],
        "segment_count": len(segments) if isinstance(segments, list) else 0,
        "chunks": chunk_preview[:5],
        "relevant_text": "\n\n".join(str(chunk.get("text") or "")[:1200] for chunk in relevant_chunks),
    }
    text = render_inspection_evidence(inspection)
    relevance = relevance_scorer(text)
    path_mentioned = path_mentioned_fn(source_path)
    score = 90 + relevance + (120 if path_mentioned else 0) + (90 if wants_structure else 0)
    hits = [
        SearchHit(
            chunk_id=f"inspect:{_stable_hash(source_path)}",
            source_path=source_path,
            normalized_path=str(inspection["normalized_path"]),
            span="inspect",
            text=text,
            summary=f"Structured inspection for {source_path}",
            tags=_dedupe_strings([*tags, "inspect", "attributes"], limit=20),
            evidence_type=str(candidate.get("evidence_type") or "generic"),
            score=score,
            reason="inspect_candidate_files",
        )
    ]
    for index, chunk in enumerate(relevant_chunks):
        chunk_text = str(chunk.get("text") or "")
        if not chunk_text.strip():
            continue
        chunk_span = str(chunk.get("span") or f"chunk:{index + 1}")
        chunk_relevance = relevance_scorer(" ".join([source_path, str(chunk.get("summary") or ""), chunk_text]))
        hits.append(
            SearchHit(
                chunk_id=f"inspect_chunk:{_stable_hash(source_path + ':' + chunk_span + ':' + str(index))}",
                source_path=source_path,
                normalized_path=str(inspection["normalized_path"]),
                span=chunk_span,
                text=chunk_text,
                summary=str(chunk.get("summary") or f"Relevant chunk from {source_path}")[:220],
                tags=_dedupe_strings([*tags, "inspect", "candidate_chunk"], limit=20),
                evidence_type=str(chunk.get("evidence_type") or candidate.get("evidence_type") or "generic"),
                score=120 + chunk_relevance + (120 if path_mentioned else 0),
                reason="inspect_candidate_files",
            )
        )
    return hits, inspection


def relevant_file_chunks(chunks: list[dict[str, Any]], relevance_scorer: RelevanceScorer, *, limit: int) -> list[dict[str, Any]]:
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for index, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "")
        summary = str(chunk.get("summary") or "")
        haystack = " ".join([summary, text])
        relevance = relevance_scorer(haystack)
        if relevance <= 0:
            continue
        scored.append((relevance, index, chunk))
    return [chunk for _score, _index, chunk in sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]]


def symbol_preview(items: Any, *, limit: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        result.append(
            {
                "name": str(item.get("name") or "")[:120],
                "kind": str(item.get("kind") or "symbol"),
                "line": int(item.get("line") or 0),
            }
        )
        if len(result) >= limit:
            break
    return result


def render_inspection_evidence(inspection: dict[str, Any]) -> str:
    lines = [
        f"Structured inspection for {inspection.get('source_path')}",
        f"File type: {inspection.get('file_type')}",
        f"Status: {inspection.get('status')}",
        f"Summary: {inspection.get('summary')}",
        "Tags: " + ", ".join(_string_list(inspection.get("tags"))),
        f"Chunk count: {inspection.get('chunk_count')}",
    ]
    if inspection.get("config_keys"):
        lines.append("Config keys: " + ", ".join(_string_list(inspection.get("config_keys"))))
    if inspection.get("imports"):
        lines.append("Imports: " + ", ".join(_string_list(inspection.get("imports"))))
    symbols = inspection.get("symbols") or []
    if isinstance(symbols, list) and symbols:
        lines.append(
            "Symbols: "
            + ", ".join(
                f"{item.get('kind')}:{item.get('name')}@{item.get('line')}"
                for item in symbols
                if isinstance(item, dict)
            )
        )
    if int(inspection.get("segment_count") or 0):
        lines.append(f"Media segments: {inspection.get('segment_count')}")
    chunks = inspection.get("chunks") or []
    if isinstance(chunks, list) and chunks:
        lines.append("Chunks:")
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            lines.append(f"- {chunk.get('span')} [{chunk.get('evidence_type')}]: {chunk.get('summary')}")
    if inspection.get("relevant_text"):
        lines.append("Relevant text:")
        lines.append(str(inspection.get("relevant_text"))[:2400])
    return "\n".join(line for line in lines if str(line).strip())


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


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


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


__all__ = [
    "inspect_candidate_file",
    "inspect_candidate_files",
    "relevant_file_chunks",
    "render_inspection_evidence",
    "symbol_preview",
]
