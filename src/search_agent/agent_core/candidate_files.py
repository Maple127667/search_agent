from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable

from ..retrieval import SearchHit


TermMatcher = Callable[[str, str], bool]
RelevanceScorer = Callable[[list[str], str], float]
PathMentionPredicate = Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class CandidateConfidenceInputs:
    focus_terms: list[str]
    fallback_terms: list[str]
    threshold: int
    code_or_reference_requested: bool = False


def merge_query_file_candidates(retrieve_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in retrieve_results:
        if not isinstance(item, dict):
            continue
        file_gate = item.get("file_gate") if isinstance(item.get("file_gate"), dict) else {}
        for record in file_gate.get("accepted_files") or []:
            if not isinstance(record, dict):
                continue
            source_path = str(record.get("source_path") or "")
            if not source_path:
                continue
            current = grouped.get(source_path)
            if current is None or _confidence_score(record) > _confidence_score(current):
                grouped[source_path] = {**record, "source": "query_file_gate"}
    return sorted(grouped.values(), key=_confidence_score, reverse=True)


def merge_candidate_files(base: list[dict[str, Any]], additions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in [*additions, *base]:
        if not isinstance(item, dict):
            continue
        source_path = str(item.get("source_path") or "")
        if not source_path:
            continue
        current = grouped.get(source_path)
        if current is None or candidate_sort_score(item) > candidate_sort_score(current):
            grouped[source_path] = item
    return sorted(grouped.values(), key=candidate_sort_score, reverse=True)


def candidate_source_paths(candidate_files: list[dict[str, Any]]) -> list[str]:
    return _dedupe_strings(
        [str(item.get("source_path") or "") for item in candidate_files if isinstance(item, dict)],
        limit=80,
    )


def high_value_candidate_sources(candidate_files: list[dict[str, Any]]) -> list[str]:
    sources: list[str] = []
    for item in candidate_files:
        if not isinstance(item, dict):
            continue
        source_path = str(item.get("source_path") or "")
        if not source_path:
            continue
        folded = source_path.replace("\\", "/").casefold()
        tags = {tag.casefold() for tag in _string_list(item.get("tags"))}
        evidence_type = str(item.get("evidence_type") or "").casefold()
        if (
            evidence_type in {"doc", "data", "config", "media"}
            or folded.endswith((".pdf", ".docx", ".xlsx", ".pptx", ".md", ".txt"))
            or tags.intersection({"pdf", "docx", "xlsx", "manual", "spec", "metadata"})
        ):
            sources.append(source_path)
    return _dedupe_strings(sources, limit=40)


def candidate_sort_score(item: dict[str, Any]) -> float:
    confidence = item.get("confidence")
    if confidence is not None:
        return float(confidence or 0)
    return float(item.get("score") or 0) * 0.5


def build_candidate_file_hits(
    hits: list[SearchHit],
    *,
    terms: list[str],
    fuzzy_relevance: RelevanceScorer,
    limit: int,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    grouped: dict[str, SearchHit] = {}
    for hit in hits:
        relevance = fuzzy_relevance(terms, _candidate_hit_haystack(hit))
        if relevance <= 0 and hit.reason not in {"fts", "metadata"}:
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
            score=max(hit.score, 55 + relevance),
            reason="candidate_file",
        )
        current = grouped.get(scored.source_path)
        if current is None or scored.score > current.score:
            grouped[scored.source_path] = scored
    selected = sorted(grouped.values(), key=lambda item: item.score, reverse=True)[:limit]
    records = [candidate_file_record(hit) for hit in selected]
    return selected, records


def candidate_file_record(hit: SearchHit) -> dict[str, Any]:
    return {
        "source_path": hit.source_path,
        "normalized_path": hit.normalized_path,
        "evidence_type": hit.evidence_type,
        "summary": hit.summary,
        "score": hit.score,
        "tags": hit.tags,
    }


def with_candidate_confidence(
    item: dict[str, Any],
    *,
    inputs: CandidateConfidenceInputs,
    term_in_text: TermMatcher,
    fuzzy_relevance: RelevanceScorer,
    path_mentioned: PathMentionPredicate,
) -> dict[str, Any]:
    if item.get("confidence") is not None:
        return item
    source_path = str(item.get("source_path") or "")
    haystack = " ".join(
        [
            source_path,
            str(item.get("normalized_path") or ""),
            str(item.get("summary") or ""),
            " ".join(_string_list(item.get("tags"))),
        ]
    )
    focus_terms = _dedupe_strings(inputs.focus_terms, limit=24)
    fallback_terms = _dedupe_strings(inputs.fallback_terms, limit=24)
    focus_hits = [term for term in focus_terms if term_in_text(term, haystack)]
    focus_ratio = len(focus_hits) / max(len(focus_terms), 1) if focus_terms else 1.0
    relevance = fuzzy_relevance(focus_terms or fallback_terms, haystack)
    confidence = min(
        100.0,
        max(0.0, 25 + min(relevance, 45) * 0.9 + focus_ratio * 28 + float(item.get("score") or 0) * 0.12),
    )
    if path_mentioned(source_path):
        confidence = min(100.0, confidence + 30)
    evidence_type = str(item.get("evidence_type") or "").casefold()
    if inputs.code_or_reference_requested:
        if evidence_type == "runtime_code":
            confidence = min(100.0, confidence + 34)
        elif evidence_type == "doc":
            confidence = max(0.0, confidence - 14)
    return {
        **item,
        "confidence": round(confidence, 1),
        "threshold": inputs.threshold,
        "reason": str(item.get("reason") or f"candidate confidence; focus {len(focus_hits)}/{len(focus_terms)}"),
    }


def _confidence_score(item: dict[str, Any]) -> float:
    return float(item.get("confidence") or 0)


def _candidate_hit_haystack(hit: SearchHit) -> str:
    return " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)])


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
    "CandidateConfidenceInputs",
    "build_candidate_file_hits",
    "candidate_file_record",
    "candidate_sort_score",
    "candidate_source_paths",
    "high_value_candidate_sources",
    "merge_candidate_files",
    "merge_query_file_candidates",
    "with_candidate_confidence",
]
