from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..retrieval import SearchHit


TermInHitFn = Callable[[str, SearchHit], bool]
TermInTextFn = Callable[[str, str], bool]
FuzzyRelevanceFn = Callable[[list[str], str], float]
PathMentionedFn = Callable[[str], bool]
HitPredicateFn = Callable[[SearchHit], bool]


@dataclass(frozen=True, slots=True)
class CollectorScoringSignals:
    focus_terms: list[str] = field(default_factory=list)
    question_terms: list[str] = field(default_factory=list)
    query_terms: list[str] = field(default_factory=list)
    intent: str = ""
    wants_code: bool = False
    wants_reference: bool = False
    asks_concrete_value: bool = False
    needs_cross_file_coverage: bool = False
    comparison_required: bool = False


@dataclass(frozen=True, slots=True)
class CollectorScoringPredicates:
    term_in_hit: TermInHitFn
    term_in_text: TermInTextFn
    fuzzy_relevance: FuzzyRelevanceFn
    path_mentioned: PathMentionedFn
    hit_has_concrete_value: HitPredicateFn


def score_collected_hits(
    collector: str,
    hits: list[SearchHit],
    *,
    signals: CollectorScoringSignals,
    predicates: CollectorScoringPredicates,
) -> list[SearchHit]:
    return [
        with_collector_score(hit, collector, collector_score_hit(collector, hit, signals=signals, predicates=predicates))
        for hit in hits
    ]


def collector_score_hit(
    collector: str,
    hit: SearchHit,
    *,
    signals: CollectorScoringSignals,
    predicates: CollectorScoringPredicates,
) -> tuple[float, str]:
    focus_terms = signals.focus_terms
    covered_focus = [term for term in focus_terms if predicates.term_in_hit(term, hit)]
    score = 35.0
    notes: list[str] = []
    if focus_terms:
        focus_ratio = len(covered_focus) / max(len(focus_terms), 1)
        score += min(30.0, 30.0 * focus_ratio)
        notes.append(f"focus {len(covered_focus)}/{len(focus_terms)}")
    else:
        notes.append("no focus gate")
    if signals.query_terms:
        covered_query = sum(1 for term in signals.query_terms[:8] if predicates.term_in_hit(term, hit))
        score += min(12.0, 12.0 * covered_query / max(min(len(signals.query_terms), 8), 1))
        notes.append(f"query {covered_query}/{min(len(signals.query_terms), 8)}")
    if signals.asks_concrete_value:
        if predicates.hit_has_concrete_value(hit):
            score += 24.0
            notes.append("contains concrete value")
        else:
            score -= 18.0
            notes.append("missing concrete value")
    if hit.evidence_type in {"runtime_code", "test", "config", "memory"}:
        score += 10.0
        notes.append("authoritative type")
    elif hit.evidence_type in {"doc", "data", "media"}:
        score += 6.0
    if collector in {"inspect_candidate_files", "read_mentioned_files", "aggregate_evidence"}:
        score += 12.0
        notes.append("deep read")
    if collector == "agent_search_queries":
        score += 18.0
        notes.append("agent requested search")
    if collector == "agent_collect_evidence":
        score += 28.0
        notes.append("agent requested full collection")
    if collector == "read_source_files":
        score += 32.0
        notes.append("agent requested source read")
    if collector == "aggregate_evidence" and signals.intent in {"count", "list", "summary"}:
        score += 22.0
        notes.append("aggregate gate")
    if collector == "source_grep":
        if covered_focus:
            score += 4.0
        else:
            score -= 24.0
            notes.append("rough grep without focus")
    if collector == "list_candidate_files" and len(hit.text.strip()) < 80:
        score -= 12.0
        notes.append("candidate only")
    if "source_newer_than_index" in hit.tags:
        score += 10.0
        notes.append("live newer source")
    return max(0.0, min(100.0, score)), "; ".join(notes[:6])


def with_collector_score(hit: SearchHit, collector: str, scored: tuple[float, str]) -> SearchHit:
    score, notes = scored
    return SearchHit(
        chunk_id=hit.chunk_id,
        source_path=hit.source_path,
        normalized_path=hit.normalized_path,
        span=hit.span,
        text=hit.text,
        summary=hit.summary,
        tags=hit.tags,
        evidence_type=hit.evidence_type,
        score=hit.score,
        reason=hit.reason,
        collector=collector,
        collector_score=score,
        collector_notes=notes,
    )


def gate_query_hits_by_file(
    hits: list[SearchHit],
    *,
    query: str,
    signals: CollectorScoringSignals,
    predicates: CollectorScoringPredicates,
) -> tuple[list[SearchHit], dict[str, Any]]:
    grouped: dict[str, list[SearchHit]] = {}
    for hit in hits:
        if not hit.source_path:
            continue
        grouped.setdefault(hit.source_path, []).append(hit)
    threshold = file_candidate_threshold(signals)
    accepted_hits: list[SearchHit] = []
    searched_files: list[dict[str, Any]] = []
    accepted_files: list[dict[str, Any]] = []
    rejected_files: list[dict[str, Any]] = []
    for source_path, source_hits in grouped.items():
        confidence, reason = file_candidate_confidence(
            source_path,
            source_hits,
            signals=signals,
            predicates=predicates,
        )
        best_hit = max(source_hits, key=lambda item: item.score)
        record = {
            "source_path": source_path,
            "normalized_path": best_hit.normalized_path,
            "evidence_type": best_hit.evidence_type,
            "summary": best_hit.summary,
            "confidence": round(confidence, 1),
            "threshold": threshold,
            "query": query,
            "reason": reason,
            "hit_count": len(source_hits),
        }
        searched_files.append(record)
        if confidence >= threshold:
            accepted_files.append(record)
            accepted_hits.extend(
                with_collector_score(
                    hit,
                    "retrieve",
                    (
                        max(float(hit.collector_score or 0.0), confidence),
                        _append_note(hit.collector_notes, f"file gate {confidence:.0f}: {reason}"),
                    ),
                )
                for hit in source_hits
            )
        else:
            rejected_files.append(record)
    searched_files.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    accepted_files.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    rejected_files.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    return accepted_hits, {
        "threshold": threshold,
        "searched_files": searched_files[:30],
        "accepted_files": accepted_files[:30],
        "rejected_files": rejected_files[:30],
    }


def file_candidate_threshold(signals: CollectorScoringSignals) -> int:
    if signals.wants_code or signals.wants_reference:
        return 36
    if signals.asks_concrete_value:
        return 58
    if signals.needs_cross_file_coverage or signals.intent in {"summary", "count", "list"}:
        return 42
    if signals.comparison_required:
        return 44
    return 48


def file_candidate_confidence(
    source_path: str,
    hits: list[SearchHit],
    *,
    signals: CollectorScoringSignals,
    predicates: CollectorScoringPredicates,
) -> tuple[float, str]:
    focus_terms = signals.focus_terms
    query_terms = signals.query_terms
    haystack = " ".join(
        [
            source_path,
            *[hit.normalized_path for hit in hits[:6]],
            *[hit.summary for hit in hits[:6]],
            *[hit.text[:1800] for hit in hits[:4]],
            *[" ".join(hit.tags) for hit in hits[:4]],
        ]
    )
    focus_hits = [term for term in focus_terms if predicates.term_in_text(term, haystack)]
    focus_ratio = len(focus_hits) / max(len(focus_terms), 1) if focus_terms else 1.0
    query_hits = [term for term in query_terms[:10] if predicates.term_in_text(term, haystack)]
    query_ratio = len(query_hits) / max(min(len(query_terms), 10), 1) if query_terms else 0.0
    relevance = predicates.fuzzy_relevance(focus_terms or signals.question_terms, haystack)
    query_relevance = predicates.fuzzy_relevance(query_terms, haystack)
    best_collector = max((float(hit.collector_score or 0.0) for hit in hits), default=0.0)
    confidence = (
        best_collector * 0.4
        + min(relevance, 55.0) * 0.55
        + min(query_relevance, 55.0) * 0.85
        + focus_ratio * 18.0
        + query_ratio * 18.0
    )
    reasons = [
        f"focus {len(focus_hits)}/{len(focus_terms)}",
        f"query {len(query_hits)}/{min(len(query_terms), 10)}",
        f"collector {best_collector:.0f}",
        f"hits {len(hits)}",
    ]
    if predicates.path_mentioned(source_path):
        confidence += 32
        reasons.append("explicit path")
    has_authoritative = any(hit.evidence_type in {"runtime_code", "test", "config", "memory"} for hit in hits)
    if has_authoritative:
        confidence += 14
        reasons.append("authoritative type")
    if signals.wants_code or signals.wants_reference:
        if any(hit.evidence_type == "runtime_code" for hit in hits):
            confidence += 34
            reasons.append("runtime code for code question")
        elif any(hit.evidence_type == "doc" for hit in hits):
            confidence -= 14
            reasons.append("doc weaker for code question")
    if len(hits) >= 2:
        confidence += min(10, len(hits) * 2)
        reasons.append("multiple chunks")
    if signals.asks_concrete_value:
        if any(predicates.hit_has_concrete_value(hit) for hit in hits):
            confidence += 18
            reasons.append("contains concrete value")
        else:
            confidence -= 30
            reasons.append("missing concrete value")
    return max(0.0, min(100.0, confidence)), "; ".join(reasons[:8])


def _append_note(notes: str, extra: str) -> str:
    if not notes:
        return extra
    return f"{notes}; {extra}"


__all__ = [
    "CollectorScoringPredicates",
    "CollectorScoringSignals",
    "collector_score_hit",
    "file_candidate_confidence",
    "file_candidate_threshold",
    "gate_query_hits_by_file",
    "score_collected_hits",
    "with_collector_score",
]
