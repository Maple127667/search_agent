from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..retrieval import SearchHit
from .line_range import strict_span_start_line as _span_start_line


FuzzyRelevanceFn = Callable[[list[str], str], float]
HitPredicateFn = Callable[[SearchHit], bool]
GateDecisionFn = Callable[[SearchHit], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class EvidenceRankingPredicates:
    covers_focus: HitPredicateFn
    fuzzy_relevance: FuzzyRelevanceFn
    hit_has_concrete_value: HitPredicateFn
    hit_has_reference_line: HitPredicateFn
    gate_decision: GateDecisionFn


@dataclass(frozen=True, slots=True)
class EvidenceRankingOptions:
    needs_cross_file_coverage: bool = False
    comparison_required: bool = False
    wants_code: bool = False
    wants_reference: bool = False
    asks_concrete_value: bool = False
    asks_structured_inspect: bool = False


def rank_evidence(
    question: str,
    hits: list[SearchHit],
    analysis: dict[str, Any],
    *,
    terms: list[str],
    limit: int,
    options: EvidenceRankingOptions,
    predicates: EvidenceRankingPredicates,
    candidate_sources: list[str] | None = None,
) -> tuple[list[SearchHit], dict[str, Any]]:
    normalized_question = question.replace("\\", "/").casefold()
    live_newer_sources = {
        hit.source_path
        for hit in hits
        if "source_newer_than_index" in hit.tags and str(hit.normalized_path).startswith("source://")
    }
    priority = {
        "runtime_code": 60,
        "test": 55,
        "config": 50,
        "memory": 45,
        "doc": 30,
        "media": 25,
        "data": 25,
        "generic": 10,
        "": 0,
    }
    ranked_candidates: list[SearchHit] = []
    for hit in hits:
        if hit.source_path in live_newer_sources and not str(hit.normalized_path).startswith("source://"):
            continue
        haystack = " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)])
        relevance = predicates.fuzzy_relevance(terms, haystack)
        covers_focus = predicates.covers_focus(hit)
        focus_bonus = 0
        if analysis.get("intent") not in {"count", "list"} and not options.needs_cross_file_coverage:
            if covers_focus:
                focus_bonus = 35
            elif terms:
                focus_bonus = -70
        concrete_bonus = 0
        if options.asks_concrete_value:
            if predicates.hit_has_concrete_value(hit):
                concrete_bonus = 45
            elif not covers_focus:
                concrete_bonus = -90
        evidence_bonus = priority.get(hit.evidence_type, 0)
        code_bonus = 0
        if options.wants_code:
            if hit.evidence_type == "runtime_code":
                code_bonus = 190
            elif hit.evidence_type == "test":
                code_bonus = 70
            elif hit.evidence_type == "doc":
                code_bonus = -80
        reference_bonus = 0
        if options.wants_reference:
            if predicates.hit_has_reference_line(hit):
                reference_bonus = 110 if hit.evidence_type in {"runtime_code", "test"} else 55
            elif hit.evidence_type == "runtime_code":
                reference_bonus = -35
        path_bonus = 8 if any(term and term.casefold() in hit.source_path.casefold() for term in terms) else 0
        mentioned_bonus = 120 if _path_mentioned(normalized_question, hit.source_path) else 80 if "mentioned_file" in hit.reason or "mentioned_source_file" in hit.reason else 0
        inventory_bonus = 260 if analysis.get("intent") == "list" and hit.reason == "file_inventory" else 0
        if analysis.get("intent") == "list" and hit.reason == "symbol_inventory":
            inventory_bonus = max(inventory_bonus, 110)
        if analysis.get("intent") == "count" and "aggregate" in hit.reason:
            inventory_bonus = max(inventory_bonus, 180)
        if hit.reason == "line_range":
            inventory_bonus = max(inventory_bonus, 160)
        if hit.reason in {"context_citation", "context_text"} and len(terms) <= 3:
            inventory_bonus = max(inventory_bonus, 90)
        if "inspect_candidate_files" in hit.reason and options.asks_structured_inspect:
            inventory_bonus = max(inventory_bonus, 140)
        if options.needs_cross_file_coverage and hit.reason in {"candidate_file", "inspect_candidate_files"}:
            inventory_bonus = max(inventory_bonus, 120 if hit.reason == "inspect_candidate_files" else 90)
        if "inspect_candidate_files" in hit.reason:
            inventory_bonus = max(inventory_bonus, 80)
        if analysis.get("intent") == "count" and "inspect_candidate_files" in hit.reason:
            inventory_bonus -= 120
        source_grep_bonus = 120 if "source_grep" in hit.reason and "source_newer_than_index" in hit.tags else 0
        if "source_grep" in hit.reason and not covers_focus:
            source_grep_bonus -= 90
        source_mentioned_bonus = 140 if "mentioned_source_file" in hit.reason and "source_newer_than_index" in hit.tags else 0
        collector_quality = float(getattr(hit, "collector_score", 0.0) or 0.0)
        ranked_candidates.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                source_path=hit.source_path,
                normalized_path=hit.normalized_path,
                span=hit.span,
                text=hit.text,
                summary=hit.summary,
                tags=hit.tags,
                evidence_type=hit.evidence_type,
                score=hit.score
                + evidence_bonus
                + code_bonus
                + reference_bonus
                + relevance
                + focus_bonus
                + concrete_bonus
                + path_bonus
                + mentioned_bonus
                + inventory_bonus
                + source_grep_bonus
                + source_mentioned_bonus
                + collector_quality,
                reason=f"{hit.reason}+rank_evidence",
                collector=hit.collector,
                collector_score=hit.collector_score,
                collector_notes=hit.collector_notes,
            )
        )
    gated, filtered = gate_ranked_evidence(ranked_candidates, predicates.gate_decision)
    ranked_all = sorted(gated, key=lambda item: item.score, reverse=True)
    selected_limit = adaptive_evidence_limit(
        analysis,
        ranked_all,
        requested_limit=limit,
        candidate_sources=candidate_sources,
        needs_cross_file_coverage=options.needs_cross_file_coverage,
        comparison_required=options.comparison_required,
    )
    if options.needs_cross_file_coverage:
        ranked = diverse_source_hits(ranked_all, limit=selected_limit, per_source_cap=2)
        policy_mode = "cross_file_coverage"
    elif options.comparison_required:
        ranked = diverse_comparison_hits(ranked_all, limit=selected_limit)
        policy_mode = "comparison_diversity"
    else:
        needs_direct_diversity = bool(str(analysis.get("stop_when") or "")) or any(
            "agent requested search" in hit.collector_notes for hit in ranked_all
        )
        ranked = (
            diverse_source_hits(ranked_all, limit=selected_limit, per_source_cap=4)
            if needs_direct_diversity
            else cap_low_value_duplicates(ranked_all, limit=selected_limit)
        )
        policy_mode = "direct_relevance_with_source_diversity" if needs_direct_diversity else "direct_relevance"
    available_sources = sorted({hit.source_path for hit in ranked_all if hit.source_path})
    selected_sources = sorted({hit.source_path for hit in ranked if hit.source_path})
    return ranked, {
        "policy": "自适应证据预算：简单问题优先直接相关证据，多文件/综合问题优先 source 覆盖，冲突/对比问题优先多方证据。",
        "policy_mode": policy_mode,
        "requested_limit": limit,
        "selected_limit": selected_limit,
        "available_source_count": len(available_sources),
        "selected_source_count": len(selected_sources),
        "selected_sources": selected_sources[:20],
        "filtered_count": len(filtered),
        "filtered": filtered[:20],
        "ranked": [
            {
                "chunk_id": hit.chunk_id,
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "score": hit.score,
                "reason": hit.reason,
                "collector": hit.collector,
                "collector_score": hit.collector_score,
                "collector_notes": hit.collector_notes,
            }
            for hit in ranked[: min(selected_limit, 20)]
        ],
    }


def gate_ranked_evidence(
    hits: list[SearchHit],
    gate_decision: GateDecisionFn,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    gated: list[SearchHit] = []
    filtered: list[dict[str, Any]] = []
    for hit in hits:
        decision = gate_decision(hit)
        if decision["keep"]:
            gated.append(
                SearchHit(
                    chunk_id=hit.chunk_id,
                    source_path=hit.source_path,
                    normalized_path=hit.normalized_path,
                    span=hit.span,
                    text=hit.text,
                    summary=hit.summary,
                    tags=[*hit.tags, f"gate:{int(decision['confidence'])}"],
                    evidence_type=hit.evidence_type,
                    score=hit.score + float(decision["confidence"]) * 0.25,
                    reason=f"{hit.reason}+evidence_gate",
                    collector=hit.collector,
                    collector_score=hit.collector_score,
                    collector_notes=_append_note(hit.collector_notes, f"gate {int(decision['confidence'])}: {decision['reason']}"),
                )
            )
        else:
            filtered.append(
                {
                    "chunk_id": hit.chunk_id,
                    "source_path": hit.source_path,
                    "span": hit.span,
                    "evidence_type": hit.evidence_type,
                    "confidence": round(float(decision["confidence"]), 1),
                    "threshold": decision["threshold"],
                    "reason": decision["reason"],
                    "collector": hit.collector,
                    "collector_score": hit.collector_score,
                    "collector_notes": hit.collector_notes,
                }
            )
    return gated, filtered


def adaptive_evidence_limit(
    analysis: dict[str, Any],
    ranked_all: list[SearchHit],
    *,
    requested_limit: int,
    candidate_sources: list[str] | None = None,
    needs_cross_file_coverage: bool = False,
    comparison_required: bool = False,
) -> int:
    base = max(1, requested_limit)
    source_count = len(set(candidate_sources or [])) or len({hit.source_path for hit in ranked_all if hit.source_path})
    if needs_cross_file_coverage:
        if source_count <= 0:
            return max(base, 8)
        return min(40, max(base, 12, min(source_count * 2, 28)))
    if comparison_required:
        return min(24, max(base, min(max(source_count, 2) * 2, 16)))
    if analysis.get("intent") in {"count", "list"}:
        return min(32, max(base, 12))
    return min(16, base)


def diverse_source_hits(hits: list[SearchHit], *, limit: int, per_source_cap: int = 2) -> list[SearchHit]:
    if limit <= 0:
        return []
    selected: list[SearchHit] = []
    selected_ids: set[str] = set()
    source_counts: dict[str, int] = {}
    for hit in hits:
        if not hit.source_path or hit.source_path in source_counts:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        source_counts[hit.source_path] = 1
        if len(selected) >= limit:
            return selected
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        count = source_counts.get(hit.source_path, 0)
        if count >= per_source_cap:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        source_counts[hit.source_path] = count + 1
        if len(selected) >= limit:
            return selected
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        if len(selected) >= limit:
            return selected
    return selected


def diverse_comparison_hits(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    if limit <= 1:
        return hits[:limit]
    selected: list[SearchHit] = []
    seen_sources: set[str] = set()
    for hit in hits:
        if hit.source_path in seen_sources:
            continue
        selected.append(hit)
        seen_sources.add(hit.source_path)
        if len(selected) >= min(limit, 4):
            break
    selected_ids = {hit.chunk_id for hit in selected}
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        if len(selected) >= limit:
            break
    return selected[:limit]


def cap_low_value_duplicates(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    selected: list[SearchHit] = []
    selected_ids: set[str] = set()
    source_counts: dict[str, int] = {}
    for hit in hits:
        count = source_counts.get(hit.source_path, 0)
        is_strong = (
            hit.evidence_type in {"runtime_code", "test", "config", "memory"}
            or "mentioned_file" in hit.reason
            or ("source_grep" in hit.reason and float(getattr(hit, "collector_score", 0.0) or 0.0) >= 70)
            or _span_start_line(hit.span) is not None
        )
        if count >= 4 and not is_strong:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        source_counts[hit.source_path] = count + 1
        if len(selected) >= limit:
            return selected
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        selected.append(hit)
        if len(selected) >= limit:
            return selected
    return selected


def _path_mentioned(normalized_question: str, source_path: str) -> bool:
    source_folded = source_path.replace("\\", "/").casefold()
    basename = Path(source_path).name.casefold()
    return (source_folded and source_folded in normalized_question) or (basename and basename in normalized_question)


def _append_note(notes: str, extra: str) -> str:
    if not notes:
        return extra
    return f"{notes}; {extra}"


__all__ = [
    "EvidenceRankingOptions",
    "EvidenceRankingPredicates",
    "adaptive_evidence_limit",
    "cap_low_value_duplicates",
    "diverse_comparison_hits",
    "diverse_source_hits",
    "gate_ranked_evidence",
    "rank_evidence",
]
