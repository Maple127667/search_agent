from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvidenceGateSignals:
    focus_term_count: int
    focus_hit_count: int
    relevance: float
    collector_score: float
    strong_path: bool = False
    deep_collector: bool = False
    structured_aggregate: bool = False
    authoritative_type: bool = False
    conversation_context: bool = False
    concrete_required: bool = False
    has_concrete_value: bool = False
    aggregate_collector: bool = False
    agent_collect_evidence: bool = False
    read_source_files: bool = False
    agent_requested_search: bool = False
    has_source_path: bool = True


def evidence_gate_threshold(
    *,
    has_focus_terms: bool,
    concrete_required: bool,
    needs_cross_file_coverage: bool,
    comparison_required: bool,
    intent: str,
) -> int:
    if not has_focus_terms:
        return 30
    if concrete_required:
        return 58
    if needs_cross_file_coverage:
        return 42
    if comparison_required:
        return 44
    if str(intent or "").casefold() in {"summary", "count", "list"}:
        return 42
    return 48


def decide_evidence_gate(signals: EvidenceGateSignals, *, threshold: int) -> dict[str, object]:
    focus_ratio = signals.focus_hit_count / max(signals.focus_term_count, 1) if signals.focus_term_count else 1.0
    confidence = signals.collector_score * 0.55 + min(signals.relevance, 50.0) * 0.75 + focus_ratio * 22.0
    reasons: list[str] = [
        f"focus {signals.focus_hit_count}/{signals.focus_term_count}",
        f"collector {signals.collector_score:.0f}",
    ]

    if signals.strong_path:
        confidence += 30
        reasons.append("explicit path/mentioned file")
    if signals.deep_collector:
        confidence += 10
        reasons.append("deep collector")
    if signals.structured_aggregate:
        confidence += 18
        reasons.append("structured aggregate")
    if signals.authoritative_type:
        confidence += 8
        reasons.append("authoritative type")
    if signals.conversation_context:
        confidence += 45
        reasons.append("conversation context evidence")

    if signals.concrete_required:
        if signals.has_concrete_value:
            confidence += 18
            reasons.append("contains concrete value")
        else:
            confidence -= 34
            reasons.append("missing concrete value")

    keep = confidence >= threshold
    if signals.strong_path and signals.collector_score >= 35:
        keep = True
    if signals.aggregate_collector and signals.collector_score >= 35:
        keep = True
    if signals.agent_collect_evidence and signals.collector_score >= 60:
        keep = True
    if signals.read_source_files and signals.collector_score >= 60:
        keep = True
    if signals.agent_requested_search and signals.collector_score >= 55:
        keep = True
    if signals.conversation_context and signals.has_source_path:
        keep = True
    if not keep:
        reasons.append("below gate threshold")

    return {
        "keep": keep,
        "confidence": max(0.0, min(100.0, confidence)),
        "threshold": threshold,
        "reason": "; ".join(reasons[:8]),
    }
