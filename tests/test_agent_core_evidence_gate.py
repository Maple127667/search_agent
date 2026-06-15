from __future__ import annotations

from search_agent.agent_core.evidence_gate import EvidenceGateSignals, decide_evidence_gate, evidence_gate_threshold


def test_evidence_gate_filters_low_relevance_weak_collector() -> None:
    decision = decide_evidence_gate(
        EvidenceGateSignals(
            focus_term_count=3,
            focus_hit_count=0,
            relevance=2,
            collector_score=10,
        ),
        threshold=48,
    )

    assert decision["keep"] is False
    assert decision["confidence"] < decision["threshold"]
    assert "below gate threshold" in str(decision["reason"])


def test_evidence_gate_keeps_explicit_path_with_reasonable_collector_score() -> None:
    decision = decide_evidence_gate(
        EvidenceGateSignals(
            focus_term_count=3,
            focus_hit_count=1,
            relevance=4,
            collector_score=36,
            strong_path=True,
        ),
        threshold=58,
    )

    assert decision["keep"] is True
    assert "explicit path/mentioned file" in str(decision["reason"])


def test_evidence_gate_penalizes_missing_concrete_value() -> None:
    without_value = decide_evidence_gate(
        EvidenceGateSignals(
            focus_term_count=2,
            focus_hit_count=2,
            relevance=30,
            collector_score=45,
            concrete_required=True,
            has_concrete_value=False,
        ),
        threshold=58,
    )
    with_value = decide_evidence_gate(
        EvidenceGateSignals(
            focus_term_count=2,
            focus_hit_count=2,
            relevance=30,
            collector_score=45,
            concrete_required=True,
            has_concrete_value=True,
        ),
        threshold=58,
    )

    assert without_value["keep"] is False
    assert with_value["keep"] is True
    assert without_value["confidence"] < with_value["confidence"]


def test_evidence_gate_thresholds_reflect_question_shape() -> None:
    assert evidence_gate_threshold(
        has_focus_terms=False,
        concrete_required=False,
        needs_cross_file_coverage=False,
        comparison_required=False,
        intent="qa",
    ) == 30
    assert evidence_gate_threshold(
        has_focus_terms=True,
        concrete_required=True,
        needs_cross_file_coverage=False,
        comparison_required=False,
        intent="qa",
    ) == 58
    assert evidence_gate_threshold(
        has_focus_terms=True,
        concrete_required=False,
        needs_cross_file_coverage=True,
        comparison_required=False,
        intent="summary",
    ) == 42
