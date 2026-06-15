from __future__ import annotations

from search_agent.agent_core.coverage_gate import CoverageSignals, FocusQuality, decide_coverage, desired_coverage_source_count


def test_coverage_gate_does_not_continue_after_repeated_missing_concrete_value_without_hits() -> None:
    result = decide_coverage(
        CoverageSignals(
            has_ranked_hits=False,
            requested_limit=8,
            selected_sources=[],
            available_sources=["a.md", "b.md"],
            high_value_sources=["a.md"],
            concrete_sources=[],
            concrete_required=True,
            needs_cross_file_coverage=False,
            comparison_required=False,
            evidence_goal="find color value",
        )
    )

    assert result["sufficient"] is False
    assert result["should_continue"] is False
    assert result["reason"] == "missing_concrete_value"
    assert result["stopped_reason"] == "supplement_request_repeated"


def test_coverage_gate_requires_stop_condition_before_direct_answer() -> None:
    result = decide_coverage(
        CoverageSignals(
            has_ranked_hits=True,
            requested_limit=5,
            selected_sources=["overview.md"],
            available_sources=["overview.md", "impl.md"],
            high_value_sources=[],
            concrete_sources=[],
            concrete_required=False,
            needs_cross_file_coverage=False,
            comparison_required=False,
            stop_when="NeedleToken",
            stop_condition_met=False,
            focus_quality=FocusQuality(True, "focus_terms_covered", ["NeedleToken"], []),
        )
    )

    assert result["sufficient"] is False
    assert result["should_continue"] is True
    assert result["reason"] == "stop_condition_not_met"
    assert result["missing_sources"] == ["overview.md", "impl.md"]


def test_coverage_gate_uses_source_coverage_for_cross_file_questions() -> None:
    result = decide_coverage(
        CoverageSignals(
            has_ranked_hits=True,
            requested_limit=4,
            selected_sources=["week1.md", "week2.md"],
            available_sources=["week1.md", "week2.md", "week3.md"],
            high_value_sources=[],
            concrete_sources=[],
            concrete_required=False,
            needs_cross_file_coverage=True,
            comparison_required=False,
        )
    )

    assert result["sufficient"] is False
    assert result["should_continue"] is True
    assert result["reason"] == "cross_file_source_coverage"
    assert result["desired_source_count"] == 3
    assert result["missing_sources"] == ["week3.md"]


def test_coverage_gate_allows_simple_direct_answer_with_ranked_evidence() -> None:
    result = decide_coverage(
        CoverageSignals(
            has_ranked_hits=True,
            requested_limit=5,
            selected_sources=["driver.py"],
            available_sources=["driver.py"],
            high_value_sources=[],
            concrete_sources=[],
            concrete_required=False,
            needs_cross_file_coverage=False,
            comparison_required=False,
            focus_quality=FocusQuality(True, "focus_terms_covered", ["driver"], ["driver"]),
        )
    )

    assert result["sufficient"] is True
    assert result["should_continue"] is False
    assert result["reason"] == "direct_answer_has_ranked_evidence"
    assert result["focus_terms"] == ["driver"]


def test_desired_coverage_source_count_scales_for_large_candidate_sets() -> None:
    assert desired_coverage_source_count([str(index) for index in range(4)]) == 4
    assert desired_coverage_source_count([str(index) for index in range(20)]) == 15
    assert desired_coverage_source_count([str(index) for index in range(100)]) == 24
