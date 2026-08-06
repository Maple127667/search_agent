from dataclasses import replace

from search_agent.application.evaluation import (
    CaseScore,
    EvaluationThresholds,
    ReportBuilder,
)


def perfect_score(case_id: str, latency: float = 100.0) -> CaseScore:
    return CaseScore(
        case_id,
        0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        latency,
        20,
    )


def test_report_applies_quality_and_latency_thresholds() -> None:
    builder = ReportBuilder(EvaluationThresholds(maximum_p95_latency_ms=200.0))
    passed = builder.build("suite", "fast", (perfect_score("a"), perfect_score("b")))
    failed = builder.build(
        "suite",
        "slow",
        (perfect_score("a"), replace(perfect_score("b"), latency_ms=500.0)),
    )

    assert passed.passed is True
    assert failed.passed is False
    assert any("p95_latency_ms" in reason for reason in failed.failures)


def test_report_comparison_returns_candidate_minus_baseline() -> None:
    builder = ReportBuilder()
    baseline = builder.build("suite", "baseline", (perfect_score("a", 200.0),))
    candidate = builder.build("suite", "candidate", (perfect_score("a", 100.0),))

    delta = builder.compare(baseline, candidate)

    assert dict(delta.metrics)["p50_latency_ms"] == -100.0
    assert delta.baseline == "baseline"

