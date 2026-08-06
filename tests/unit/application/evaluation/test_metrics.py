from search_agent.application.answering import AnswerStatus
from search_agent.application.evaluation import (
    EvaluationCase,
    EvaluationObservation,
    MetricCalculator,
)
from search_agent.domain import Query


def test_metrics_score_known_ranked_and_citation_result() -> None:
    case = EvaluationCase(
        "case-1",
        Query("q1", "recovery"),
        ("relevant-a", "relevant-b"),
        ("verified snapshot",),
    )
    observation = EvaluationObservation(
        ("noise", "relevant-a", "relevant-b"),
        ("relevant-a", "noise"),
        "Use a verified snapshot.",
        AnswerStatus.ANSWERED,
        citation_coverage=1.0,
        latency_ms=100.0,
    )

    score = MetricCalculator().score(case, observation)

    assert score.hit == 1.0
    assert score.recall == 1.0
    assert score.reciprocal_rank == 0.5
    assert score.ndcg < 1.0
    assert score.answer_term_recall == 1.0
    assert score.citation_precision == 0.5
    assert score.citation_recall == 0.5


def test_error_observation_scores_zero_quality_without_hiding_latency() -> None:
    case = EvaluationCase("case-1", Query("q1", "x"), ("a",))
    observation = EvaluationObservation(
        (), (), "", AnswerStatus.REFUSED, 0.0, latency_ms=500.0, error="offline"
    )

    score = MetricCalculator().score(case, observation)

    assert score.recall == 0.0
    assert score.decision_correct == 0.0
    assert score.latency_ms == 500.0
    assert score.error == "offline"
