import asyncio

from search_agent.application.answering import AnswerStatus
from search_agent.application.evaluation import (
    EvaluationCase,
    EvaluationObservation,
    EvaluationRunner,
    EvaluationSuite,
    MetricCalculator,
    ReportBuilder,
    RunnerPolicy,
)
from search_agent.domain import Query


class StepTimer:
    def __init__(self) -> None:
        self.value = 0.0

    def monotonic(self) -> float:
        self.value += 0.01
        return self.value


class TargetStub:
    name = "target"

    def __init__(self, fail_case: str | None = None) -> None:
        self.fail_case = fail_case

    async def run(self, case: EvaluationCase) -> EvaluationObservation:
        if case.case_id == self.fail_case:
            raise RuntimeError("target failed")
        return EvaluationObservation(
            case.relevant_node_ids,
            case.relevant_node_ids,
            "expected",
            AnswerStatus.ANSWERED,
            1.0,
        )


def test_runner_repeats_cases_and_isolates_target_failures() -> None:
    suite = EvaluationSuite(
        "suite",
        (
            EvaluationCase("ok", Query("q1", "ok"), ("a",), ("expected",)),
            EvaluationCase("bad", Query("q2", "bad"), ("b",), ("expected",)),
        ),
    )
    runner = EvaluationRunner(
        StepTimer(),
        MetricCalculator(),
        ReportBuilder(),
        RunnerPolicy(concurrency=2, repetitions=2),
    )

    report = asyncio.run(runner.run(suite, TargetStub(fail_case="bad")))

    assert len(report.scores) == 4
    assert report.metric("error_rate") == 0.5
    assert sum(score.error is not None for score in report.scores) == 2

