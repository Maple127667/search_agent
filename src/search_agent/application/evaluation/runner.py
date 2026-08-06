"""Bounded-concurrency evaluation execution with failure isolation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Protocol

from search_agent.application.answering import AnswerStatus
from search_agent.ports import TimerPort

from .cases import EvaluationCase, EvaluationSuite
from .metrics import CaseScore, MetricCalculator
from .observations import EvaluationObservation
from .reporting import EvaluationReport, ReportBuilder


class EvaluationTarget(Protocol):
    @property
    def name(self) -> str: ...

    async def run(self, case: EvaluationCase) -> EvaluationObservation: ...


@dataclass(frozen=True, slots=True)
class RunnerPolicy:
    concurrency: int = 4
    repetitions: int = 1

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be positive")
        if self.repetitions < 1:
            raise ValueError("repetitions must be positive")


class EvaluationRunner:
    def __init__(
        self,
        timer: TimerPort,
        metrics: MetricCalculator,
        reports: ReportBuilder,
        policy: RunnerPolicy | None = None,
    ) -> None:
        self._timer = timer
        self._metrics = metrics
        self._reports = reports
        self._policy = policy or RunnerPolicy()

    async def run(
        self, suite: EvaluationSuite, target: EvaluationTarget
    ) -> EvaluationReport:
        semaphore = asyncio.Semaphore(self._policy.concurrency)

        async def execute(case: EvaluationCase, run_index: int) -> CaseScore:
            async with semaphore:
                started = self._timer.monotonic()
                try:
                    observation = await target.run(case)
                    elapsed = self._elapsed_ms(started)
                    observation = replace(observation, latency_ms=elapsed)
                except Exception as error:
                    observation = EvaluationObservation(
                        (),
                        (),
                        "",
                        AnswerStatus.REFUSED,
                        0.0,
                        latency_ms=self._elapsed_ms(started),
                        error=str(error),
                    )
                return self._metrics.score(case, observation, run_index)

        jobs = (
            execute(case, run_index)
            for run_index in range(self._policy.repetitions)
            for case in suite.cases
        )
        scores = tuple(await asyncio.gather(*jobs))
        return self._reports.build(suite.suite_id, target.name, scores)

    def _elapsed_ms(self, started: float) -> float:
        return max(0.0, (self._timer.monotonic() - started) * 1_000)

