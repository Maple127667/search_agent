"""Macro reports, quality gates, and ablation deltas."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean

from .metrics import CaseScore


@dataclass(frozen=True, slots=True)
class EvaluationThresholds:
    minimum_recall: float = 0.8
    minimum_citation_precision: float = 0.95
    minimum_decision_accuracy: float = 0.95
    maximum_p95_latency_ms: float = 3_000.0
    maximum_error_rate: float = 0.01


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    suite_id: str
    target_name: str
    scores: tuple[CaseScore, ...]
    metrics: tuple[tuple[str, float], ...]
    passed: bool
    failures: tuple[str, ...]

    def metric(self, name: str) -> float:
        values = dict(self.metrics)
        if name not in values:
            raise KeyError(name)
        return values[name]


@dataclass(frozen=True, slots=True)
class ReportDelta:
    baseline: str
    candidate: str
    metrics: tuple[tuple[str, float], ...]


class ReportBuilder:
    def __init__(self, thresholds: EvaluationThresholds | None = None) -> None:
        self._thresholds = thresholds or EvaluationThresholds()

    def build(
        self, suite_id: str, target_name: str, scores: tuple[CaseScore, ...]
    ) -> EvaluationReport:
        if not scores:
            raise ValueError("cannot build an evaluation report without scores")
        latencies = sorted(score.latency_ms for score in scores)
        p50 = self._percentile(latencies, 0.50)
        p95 = self._percentile(latencies, 0.95)
        error_rate = sum(score.error is not None for score in scores) / len(scores)
        metrics = {
            "hit_rate": fmean(score.hit for score in scores),
            "recall": fmean(score.recall for score in scores),
            "mrr": fmean(score.reciprocal_rank for score in scores),
            "ndcg": fmean(score.ndcg for score in scores),
            "answer_term_recall": fmean(score.answer_term_recall for score in scores),
            "citation_precision": fmean(score.citation_precision for score in scores),
            "citation_recall": fmean(score.citation_recall for score in scores),
            "citation_coverage": fmean(score.citation_coverage for score in scores),
            "decision_accuracy": fmean(score.decision_correct for score in scores),
            "latency_budget_rate": fmean(score.within_latency_budget for score in scores),
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "mean_tokens": fmean(score.total_tokens for score in scores),
            "error_rate": error_rate,
        }
        failures: list[str] = []
        self._minimum(failures, "recall", metrics["recall"], self._thresholds.minimum_recall)
        self._minimum(
            failures,
            "citation_precision",
            metrics["citation_precision"],
            self._thresholds.minimum_citation_precision,
        )
        self._minimum(
            failures,
            "decision_accuracy",
            metrics["decision_accuracy"],
            self._thresholds.minimum_decision_accuracy,
        )
        self._maximum(
            failures,
            "p95_latency_ms",
            metrics["p95_latency_ms"],
            self._thresholds.maximum_p95_latency_ms,
        )
        self._maximum(
            failures,
            "error_rate",
            metrics["error_rate"],
            self._thresholds.maximum_error_rate,
        )
        return EvaluationReport(
            suite_id,
            target_name,
            scores,
            tuple(sorted(metrics.items())),
            not failures,
            tuple(failures),
        )

    @staticmethod
    def compare(baseline: EvaluationReport, candidate: EvaluationReport) -> ReportDelta:
        baseline_metrics = dict(baseline.metrics)
        candidate_metrics = dict(candidate.metrics)
        shared = sorted(baseline_metrics.keys() & candidate_metrics.keys())
        return ReportDelta(
            baseline.target_name,
            candidate.target_name,
            tuple((name, candidate_metrics[name] - baseline_metrics[name]) for name in shared),
        )

    @staticmethod
    def _percentile(values: list[float], quantile: float) -> float:
        index = max(0, min(len(values) - 1, round((len(values) - 1) * quantile)))
        return values[index]

    @staticmethod
    def _minimum(failures: list[str], name: str, value: float, threshold: float) -> None:
        if value < threshold:
            failures.append(f"{name}={value:.4f} is below {threshold:.4f}")

    @staticmethod
    def _maximum(failures: list[str], name: str, value: float, threshold: float) -> None:
        if value > threshold:
            failures.append(f"{name}={value:.4f} exceeds {threshold:.4f}")

