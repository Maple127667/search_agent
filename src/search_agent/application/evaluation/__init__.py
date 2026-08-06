"""Reproducible retrieval and grounded-answer evaluation."""

from .cases import EvaluationCase, EvaluationSuite
from .metrics import CaseScore, MetricCalculator
from .observations import EvaluationObservation
from .reporting import (
    EvaluationReport,
    EvaluationThresholds,
    ReportBuilder,
    ReportDelta,
)
from .runner import EvaluationRunner, EvaluationTarget, RunnerPolicy

__all__ = [
    "CaseScore",
    "EvaluationCase",
    "EvaluationObservation",
    "EvaluationReport",
    "EvaluationRunner",
    "EvaluationSuite",
    "EvaluationTarget",
    "EvaluationThresholds",
    "MetricCalculator",
    "ReportBuilder",
    "ReportDelta",
    "RunnerPolicy",
]

