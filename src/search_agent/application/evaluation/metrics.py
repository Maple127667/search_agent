"""Per-case retrieval, grounded-answer, and latency metrics."""

from __future__ import annotations

from dataclasses import dataclass
from math import log2

from search_agent.application.answering import AnswerStatus

from .cases import EvaluationCase
from .observations import EvaluationObservation


@dataclass(frozen=True, slots=True)
class CaseScore:
    case_id: str
    run_index: int
    hit: float
    recall: float
    reciprocal_rank: float
    ndcg: float
    answer_term_recall: float
    citation_precision: float
    citation_recall: float
    citation_coverage: float
    decision_correct: float
    within_latency_budget: float
    latency_ms: float
    total_tokens: int
    error: str | None = None


class MetricCalculator:
    def score(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation,
        run_index: int = 0,
    ) -> CaseScore:
        if observation.error is not None:
            return CaseScore(
                case.case_id,
                run_index,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                float(observation.latency_ms <= case.latency_budget_ms),
                observation.latency_ms,
                observation.input_tokens + observation.output_tokens,
                observation.error,
            )
        relevant = set(case.relevant_node_ids)
        ranked = tuple(dict.fromkeys(observation.retrieved_node_ids))
        retrieved_relevant = relevant.intersection(ranked)
        hit = float(bool(retrieved_relevant))
        recall = len(retrieved_relevant) / len(relevant) if relevant else float(not ranked)
        reciprocal_rank = next(
            (1.0 / rank for rank, node_id in enumerate(ranked, start=1) if node_id in relevant),
            0.0,
        )
        gains = [1.0 if node_id in relevant else 0.0 for node_id in ranked]
        dcg = sum(gain / log2(rank + 1) for rank, gain in enumerate(gains, start=1))
        ideal_hits = min(len(relevant), len(ranked))
        idcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg = dcg / idcg if idcg else float(not relevant and not ranked)

        expected_terms = {term.casefold() for term in case.expected_answer_terms}
        answer = observation.answer_text.casefold()
        term_recall = (
            sum(term in answer for term in expected_terms) / len(expected_terms)
            if expected_terms
            else 1.0
        )
        cited = set(observation.cited_node_ids)
        correct_citations = cited & relevant
        citation_precision = len(correct_citations) / len(cited) if cited else float(not relevant)
        citation_recall = (
            len(correct_citations) / len(relevant) if relevant else float(not cited)
        )
        answered = observation.answer_status is AnswerStatus.ANSWERED
        decision_correct = float(answered == case.should_answer)
        return CaseScore(
            case_id=case.case_id,
            run_index=run_index,
            hit=hit,
            recall=recall,
            reciprocal_rank=reciprocal_rank,
            ndcg=ndcg,
            answer_term_recall=term_recall,
            citation_precision=citation_precision,
            citation_recall=citation_recall,
            citation_coverage=observation.citation_coverage,
            decision_correct=decision_correct,
            within_latency_budget=float(observation.latency_ms <= case.latency_budget_ms),
            latency_ms=observation.latency_ms,
            total_tokens=observation.input_tokens + observation.output_tokens,
        )

