"""Adapt the real query workflow to the reproducible evaluation contract."""

from __future__ import annotations

from typing import Protocol

from search_agent.application.querying import AskQuery, QueryResult

from .cases import EvaluationCase
from .observations import EvaluationObservation


class QueryUseCase(Protocol):
    async def ask(self, command: AskQuery) -> QueryResult: ...


class QueryWorkflowTarget:
    def __init__(self, name: str, workflow: QueryUseCase) -> None:
        normalized = name.strip()
        if not normalized:
            raise ValueError("evaluation target name must not be blank")
        self._name = normalized
        self._workflow = workflow

    @property
    def name(self) -> str:
        return self._name

    async def run(self, case: EvaluationCase) -> EvaluationObservation:
        result = await self._workflow.ask(AskQuery(case.query))
        evidence_nodes = {
            evidence.evidence_id: evidence.view.node_id
            for evidence in result.prepared.evidence
        }
        cited_evidence_ids = (
            tuple(
                citation.evidence_id
                for claim in result.answer.draft.claims
                for citation in claim.citations
            )
            if result.answer.draft is not None
            else ()
        )
        cited_node_ids = tuple(
            dict.fromkeys(
                evidence_nodes[evidence_id]
                for evidence_id in cited_evidence_ids
                if evidence_id in evidence_nodes
            )
        )
        return EvaluationObservation(
            retrieved_node_ids=tuple(
                candidate.view.node_id for candidate in result.retrieval.candidates
            ),
            cited_node_ids=cited_node_ids,
            answer_text=result.answer.text,
            answer_status=result.answer.status,
            citation_coverage=result.answer.gate.coverage,
            input_tokens=result.answer.usage.input_tokens,
            output_tokens=result.answer.usage.output_tokens,
            latency_ms=result.timing.total_ms,
            component_ms=(
                ("retrieval", result.timing.retrieval_ms),
                ("evidence", result.timing.evidence_ms),
                ("answering", result.timing.answering_ms),
            ),
        )
