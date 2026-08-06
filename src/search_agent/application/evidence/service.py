"""Prepare a compact, diverse, citation-ready evidence set."""

from __future__ import annotations

from search_agent.domain import Evidence, QueryIntent, stable_id

from .commands import PrepareEvidence
from .reranking import EvidenceReranker
from .results import (
    EvidenceDiagnostics,
    EvidenceReadiness,
    PreparedEvidence,
)
from .selection import EvidenceSelector
from .similarity import matched_query_terms


class EvidenceService:
    def __init__(self, reranker: EvidenceReranker, selector: EvidenceSelector) -> None:
        self._reranker = reranker
        self._selector = selector

    async def prepare(self, command: PrepareEvidence) -> PreparedEvidence:
        reranked = await self._reranker.rerank(
            command.query.text, command.candidates, command.rerank
        )
        selection = self._selector.select(reranked.candidates, command.limit)
        evidence = tuple(
            Evidence(
                evidence_id=stable_id(
                    "evidence",
                    command.snapshot_id,
                    command.query.query_id,
                    item.fused.view.node_id,
                ),
                view=item.fused.view,
                score=item.relevance,
                routes=item.fused.routes,
                matched_terms=matched_query_terms(command.query.text, item.fused.view.text),
            )
            for item in selection.selected
        )
        source_ids = {
            item.view.locator.source_id
            for item in evidence
            if item.view.locator.source_id != "memory"
        }
        required_sources = 2 if command.query.intent is QueryIntent.COMPARE else 1
        enough_evidence = len(evidence) >= self._selector.policy.minimum_evidence
        readiness = (
            EvidenceReadiness.READY
            if enough_evidence and len(source_ids) >= required_sources
            else EvidenceReadiness.INSUFFICIENT
        )
        return PreparedEvidence(
            readiness=readiness,
            evidence=evidence,
            diagnostics=EvidenceDiagnostics(
                input_count=len(command.candidates),
                below_threshold=selection.below_threshold,
                exact_duplicates=selection.exact_duplicates,
                near_duplicates=selection.near_duplicates,
                source_limited=selection.source_limited,
                reranked=reranked.used,
                rerank_error=reranked.error,
            ),
            distinct_source_count=len(source_ids),
        )

