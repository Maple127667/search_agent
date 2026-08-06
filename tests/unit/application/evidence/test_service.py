import asyncio

from search_agent.application.evidence import (
    EvidenceReadiness,
    EvidenceReranker,
    EvidenceSelector,
    EvidenceService,
    PrepareEvidence,
)
from search_agent.domain import Query, QueryIntent

from .fakes import RerankerStub, fused


def test_service_uses_reranker_and_preserves_exact_source_locator() -> None:
    first = fused("a", "Snapshot validation is required.", 0.7, "source-a")
    second = fused("b", "Recovery has three stages.", 0.8, "source-b")
    service = EvidenceService(
        EvidenceReranker(RerankerStub(order=("a", "b"))), EvidenceSelector()
    )

    result = asyncio.run(
        service.prepare(
            PrepareEvidence(Query("q1", "snapshot validation"), "snapshot-1", (first, second))
        )
    )

    assert result.readiness is EvidenceReadiness.READY
    assert result.diagnostics.reranked is True
    assert result.evidence[0].view.locator.uri == "file:///source-a.txt"
    assert result.evidence[0].matched_terms == ("snapshot", "validation")


def test_reranker_failure_falls_back_to_retrieval_scores() -> None:
    service = EvidenceService(
        EvidenceReranker(RerankerStub(error=RuntimeError("offline"))), EvidenceSelector()
    )
    candidates = (
        fused("first", "first evidence", 0.9, "a"),
        fused("second", "second evidence", 0.5, "b"),
    )

    result = asyncio.run(
        service.prepare(PrepareEvidence(Query("q1", "evidence"), "snapshot-1", candidates))
    )

    assert [item.view.node_id for item in result.evidence] == ["first", "second"]
    assert result.diagnostics.reranked is False
    assert result.diagnostics.rerank_error == "offline"


def test_compare_requires_evidence_from_two_distinct_sources() -> None:
    service = EvidenceService(EvidenceReranker(None), EvidenceSelector())
    command = PrepareEvidence(
        Query("q1", "compare", intent=QueryIntent.COMPARE),
        "snapshot-1",
        (fused("one", "single source", 0.9, "source-a"),),
    )

    result = asyncio.run(service.prepare(command))

    assert result.readiness is EvidenceReadiness.INSUFFICIENT
    assert result.distinct_source_count == 1

