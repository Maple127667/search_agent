from datetime import UTC, datetime

import pytest

from search_agent.domain import (
    Candidate,
    Evidence,
    EvidenceView,
    Locator,
    Query,
    QueryFilter,
    RetrievalPlan,
    RetrievalRoute,
)


def make_view() -> EvidenceView:
    return EvidenceView(
        node_id="node-1",
        text="Use a verified snapshot.",
        locator=Locator("source-1", "revision-1", "file:///guide.md", line_start=4),
    )


def test_query_filter_deduplicates_values_and_validates_dates() -> None:
    query_filter = QueryFilter(source_ids=("a", "a", "b"), tags=("ops", "ops"))
    assert query_filter.source_ids == ("a", "b")
    assert query_filter.tags == ("ops",)

    after = datetime(2026, 2, 1, tzinfo=UTC)
    before = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="must not precede"):
        QueryFilter(modified_after=after, modified_before=before)


def test_query_rejects_blank_conversation_turn() -> None:
    with pytest.raises(ValueError, match="conversation turn"):
        Query(query_id="query-1", text="How?", conversation_turns=("",))


def test_plan_deduplicates_routes_and_checks_budget() -> None:
    plan = RetrievalPlan(
        routes=(RetrievalRoute.LEXICAL, RetrievalRoute.LEXICAL, RetrievalRoute.SEMANTIC),
        per_route_limit=5,
        final_limit=8,
    )
    assert plan.routes == (RetrievalRoute.LEXICAL, RetrievalRoute.SEMANTIC)

    with pytest.raises(ValueError, match="candidate budget"):
        RetrievalPlan(routes=(RetrievalRoute.LEXICAL,), per_route_limit=2, final_limit=3)


def test_candidate_and_evidence_scores_are_bounded() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        Candidate(make_view(), RetrievalRoute.LEXICAL, rank=1, raw_score=4.2, normalized_score=1.1)

    evidence = Evidence(
        evidence_id="evidence-1",
        view=make_view(),
        score=0.9,
        routes=(RetrievalRoute.LEXICAL, RetrievalRoute.LEXICAL),
        matched_terms=("snapshot", "snapshot"),
    )
    assert evidence.routes == (RetrievalRoute.LEXICAL,)
    assert evidence.matched_terms == ("snapshot",)
