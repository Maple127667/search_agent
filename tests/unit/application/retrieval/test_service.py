import asyncio

import pytest

from search_agent.application.retrieval import (
    NoActiveSnapshotError,
    QueryRouter,
    ReciprocalRankFusion,
    RetrievalService,
    RetrievalUnavailableError,
    Retrieve,
    RouteStatus,
)
from search_agent.domain import Query, RetrievalPlan, RetrievalRoute

from .fakes import BuildBarrier, PublicationStub, RouteStub, StepTimer, candidate


def service(
    *routes: RouteStub,
    publication: PublicationStub | None = None,
    graph=None,
) -> RetrievalService:
    return RetrievalService(
        publication or PublicationStub(),
        routes,
        QueryRouter(),
        ReciprocalRankFusion(),
        StepTimer(),
        graph=graph,
    )


def test_hot_routes_execute_concurrently_and_fuse_results() -> None:
    barrier = BuildBarrier(2)
    lexical = RouteStub(
        RetrievalRoute.LEXICAL,
        (candidate("shared", RetrievalRoute.LEXICAL, 1),),
        barrier=barrier,
    )
    semantic = RouteStub(
        RetrievalRoute.SEMANTIC,
        (candidate("shared", RetrievalRoute.SEMANTIC, 1),),
        barrier=barrier,
    )
    plan = RetrievalPlan(
        (RetrievalRoute.LEXICAL, RetrievalRoute.SEMANTIC),
        per_route_limit=5,
        final_limit=3,
    )

    result = asyncio.run(service(lexical, semantic).retrieve(Retrieve(Query("q1", "x"), plan)))

    assert result.candidates[0].view.node_id == "shared"
    assert len(result.candidates[0].routes) == 2
    assert all(item.status is RouteStatus.SUCCESS for item in result.diagnostics)


def test_one_failed_route_does_not_discard_successful_evidence() -> None:
    lexical = RouteStub(
        RetrievalRoute.LEXICAL,
        (candidate("good", RetrievalRoute.LEXICAL, 1),),
    )
    semantic = RouteStub(RetrievalRoute.SEMANTIC, error=RuntimeError("model offline"))
    plan = RetrievalPlan(
        (RetrievalRoute.LEXICAL, RetrievalRoute.SEMANTIC),
        per_route_limit=5,
        final_limit=3,
    )

    result = asyncio.run(service(lexical, semantic).retrieve(Retrieve(Query("q1", "x"), plan)))

    assert result.candidates[0].view.node_id == "good"
    assert result.diagnostics[1].status is RouteStatus.ERROR


def test_all_failed_routes_raise_unavailable() -> None:
    failed = RouteStub(RetrievalRoute.LEXICAL, error=RuntimeError("offline"))
    plan = RetrievalPlan((RetrievalRoute.LEXICAL,), per_route_limit=2, final_limit=1)

    with pytest.raises(RetrievalUnavailableError):
        asyncio.run(service(failed).retrieve(Retrieve(Query("q1", "x"), plan)))


def test_missing_active_snapshot_fails_before_recall() -> None:
    retrieval = service(publication=PublicationStub(None))

    with pytest.raises(NoActiveSnapshotError):
        asyncio.run(retrieval.retrieve(Retrieve(Query("q1", "x"))))


class GraphStub:
    async def expand(self, snapshot_id: str, query: Query, seeds: tuple, limit: int):
        return (candidate("graph-neighbor", RetrievalRoute.GRAPH, 1),)


def test_graph_runs_after_hot_seed_recall_and_is_refused_into_result() -> None:
    lexical = RouteStub(
        RetrievalRoute.LEXICAL,
        (candidate("seed", RetrievalRoute.LEXICAL, 1),),
    )
    plan = RetrievalPlan(
        (RetrievalRoute.LEXICAL, RetrievalRoute.GRAPH),
        per_route_limit=5,
        final_limit=3,
    )

    result = asyncio.run(
        service(lexical, graph=GraphStub()).retrieve(Retrieve(Query("q1", "why"), plan))
    )

    assert {item.view.node_id for item in result.candidates} == {"seed", "graph-neighbor"}
    assert result.diagnostics[-1].route is RetrievalRoute.GRAPH
    assert result.diagnostics[-1].status is RouteStatus.SUCCESS
