from search_agent.application.retrieval import QueryRouter, RoutingPolicy
from search_agent.domain import Query, QueryIntent, RetrievalRoute


def test_router_adds_cold_graph_only_for_relational_intents() -> None:
    router = QueryRouter()
    lookup = router.plan(Query("q1", "What is the limit?"))
    explain_query = Query("q2", "为什么这个规则会影响恢复？")  # noqa: RUF001
    explain = router.plan(explain_query)

    assert RetrievalRoute.GRAPH not in lookup.routes
    assert RetrievalRoute.GRAPH in explain.routes
    assert router.analyze(explain_query).intent is QueryIntent.EXPLAIN


def test_router_adds_memory_for_conversation_dependent_queries() -> None:
    router = QueryRouter(RoutingPolicy(enable_graph=False))
    plan = router.plan(Query("q1", "我之前的偏好是什么？"))  # noqa: RUF001

    assert RetrievalRoute.MEMORY in plan.routes
    assert RetrievalRoute.GRAPH not in plan.routes
