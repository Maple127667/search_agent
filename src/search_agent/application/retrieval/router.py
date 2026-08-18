"""Deterministic fast-path query intent and route selection."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.domain import Query, QueryIntent, RetrievalPlan, RetrievalRoute


@dataclass(frozen=True, slots=True)
class RoutingPolicy:
    enable_semantic: bool = True
    enable_structural: bool = True
    enable_memory: bool = True
    enable_graph: bool = True
    per_route_limit: int = 24
    final_limit: int = 10
    max_latency_ms: int = 2_000


class QueryRouter:
    _compare_cues = ("compare", "difference", "versus", "比较", "区别", "差异")
    _explain_cues = ("why", "how", "relationship", "为什么", "如何", "关系", "影响")
    _memory_cues = ("remember", "previously", "preference", "记得", "之前", "偏好", "我")

    def __init__(self, policy: RoutingPolicy | None = None) -> None:
        self._policy = policy or RoutingPolicy()

    def analyze(self, query: Query) -> Query:
        if query.intent is not QueryIntent.LOOKUP:
            return query
        lowered = query.text.casefold()
        if any(cue in lowered for cue in self._compare_cues):
            intent = QueryIntent.COMPARE
        elif any(cue in lowered for cue in self._explain_cues):
            intent = QueryIntent.EXPLAIN
        else:
            return query
        return Query(
            query_id=query.query_id,
            text=query.text,
            intent=intent,
            filters=query.filters,
            conversation_turns=query.conversation_turns,
            original_text=query.original_text,
        )

    def plan(self, query: Query) -> RetrievalPlan:
        analyzed = self.analyze(query)
        routes = [RetrievalRoute.LEXICAL]
        if self._policy.enable_semantic:
            routes.append(RetrievalRoute.SEMANTIC)
        if self._policy.enable_structural:
            routes.append(RetrievalRoute.STRUCTURAL)
        lowered = analyzed.text.casefold()
        wants_memory = analyzed.conversation_turns or any(
            cue in lowered for cue in self._memory_cues
        )
        if self._policy.enable_memory and wants_memory:
            routes.append(RetrievalRoute.MEMORY)
        if self._policy.enable_graph and analyzed.intent in {
            QueryIntent.COMPARE,
            QueryIntent.EXPLAIN,
        }:
            routes.append(RetrievalRoute.GRAPH)
        return RetrievalPlan(
            routes=tuple(routes),
            per_route_limit=self._policy.per_route_limit,
            final_limit=self._policy.final_limit,
            max_latency_ms=self._policy.max_latency_ms,
            rerank=True,
        )

