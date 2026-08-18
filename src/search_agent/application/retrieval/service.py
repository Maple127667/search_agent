"""Timeout-bounded parallel hot recall followed by optional cold graph expansion."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable

from search_agent.domain import (
    Candidate,
    EvidenceView,
    Locator,
    Query,
    QueryIntent,
    RetrievalPlan,
    RetrievalRoute,
)
from search_agent.ports import (
    SnapshotPublicationPort,
    SourceCatalogPort,
    SourceSummary,
    TimerPort,
)

from .commands import Retrieve
from .errors import (
    NoActiveSnapshotError,
    RetrievalPlanningError,
    RetrievalUnavailableError,
)
from .expansion import QueryExpander
from .fusion import ReciprocalRankFusion
from .graph import GraphExpander
from .intent import LLMIntentClassifier
from .results import FusedCandidate, RetrievalResult, RouteDiagnostic, RouteStatus
from .router import QueryRouter
from .routes import RecallRoute, validate_route_candidates


class RetrievalService:
    def __init__(
        self,
        publication: SnapshotPublicationPort,
        routes: Iterable[RecallRoute],
        router: QueryRouter,
        fusion: ReciprocalRankFusion,
        timer: TimerPort,
        *,
        graph: GraphExpander | None = None,
        expander: QueryExpander | None = None,
        catalog: SourceCatalogPort | None = None,
        intent_classifier: LLMIntentClassifier | None = None,
    ) -> None:
        self._publication = publication
        self._routes = {route.route: route for route in routes}
        self._router = router
        self._fusion = fusion
        self._timer = timer
        self._graph = graph
        self._expander = expander
        self._catalog = catalog
        self._intent_classifier = intent_classifier

    async def retrieve(self, command: Retrieve) -> RetrievalResult:
        started = self._timer.monotonic()
        snapshot_id = await self._publication.active_snapshot_id()
        if snapshot_id is None:
            raise NoActiveSnapshotError("no retrieval snapshot is active")
        query = await self._classify_intent(command.query)
        query = self._router.analyze(query)
        if query.intent is QueryIntent.CATALOG and self._catalog is not None:
            return await self._retrieve_catalog(command, query, snapshot_id, started)
        if self._expander is not None:
            expansion = await self._expander.expand(query.text)
            if expansion.used:
                query = Query(
                    query_id=query.query_id,
                    text=expansion.expanded_text,
                    intent=query.intent,
                    filters=query.filters,
                    conversation_turns=query.conversation_turns,
                    original_text=query.text,
                )
        plan = command.plan or self._router.plan(query)
        hot_routes = tuple(route for route in plan.routes if route is not RetrievalRoute.GRAPH)
        if not hot_routes:
            raise RetrievalPlanningError("graph retrieval requires at least one hot seed route")

        jobs = [self._run_route(route, snapshot_id, query, plan) for route in hot_routes]
        outcomes = await asyncio.gather(*jobs)
        recalled = {route: candidates for route, candidates, _ in outcomes if candidates}
        diagnostics = [diagnostic for _, _, diagnostic in outcomes]
        successful = any(item.status is RouteStatus.SUCCESS for item in diagnostics)
        if not successful:
            raise RetrievalUnavailableError("all configured retrieval routes failed")
        fused = self._fusion.fuse(recalled, plan.final_limit)

        if RetrievalRoute.GRAPH in plan.routes:
            graph_candidates, graph_diagnostic = await self._run_graph(
                snapshot_id, query, plan, fused
            )
            diagnostics.append(graph_diagnostic)
            if graph_candidates:
                recalled[RetrievalRoute.GRAPH] = graph_candidates
                fused = self._fusion.fuse(recalled, plan.final_limit)
        return RetrievalResult(
            query=query,
            plan=plan,
            snapshot_id=snapshot_id,
            candidates=fused,
            diagnostics=tuple(diagnostics),
            total_duration_ms=self._elapsed_ms(started),
        )

    async def _classify_intent(self, query: Query) -> Query:
        """LLM intent classification; explicit non-LOOKUP intents pass through.

        CATALOG detection relies solely on the LLM classifier - there is no
        keyword fallback. When the classifier is unavailable or fails, the
        query stays LOOKUP and flows through normal content retrieval.
        """
        if self._intent_classifier is None or query.intent is not QueryIntent.LOOKUP:
            return query
        classification = await self._intent_classifier.classify(query.text)
        if not classification.used or classification.intent is QueryIntent.LOOKUP:
            return query
        return Query(
            query_id=query.query_id,
            text=query.text,
            intent=classification.intent,
            filters=query.filters,
            conversation_turns=query.conversation_turns,
            original_text=query.original_text,
        )

    async def _retrieve_catalog(
        self,
        command: Retrieve,
        query: Query,
        snapshot_id: str,
        started: float,
    ) -> RetrievalResult:
        """Catalog bypass: return file listing instead of content search."""
        del command  # command.plan unused; catalog has a fixed minimal plan
        assert self._catalog is not None  # checked by caller
        sources: list[SourceSummary] = []
        page_size = 100
        offset = 0
        while True:
            page = await self._catalog.source_summaries(snapshot_id, offset, page_size)
            sources.extend(page.items)
            offset += len(page.items)
            if not page.items or offset >= page.total_sources:
                break
        lines = [f"知识库包含以下 {len(sources)} 个文件:\n"]
        for rank, source in enumerate(sources, start=1):
            lines.append(
                f"{rank}. {source.display_name}"
                f" (type: {source.media_type}, "
                f"nodes: {source.node_count})"
            )
        listing = "\n".join(lines)
        plan = RetrievalPlan(
            routes=(RetrievalRoute.STRUCTURAL,),
            per_route_limit=1,
            final_limit=1,
            max_latency_ms=2_000,
            rerank=False,
        )
        candidate = FusedCandidate(
            view=EvidenceView(
                node_id="catalog_listing",
                text=listing,
                locator=Locator(
                    source_id="catalog",
                    revision_id="catalog",
                    uri="catalog://sources",
                ),
                title="知识库文件清单",
            ),
            score=1.0,
            routes=(RetrievalRoute.STRUCTURAL,),
            route_ranks=((RetrievalRoute.STRUCTURAL, 1),),
        )
        diagnostic = RouteDiagnostic(
            RetrievalRoute.STRUCTURAL,
            RouteStatus.SUCCESS,
            len(sources),
            self._elapsed_ms(started),
        )
        return RetrievalResult(
            query=query,
            plan=plan,
            snapshot_id=snapshot_id,
            candidates=(candidate,),
            diagnostics=(diagnostic,),
            total_duration_ms=self._elapsed_ms(started),
        )

    async def _run_route(
        self,
        route: RetrievalRoute,
        snapshot_id: str,
        query: Query,
        plan: RetrievalPlan,
    ) -> tuple[RetrievalRoute, tuple[Candidate, ...], RouteDiagnostic]:
        runner = self._routes.get(route)
        if runner is None:
            return route, (), RouteDiagnostic(route, RouteStatus.SKIPPED, 0, 0.0, "not configured")
        started = self._timer.monotonic()
        try:
            values = await asyncio.wait_for(
                runner.recall(snapshot_id, query, plan.per_route_limit),
                timeout=plan.max_latency_ms / 1_000,
            )
            candidates = validate_route_candidates(route, values, plan.per_route_limit)
            diagnostic = RouteDiagnostic(
                route, RouteStatus.SUCCESS, len(candidates), self._elapsed_ms(started)
            )
            return route, candidates, diagnostic
        except TimeoutError:
            diagnostic = RouteDiagnostic(
                route, RouteStatus.TIMEOUT, 0, self._elapsed_ms(started), "deadline exceeded"
            )
            return route, (), diagnostic
        except Exception as error:
            diagnostic = RouteDiagnostic(
                route, RouteStatus.ERROR, 0, self._elapsed_ms(started), str(error)
            )
            return route, (), diagnostic

    async def _run_graph(
        self,
        snapshot_id: str,
        query: Query,
        plan: RetrievalPlan,
        seeds: tuple[FusedCandidate, ...],
    ) -> tuple[tuple[Candidate, ...], RouteDiagnostic]:
        route = RetrievalRoute.GRAPH
        if self._graph is None or not seeds:
            return (), RouteDiagnostic(route, RouteStatus.SKIPPED, 0, 0.0, "no graph or seeds")
        started = self._timer.monotonic()
        try:
            candidates = await asyncio.wait_for(
                self._graph.expand(snapshot_id, query, seeds, plan.per_route_limit),
                timeout=plan.max_latency_ms / 1_000,
            )
            return candidates, RouteDiagnostic(
                route, RouteStatus.SUCCESS, len(candidates), self._elapsed_ms(started)
            )
        except TimeoutError:
            return (), RouteDiagnostic(
                route, RouteStatus.TIMEOUT, 0, self._elapsed_ms(started), "deadline exceeded"
            )
        except Exception as error:
            return (), RouteDiagnostic(
                route, RouteStatus.ERROR, 0, self._elapsed_ms(started), str(error)
            )

    def _elapsed_ms(self, started: float) -> float:
        return max(0.0, (self._timer.monotonic() - started) * 1_000)
