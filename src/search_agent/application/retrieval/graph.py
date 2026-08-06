"""Cold graph expansion performed only after hot retrieval produces seeds."""

from __future__ import annotations

from search_agent.domain import Candidate, EvidenceView, Query, RetrievalRoute
from search_agent.ports import GraphStorePort, KnowledgeCatalogPort

from .results import FusedCandidate


class GraphExpander:
    def __init__(self, graph: GraphStorePort, knowledge: KnowledgeCatalogPort) -> None:
        self._graph = graph
        self._knowledge = knowledge

    async def expand(
        self,
        snapshot_id: str,
        query: Query,
        seeds: tuple[FusedCandidate, ...],
        limit: int,
    ) -> tuple[Candidate, ...]:
        del query
        seed_scores = {seed.view.node_id: seed.score for seed in seeds}
        edges = await self._graph.neighbors(snapshot_id, tuple(seed_scores), limit * 4)
        neighbor_scores: dict[str, float] = {}
        for edge in edges:
            if edge.source_node_id in seed_scores and edge.target_node_id not in seed_scores:
                neighbor_id = edge.target_node_id
                score = seed_scores[edge.source_node_id] * edge.weight
            elif edge.target_node_id in seed_scores and edge.source_node_id not in seed_scores:
                neighbor_id = edge.source_node_id
                score = seed_scores[edge.target_node_id] * edge.weight
            else:
                continue
            neighbor_scores[neighbor_id] = max(neighbor_scores.get(neighbor_id, 0.0), score)
        ordered_ids = sorted(
            neighbor_scores, key=lambda node_id: (-neighbor_scores[node_id], node_id)
        )[:limit]
        nodes = await self._knowledge.nodes_by_ids(ordered_ids)
        by_id = {node.node_id: node for node in nodes}
        return tuple(
            Candidate(
                view=EvidenceView.from_node(by_id[node_id]),
                route=RetrievalRoute.GRAPH,
                rank=rank,
                raw_score=neighbor_scores[node_id],
                normalized_score=neighbor_scores[node_id],
            )
            for rank, node_id in enumerate(ordered_ids, start=1)
            if node_id in by_id
        )

