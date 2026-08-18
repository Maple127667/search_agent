"""Rank-based fusion that avoids comparing incompatible backend scores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from search_agent.domain import Candidate, RetrievalRoute

from .results import FusedCandidate


@dataclass(frozen=True, slots=True)
class FusionPolicy:
    rrf_k: int = 60
    route_weights: tuple[tuple[RetrievalRoute, float], ...] = (
        (RetrievalRoute.LEXICAL, 1.0),
        (RetrievalRoute.SEMANTIC, 1.0),
        (RetrievalRoute.STRUCTURAL, 0.8),
        (RetrievalRoute.MEMORY, 0.65),
        (RetrievalRoute.GRAPH, 0.75),
    )

    def __post_init__(self) -> None:
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        if any(weight <= 0 for _, weight in self.route_weights):
            raise ValueError("route weights must be positive")

    @classmethod
    def with_overrides(cls, rrf_k: int, structural_weight: float) -> FusionPolicy:
        """Build a policy overriding rrf_k and the structural route weight.

        Other route weights keep their defaults.
        """
        weights = tuple(
            (route, structural_weight if route is RetrievalRoute.STRUCTURAL else weight)
            for route, weight in cls().route_weights
        )
        return cls(rrf_k=rrf_k, route_weights=weights)


class ReciprocalRankFusion:
    def __init__(self, policy: FusionPolicy | None = None) -> None:
        self._policy = policy or FusionPolicy()
        self._weights = dict(self._policy.route_weights)

    def fuse(
        self,
        results: Mapping[RetrievalRoute, Sequence[Candidate]],
        limit: int,
    ) -> tuple[FusedCandidate, ...]:
        if limit < 1:
            raise ValueError("fusion limit must be positive")
        scores: dict[str, float] = {}
        candidates: dict[str, Candidate] = {}
        ranks: dict[str, list[tuple[RetrievalRoute, int]]] = {}
        for route, route_candidates in results.items():
            weight = self._weights.get(route, 1.0)
            seen: set[str] = set()
            for candidate in route_candidates:
                node_id = candidate.view.node_id
                if node_id in seen:
                    continue
                seen.add(node_id)
                scores[node_id] = scores.get(node_id, 0.0) + weight / (
                    self._policy.rrf_k + candidate.rank
                )
                candidates.setdefault(node_id, candidate)
                ranks.setdefault(node_id, []).append((route, candidate.rank))
        if not scores:
            return ()
        maximum = max(scores.values())
        ordered = sorted(scores, key=lambda node_id: (-scores[node_id], node_id))[:limit]
        return tuple(
            FusedCandidate(
                view=candidates[node_id].view,
                score=scores[node_id] / maximum,
                routes=tuple(route for route, _ in ranks[node_id]),
                route_ranks=tuple(ranks[node_id]),
            )
            for node_id in ordered
        )

