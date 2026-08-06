"""Build bounded knowledge-node edges from cached entity projections."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import log2

from search_agent.ports import EntityProjection, GraphEdge


@dataclass(frozen=True, slots=True)
class GraphPolicy:
    minimum_entity_confidence: float = 0.55
    max_nodes_per_entity: int = 40
    max_edges_per_node: int = 20
    extraction_batch_size: int = 32
    max_extraction_concurrency: int = 4

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_entity_confidence <= 1.0:
            raise ValueError("minimum_entity_confidence must be between 0 and 1")
        for field_name in (
            "max_nodes_per_entity",
            "max_edges_per_node",
            "extraction_batch_size",
            "max_extraction_concurrency",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be positive")


class EntityGraphBuilder:
    def __init__(self, policy: GraphPolicy | None = None) -> None:
        self.policy = policy or GraphPolicy()

    def build(self, projections: tuple[EntityProjection, ...]) -> tuple[GraphEdge, ...]:
        postings: dict[str, dict[str, float]] = {}
        for projection in projections:
            for entity in projection.entities:
                if entity.confidence < self.policy.minimum_entity_confidence:
                    continue
                normalized = self._normalize_entity(entity.name)
                current = postings.setdefault(normalized, {})
                current[projection.node_id] = max(
                    current.get(projection.node_id, 0.0), entity.confidence
                )

        pair_scores: dict[tuple[str, str], float] = {}
        pair_labels: dict[tuple[str, str], list[str]] = {}
        for entity_name, nodes in postings.items():
            if len(nodes) < 2 or len(nodes) > self.policy.max_nodes_per_entity:
                continue
            specificity = 1.0 / (1.0 + log2(len(nodes)))
            for left, right in combinations(sorted(nodes), 2):
                contribution = min(nodes[left], nodes[right]) * specificity
                pair = (left, right)
                previous = pair_scores.get(pair, 0.0)
                pair_scores[pair] = 1.0 - (1.0 - previous) * (1.0 - contribution)
                pair_labels.setdefault(pair, []).append(entity_name)

        degree: dict[str, int] = {}
        selected: list[GraphEdge] = []
        ordered = sorted(pair_scores, key=lambda pair: (-pair_scores[pair], pair))
        for left, right in ordered:
            if degree.get(left, 0) >= self.policy.max_edges_per_node:
                continue
            if degree.get(right, 0) >= self.policy.max_edges_per_node:
                continue
            labels = ",".join(sorted(pair_labels[(left, right)])[:3])
            selected.append(
                GraphEdge(
                    source_node_id=left,
                    target_node_id=right,
                    relation=f"shared_entities:{labels}",
                    weight=min(1.0, pair_scores[(left, right)]),
                )
            )
            degree[left] = degree.get(left, 0) + 1
            degree[right] = degree.get(right, 0) + 1
        return tuple(selected)

    @staticmethod
    def _normalize_entity(value: str) -> str:
        return " ".join(value.casefold().split())
