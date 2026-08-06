from __future__ import annotations

from collections.abc import Sequence

from search_agent.domain import KnowledgeNode
from search_agent.ports import EntityProjection, ExtractedEntity, GraphEdge


class EntityExtractorStub:
    extractor_id = "entity-test"

    def __init__(self, entities: dict[str, tuple[ExtractedEntity, ...]]) -> None:
        self.entities = entities
        self.calls: list[tuple[str, ...]] = []

    async def extract_entities(
        self, nodes: Sequence[KnowledgeNode]
    ) -> tuple[EntityProjection, ...]:
        self.calls.append(tuple(node.node_id for node in nodes))
        return tuple(
            EntityProjection(
                node.node_id,
                "adapter-digest",
                self.entities[node.node_id],
                self.extractor_id,
            )
            for node in nodes
        )


class ProjectionStoreStub:
    def __init__(self, values: Sequence[EntityProjection] = ()) -> None:
        self.values = {value.node_id: value for value in values}

    async def get_many(self, node_ids: Sequence[str]) -> tuple[EntityProjection, ...]:
        return tuple(self.values[node_id] for node_id in node_ids if node_id in self.values)

    async def upsert_many(self, projections: Sequence[EntityProjection]) -> None:
        self.values.update({value.node_id: value for value in projections})

    async def prune_except(self, node_ids: Sequence[str]) -> int:
        keep = set(node_ids)
        removed = [node_id for node_id in self.values if node_id not in keep]
        for node_id in removed:
            del self.values[node_id]
        return len(removed)


class GraphStoreStub:
    def __init__(self) -> None:
        self.snapshots: dict[str, tuple[GraphEdge, ...]] = {}

    async def replace_snapshot(self, snapshot_id: str, edges: Sequence[GraphEdge]) -> None:
        self.snapshots[snapshot_id] = tuple(edges)
