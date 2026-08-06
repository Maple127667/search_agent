"""Delta entity projection followed by atomic cold-graph replacement."""

from __future__ import annotations

import asyncio
from hashlib import sha256

from search_agent.domain import KnowledgeNode
from search_agent.ports import (
    EntityExtractorPort,
    EntityProjection,
    EntityProjectionStorePort,
    GraphStorePort,
)

from .builder import EntityGraphBuilder
from .commands import BuildGraph, GraphBuildResult
from .errors import EntityExtractionContractError


class GraphService:
    def __init__(
        self,
        extractor: EntityExtractorPort,
        projections: EntityProjectionStorePort,
        graph: GraphStorePort,
        builder: EntityGraphBuilder,
    ) -> None:
        self._extractor = extractor
        self._projections = projections
        self._graph = graph
        self._builder = builder

    async def build(self, command: BuildGraph) -> GraphBuildResult:
        digests = {node.node_id: sha256(node.text.encode()).hexdigest() for node in command.nodes}
        cached = {
            projection.node_id: projection
            for projection in await self._projections.get_many(tuple(digests))
        }
        reused = {
            node_id: projection
            for node_id, projection in cached.items()
            if projection.content_digest == digests.get(node_id)
            and projection.extractor_id == self._extractor.extractor_id
        }
        changed = tuple(node for node in command.nodes if node.node_id not in reused)
        extracted = await self._extract_changed(changed, digests)
        if extracted:
            await self._projections.upsert_many(extracted)
        pruned = await self._projections.prune_except(tuple(digests))
        complete = tuple((*reused.values(), *extracted))
        edges = self._builder.build(complete)
        await self._graph.replace_snapshot(command.snapshot_id, edges)
        return GraphBuildResult(
            snapshot_id=command.snapshot_id,
            node_count=len(command.nodes),
            extracted_count=len(extracted),
            reused_count=len(reused),
            pruned_count=pruned,
            edge_count=len(edges),
        )

    async def _extract_changed(
        self,
        nodes: tuple[KnowledgeNode, ...],
        digests: dict[str, str],
    ) -> tuple[EntityProjection, ...]:
        policy = self._builder.policy
        batches = tuple(
            nodes[index : index + policy.extraction_batch_size]
            for index in range(0, len(nodes), policy.extraction_batch_size)
        )
        semaphore = asyncio.Semaphore(policy.max_extraction_concurrency)

        async def extract_batch(
            batch: tuple[KnowledgeNode, ...],
        ) -> tuple[EntityProjection, ...]:
            async with semaphore:
                values = await self._extractor.extract_entities(batch)
            expected = {node.node_id for node in batch}
            actual = {value.node_id for value in values}
            if actual != expected or len(values) != len(actual):
                raise EntityExtractionContractError(
                    "entity extractor must return exactly one projection per requested node"
                )
            normalized: list[EntityProjection] = []
            for value in values:
                if value.extractor_id != self._extractor.extractor_id:
                    raise EntityExtractionContractError(
                        "entity extractor returned an unexpected identifier"
                    )
                normalized.append(
                    EntityProjection(
                        node_id=value.node_id,
                        content_digest=digests[value.node_id],
                        entities=value.entities,
                        extractor_id=value.extractor_id,
                    )
                )
            return tuple(normalized)

        results = await asyncio.gather(*(extract_batch(batch) for batch in batches))
        return tuple(item for batch in results for item in batch)

