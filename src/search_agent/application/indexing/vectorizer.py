"""Bounded-concurrency embedding projection for canonical knowledge nodes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from search_agent.domain import KnowledgeNode
from search_agent.ports import EmbeddedNode, EmbedderPort

from .errors import EmbeddingContractError


@dataclass(frozen=True, slots=True)
class VectorizationPolicy:
    batch_size: int = 64
    max_concurrency: int = 4

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")


class NodeVectorizer:
    def __init__(
        self,
        embedder: EmbedderPort,
        policy: VectorizationPolicy | None = None,
    ) -> None:
        self._embedder = embedder
        self._policy = policy or VectorizationPolicy()

    @property
    def model_id(self) -> str:
        return self._embedder.model_id

    async def vectorize(self, nodes: tuple[KnowledgeNode, ...]) -> tuple[EmbeddedNode, ...]:
        batches = tuple(
            nodes[index : index + self._policy.batch_size]
            for index in range(0, len(nodes), self._policy.batch_size)
        )
        semaphore = asyncio.Semaphore(self._policy.max_concurrency)

        async def vectorize_batch(
            batch: tuple[KnowledgeNode, ...],
        ) -> tuple[EmbeddedNode, ...]:
            async with semaphore:
                embeddings = await self._embedder.embed([node.text for node in batch])
            if len(embeddings) != len(batch):
                raise EmbeddingContractError(
                    f"embedder returned {len(embeddings)} vectors for {len(batch)} texts"
                )
            projected: list[EmbeddedNode] = []
            for node, embedding in zip(batch, embeddings, strict=True):
                if embedding.model_id != self._embedder.model_id:
                    raise EmbeddingContractError("embedder returned an unexpected model identifier")
                if embedding.dimensions != self._embedder.dimensions:
                    raise EmbeddingContractError("embedder returned an unexpected vector dimension")
                projected.append(EmbeddedNode(node.node_id, embedding))
            return tuple(projected)

        results = await asyncio.gather(*(vectorize_batch(batch) for batch in batches))
        return tuple(item for batch in results for item in batch)

