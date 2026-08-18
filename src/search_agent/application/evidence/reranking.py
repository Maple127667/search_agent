"""Optional reranking with validation and deterministic retrieval fallback."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from search_agent.application.retrieval import FusedCandidate
from search_agent.domain import Candidate
from search_agent.ports import RerankerPort

from .results import ScoredCandidate


@dataclass(frozen=True, slots=True)
class RerankPolicy:
    retrieval_weight: float = 0.3
    pool_limit: int = 24
    timeout_ms: int = 10_000

    def __post_init__(self) -> None:
        if not 0.0 <= self.retrieval_weight <= 1.0:
            raise ValueError("retrieval_weight must be between 0 and 1")
        if self.pool_limit < 1:
            raise ValueError("pool_limit must be positive")
        if self.timeout_ms < 1:
            raise ValueError("timeout_ms must be positive")


@dataclass(frozen=True, slots=True)
class RerankOutcome:
    candidates: tuple[ScoredCandidate, ...]
    used: bool
    error: str | None = None


class EvidenceReranker:
    def __init__(
        self,
        reranker: RerankerPort | None,
        policy: RerankPolicy | None = None,
    ) -> None:
        self._reranker = reranker
        self._policy = policy or RerankPolicy()

    async def rerank(
        self,
        query: str,
        candidates: tuple[FusedCandidate, ...],
        enabled: bool,
    ) -> RerankOutcome:
        fallback = tuple(ScoredCandidate(candidate, candidate.score) for candidate in candidates)
        if not enabled or self._reranker is None or not candidates:
            return RerankOutcome(fallback, used=False)
        pool = candidates[: self._policy.pool_limit]
        inputs = tuple(
            Candidate(
                view=item.view,
                route=item.routes[0],
                rank=rank,
                raw_score=item.score,
                normalized_score=item.score,
            )
            for rank, item in enumerate(pool, start=1)
        )
        try:
            reranked = await asyncio.wait_for(
                self._reranker.rerank(query, inputs, len(inputs)),
                timeout=self._policy.timeout_ms / 1_000,
            )
            by_id = {item.view.node_id: item for item in pool}
            seen: set[str] = set()
            output: list[ScoredCandidate] = []
            for item in reranked:
                node_id = item.view.node_id
                if node_id not in by_id or node_id in seen:
                    raise ValueError("reranker returned unknown or duplicate candidates")
                seen.add(node_id)
                relevance = (
                    self._policy.retrieval_weight * by_id[node_id].score
                    + (1.0 - self._policy.retrieval_weight) * item.normalized_score
                )
                output.append(ScoredCandidate(by_id[node_id], relevance))
            output.extend(item for item in fallback if item.fused.view.node_id not in seen)
            return RerankOutcome(tuple(output), used=True)
        except TimeoutError:
            return RerankOutcome(
                fallback,
                used=False,
                error=f"reranker timed out after {self._policy.timeout_ms}ms",
            )
        except Exception as error:
            return RerankOutcome(fallback, used=False, error=str(error))

