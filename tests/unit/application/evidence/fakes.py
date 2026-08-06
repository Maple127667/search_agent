from __future__ import annotations

from collections.abc import Sequence

from search_agent.application.retrieval import FusedCandidate
from search_agent.domain import Candidate, EvidenceView, Locator, RetrievalRoute


def fused(
    node_id: str,
    text: str,
    score: float,
    source_id: str = "source-1",
) -> FusedCandidate:
    return FusedCandidate(
        EvidenceView(
            node_id,
            text,
            Locator(source_id, f"revision-{source_id}", f"file:///{source_id}.txt"),
        ),
        score,
        (RetrievalRoute.LEXICAL,),
        ((RetrievalRoute.LEXICAL, 1),),
    )


class RerankerStub:
    model_id = "rerank-test"

    def __init__(self, order: tuple[str, ...] = (), error: Exception | None = None) -> None:
        self.order = order
        self.error = error

    async def rerank(
        self, query: str, candidates: Sequence[Candidate], limit: int
    ) -> tuple[Candidate, ...]:
        if self.error is not None:
            raise self.error
        by_id = {candidate.view.node_id: candidate for candidate in candidates}
        ordered = self.order or tuple(by_id)
        return tuple(
            Candidate(
                by_id[node_id].view,
                by_id[node_id].route,
                rank,
                raw_score=1.0,
                normalized_score=1.0 - (rank - 1) * 0.2,
            )
            for rank, node_id in enumerate(ordered, start=1)
        )

