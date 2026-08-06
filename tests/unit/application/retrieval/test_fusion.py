import pytest

from search_agent.application.retrieval import FusionPolicy, ReciprocalRankFusion
from search_agent.domain import RetrievalRoute

from .fakes import candidate


def test_rrf_rewards_cross_route_agreement_without_comparing_raw_scores() -> None:
    fusion = ReciprocalRankFusion(FusionPolicy(rrf_k=10))
    result = fusion.fuse(
        {
            RetrievalRoute.LEXICAL: (
                candidate("shared", RetrievalRoute.LEXICAL, 2),
                candidate("lexical-only", RetrievalRoute.LEXICAL, 1),
            ),
            RetrievalRoute.SEMANTIC: (
                candidate("shared", RetrievalRoute.SEMANTIC, 2),
                candidate("semantic-only", RetrievalRoute.SEMANTIC, 1),
            ),
        },
        limit=3,
    )

    assert result[0].view.node_id == "shared"
    assert result[0].score == 1.0
    assert set(result[0].routes) == {RetrievalRoute.LEXICAL, RetrievalRoute.SEMANTIC}


def test_rrf_deduplicates_repeated_node_inside_one_route() -> None:
    fusion = ReciprocalRankFusion()
    result = fusion.fuse(
        {
            RetrievalRoute.LEXICAL: (
                candidate("same", RetrievalRoute.LEXICAL, 1),
                candidate("same", RetrievalRoute.LEXICAL, 2),
            )
        },
        5,
    )
    assert len(result) == 1

    with pytest.raises(ValueError, match="positive"):
        fusion.fuse({}, 0)

