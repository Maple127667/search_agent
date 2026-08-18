from search_agent.application.evidence import (
    EvidencePolicy,
    EvidenceSelector,
    ScoredCandidate,
)
from search_agent.application.retrieval import FusedCandidate
from search_agent.domain import EvidenceView, Locator, RetrievalRoute

from .fakes import fused


def scored(node_id: str, text: str, score: float, source: str) -> ScoredCandidate:
    return ScoredCandidate(fused(node_id, text, score, source), score)


def test_selector_removes_exact_and_near_duplicates() -> None:
    selector = EvidenceSelector(EvidencePolicy(near_duplicate_threshold=0.7))
    result = selector.select(
        (
            scored("best", "Use a verified recovery snapshot.", 0.9, "a"),
            scored("exact", "Use a verified recovery snapshot!", 0.8, "b"),
            scored("near", "Use the verified recovery snapshot.", 0.7, "c"),
        ),
        5,
    )

    assert [item.fused.view.node_id for item in result.selected] == ["best"]
    assert result.exact_duplicates == 1
    assert result.near_duplicates == 1


def test_selector_enforces_per_source_cap_and_rewards_source_diversity() -> None:
    selector = EvidenceSelector(EvidencePolicy(max_per_source=1, new_source_bonus=0.1))
    result = selector.select(
        (
            scored("a1", "alpha one", 0.9, "a"),
            scored("a2", "alpha two", 0.85, "a"),
            scored("b1", "beta evidence", 0.8, "b"),
        ),
        3,
    )

    assert {item.fused.view.node_id for item in result.selected} == {"a1", "b1"}
    assert result.source_limited == 1


def _titled(node_id: str, title: str, text: str, score: float) -> ScoredCandidate:
    return ScoredCandidate(
        FusedCandidate(
            EvidenceView(
                node_id,
                text,
                Locator("source-a", "revision-a", "file:///a.md"),
                title=title,
            ),
            score,
            (RetrievalRoute.LEXICAL,),
            ((RetrievalRoute.LEXICAL, 1),),
        ),
        score,
    )


def test_selector_drops_title_only_nodes_by_default() -> None:
    selector = EvidenceSelector()
    result = selector.select(
        (
            _titled("heading", "Recovery Drill", "Recovery Drill", 0.95),
            scored("body", "Run the recovery drill quarterly and log the outcome.", 0.5, "a"),
        ),
        5,
    )

    assert [item.fused.view.node_id for item in result.selected] == ["body"]
    assert result.below_threshold == 1


def test_selector_keeps_title_only_nodes_when_disabled() -> None:
    selector = EvidenceSelector(EvidencePolicy(drop_title_only=False))
    result = selector.select(
        (
            _titled("heading", "Recovery Drill", "Recovery Drill", 0.95),
            scored("body", "Run the recovery drill quarterly and log the outcome.", 0.5, "a"),
        ),
        5,
    )

    assert {item.fused.view.node_id for item in result.selected} == {"heading", "body"}


def test_selector_keeps_node_whose_text_merely_contains_title() -> None:
    selector = EvidenceSelector()
    result = selector.select(
        (
            _titled(
                "section",
                "Recovery Drill",
                "Recovery Drill must run quarterly with a logged outcome.",
                0.9,
            ),
        ),
        5,
    )

    assert [item.fused.view.node_id for item in result.selected] == ["section"]

