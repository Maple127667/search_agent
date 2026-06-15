from search_agent.agent_core.evidence_ranking import (
    EvidenceRankingOptions,
    EvidenceRankingPredicates,
    adaptive_evidence_limit,
    diverse_source_hits,
    rank_evidence,
)
from search_agent.retrieval import SearchHit


def _hit(
    chunk_id: str,
    source_path: str,
    *,
    evidence_type: str = "doc",
    score: float = 10.0,
    text: str = "Needle evidence",
    reason: str = "fts",
    collector_score: float = 0.0,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span="L1-L2",
        text=text,
        summary=text,
        tags=[],
        evidence_type=evidence_type,
        score=score,
        reason=reason,
        collector="retrieve",
        collector_score=collector_score,
        collector_notes="",
    )


def _predicates() -> EvidenceRankingPredicates:
    return EvidenceRankingPredicates(
        covers_focus=lambda hit: "Needle" in hit.text,
        fuzzy_relevance=lambda terms, haystack: 20.0 if any(term in haystack for term in terms) else 0.0,
        hit_has_concrete_value=lambda hit: "#123456" in hit.text,
        hit_has_reference_line=lambda hit: "call site" in hit.text,
        gate_decision=lambda hit: {
            "keep": "reject" not in hit.source_path,
            "confidence": 90,
            "threshold": 48,
            "reason": "test gate",
        },
    )


def test_rank_evidence_prioritizes_runtime_code_for_code_questions() -> None:
    hits = [
        _hit("doc", "README.md", evidence_type="doc", score=100, text="Needle docs apply_safety_limit"),
        _hit("code", "src/control.py", evidence_type="runtime_code", score=10, text="Needle def apply_safety_limit"),
    ]

    ranked, report = rank_evidence(
        "Show implementation",
        hits,
        {"intent": "qa"},
        terms=["apply_safety_limit"],
        limit=2,
        options=EvidenceRankingOptions(wants_code=True),
        predicates=_predicates(),
    )

    assert ranked[0].source_path == "src/control.py"
    assert ranked[0].reason.endswith("+rank_evidence+evidence_gate")
    assert "gate:90" in ranked[0].tags
    assert report["policy_mode"] == "direct_relevance"


def test_rank_evidence_reports_filtered_gate_decisions() -> None:
    hits = [
        _hit("keep", "good.md", text="Needle useful evidence"),
        _hit("drop", "reject.md", text="Needle weak evidence"),
    ]

    ranked, report = rank_evidence(
        "Needle?",
        hits,
        {"intent": "qa"},
        terms=["Needle"],
        limit=4,
        options=EvidenceRankingOptions(),
        predicates=_predicates(),
    )

    assert [hit.source_path for hit in ranked] == ["good.md"]
    assert report["filtered_count"] == 1
    assert report["filtered"][0]["source_path"] == "reject.md"


def test_rank_evidence_cross_file_mode_prefers_source_diversity() -> None:
    hits = [
        _hit("a1", "a.md", score=100),
        _hit("a2", "a.md", score=95),
        _hit("b1", "b.md", score=90),
        _hit("c1", "c.md", score=80),
    ]

    ranked, report = rank_evidence(
        "Summarize all Needle files",
        hits,
        {"intent": "summary"},
        terms=["Needle"],
        limit=3,
        options=EvidenceRankingOptions(needs_cross_file_coverage=True),
        predicates=_predicates(),
        candidate_sources=["a.md", "b.md", "c.md"],
    )

    assert report["policy_mode"] == "cross_file_coverage"
    assert [hit.source_path for hit in ranked[:3]] == ["a.md", "b.md", "c.md"]


def test_diverse_source_hits_fills_first_by_source_then_per_source_cap() -> None:
    hits = [
        _hit("a1", "a.md"),
        _hit("a2", "a.md"),
        _hit("b1", "b.md"),
        _hit("a3", "a.md"),
    ]

    selected = diverse_source_hits(hits, limit=3, per_source_cap=2)

    assert [hit.chunk_id for hit in selected] == ["a1", "b1", "a2"]


def test_adaptive_evidence_limit_expands_for_cross_file_coverage() -> None:
    limit = adaptive_evidence_limit(
        {"intent": "summary"},
        [],
        requested_limit=4,
        candidate_sources=["a.md", "b.md", "c.md", "d.md", "e.md", "f.md"],
        needs_cross_file_coverage=True,
    )

    assert limit == 12
