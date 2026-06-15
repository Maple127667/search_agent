from search_agent.agent_core.collector_scoring import (
    CollectorScoringPredicates,
    CollectorScoringSignals,
    collector_score_hit,
    file_candidate_threshold,
    gate_query_hits_by_file,
    score_collected_hits,
)
from search_agent.retrieval import SearchHit


def _hit(
    chunk_id: str,
    source_path: str,
    *,
    evidence_type: str = "doc",
    score: float = 10.0,
    text: str = "Needle text",
    summary: str = "Needle summary",
    collector_score: float = 0.0,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span="L1-L2",
        text=text,
        summary=summary,
        tags=[],
        evidence_type=evidence_type,
        score=score,
        reason="fts",
        collector="retrieve",
        collector_score=collector_score,
        collector_notes="",
    )


def _predicates(*, mentioned_path: str = "", concrete: bool = False) -> CollectorScoringPredicates:
    return CollectorScoringPredicates(
        term_in_hit=lambda term, hit: term.casefold() in " ".join([hit.source_path, hit.text, hit.summary]).casefold(),
        term_in_text=lambda term, text: term.casefold() in text.casefold(),
        fuzzy_relevance=lambda terms, haystack: 30.0 if any(term.casefold() in haystack.casefold() for term in terms) else 0.0,
        path_mentioned=lambda source_path: source_path == mentioned_path,
        hit_has_concrete_value=lambda hit: concrete or "#123456" in hit.text,
    )


def test_collector_score_rewards_focus_query_and_authoritative_type() -> None:
    hit = _hit(
        "code",
        "src/control.py",
        evidence_type="runtime_code",
        text="Needle apply_safety_limit implementation",
    )
    signals = CollectorScoringSignals(
        focus_terms=["Needle"],
        query_terms=["apply_safety_limit"],
        intent="qa",
    )

    score, notes = collector_score_hit("retrieve", hit, signals=signals, predicates=_predicates())

    assert score > 80
    assert "focus 1/1" in notes
    assert "query 1/1" in notes
    assert "authoritative type" in notes


def test_source_grep_without_focus_is_demoted() -> None:
    hit = _hit("grep", "notes.md", text="unrelated text", summary="plain summary")
    signals = CollectorScoringSignals(focus_terms=["Needle"], intent="qa")

    score, notes = collector_score_hit("source_grep", hit, signals=signals, predicates=_predicates())

    assert score < 30
    assert "rough grep without focus" in notes


def test_gate_query_hits_accepts_confident_files_and_adds_collector_notes() -> None:
    hits = [
        _hit("good", "src/control.py", evidence_type="runtime_code", text="Needle apply_safety_limit", collector_score=20),
        _hit("weak", "docs/readme.md", text="unrelated", collector_score=0),
    ]
    signals = CollectorScoringSignals(
        focus_terms=["Needle"],
        question_terms=["Needle"],
        query_terms=["apply_safety_limit"],
        wants_code=True,
        intent="qa",
    )

    accepted, report = gate_query_hits_by_file(
        hits,
        query="apply_safety_limit",
        signals=signals,
        predicates=_predicates(),
    )

    assert [hit.source_path for hit in accepted] == ["src/control.py"]
    assert accepted[0].collector == "retrieve"
    assert "file gate" in accepted[0].collector_notes
    assert report["threshold"] == 36
    assert report["accepted_files"][0]["source_path"] == "src/control.py"
    assert report["rejected_files"][0]["source_path"] == "docs/readme.md"


def test_file_candidate_threshold_rises_for_concrete_value_questions() -> None:
    assert file_candidate_threshold(CollectorScoringSignals(asks_concrete_value=True)) == 58
    assert file_candidate_threshold(CollectorScoringSignals(needs_cross_file_coverage=True)) == 42
    assert file_candidate_threshold(CollectorScoringSignals(comparison_required=True)) == 44


def test_score_collected_hits_preserves_base_score_and_sets_collector_grade() -> None:
    hit = _hit("h1", "memory.md", evidence_type="memory", score=77, text="Needle memory")
    signals = CollectorScoringSignals(focus_terms=["Needle"], intent="qa")

    scored = score_collected_hits("read_mentioned_files", [hit], signals=signals, predicates=_predicates())

    assert scored[0].score == 77
    assert scored[0].collector == "read_mentioned_files"
    assert scored[0].collector_score > 80
