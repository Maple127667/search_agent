from search_agent.agent_core.candidate_files import (
    CandidateConfidenceInputs,
    build_candidate_file_hits,
    candidate_sort_score,
    candidate_source_paths,
    high_value_candidate_sources,
    merge_candidate_files,
    merge_query_file_candidates,
    with_candidate_confidence,
)
from search_agent.retrieval import SearchHit


def test_merge_query_file_candidates_dedupes_by_highest_confidence() -> None:
    results = [
        {
            "file_gate": {
                "accepted_files": [
                    {"source_path": "alpha.md", "confidence": 61, "reason": "weak"},
                    {"source_path": "beta.md", "confidence": 83, "reason": "strong"},
                ]
            }
        },
        {
            "file_gate": {
                "accepted_files": [
                    {"source_path": "alpha.md", "confidence": 91, "reason": "better"},
                    {"source_path": "", "confidence": 99},
                    "bad-record",
                ]
            }
        },
        {"file_gate": {"accepted_files": [{"source_path": "gamma.md", "score": 999}]}},
        {"not_file_gate": True},
    ]

    merged = merge_query_file_candidates(results)

    assert [item["source_path"] for item in merged] == ["alpha.md", "beta.md", "gamma.md"]
    assert merged[0]["reason"] == "better"
    assert all(item["source"] == "query_file_gate" for item in merged)


def test_merge_candidate_files_prefers_additions_on_equal_score_and_sorts() -> None:
    base = [
        {"source_path": "alpha.md", "score": 100, "origin": "base"},
        {"source_path": "beta.md", "confidence": 80, "origin": "base"},
    ]
    additions = [
        {"source_path": "alpha.md", "score": 100, "origin": "addition"},
        {"source_path": "gamma.md", "confidence": 99, "origin": "addition"},
        {"score": 1000},
        "bad-record",
    ]

    merged = merge_candidate_files(base, additions)

    assert [item["source_path"] for item in merged] == ["gamma.md", "beta.md", "alpha.md"]
    assert next(item for item in merged if item["source_path"] == "alpha.md")["origin"] == "addition"
    assert candidate_sort_score({"score": 100}) == 50
    assert candidate_sort_score({"confidence": 75, "score": 999}) == 75


def test_candidate_source_paths_dedupes_case_insensitively_preserving_order() -> None:
    paths = candidate_source_paths(
        [
            {"source_path": "docs/Guide.md"},
            {"source_path": "docs/guide.md"},
            {"source_path": " notes.txt "},
            {"source_path": ""},
            {},
        ]
    )

    assert paths == ["docs/Guide.md", "notes.txt"]


def test_high_value_candidate_sources_uses_types_extensions_and_tags() -> None:
    sources = high_value_candidate_sources(
        [
            {"source_path": "src/main.py", "evidence_type": "code", "tags": []},
            {"source_path": "docs/spec.md", "evidence_type": "generic", "tags": []},
            {"source_path": "sheet.bin", "evidence_type": "generic", "tags": ["xlsx"]},
            {"source_path": "settings.toml", "evidence_type": "config", "tags": []},
            {"source_path": "manual.pdf", "evidence_type": "doc", "tags": []},
            {"source_path": "manual.PDF", "evidence_type": "doc", "tags": []},
        ]
    )

    assert sources == ["docs/spec.md", "sheet.bin", "settings.toml", "manual.pdf"]


def test_build_candidate_file_hits_dedupes_scores_and_keeps_metadata_fallback() -> None:
    hits, records = build_candidate_file_hits(
        [
            _hit("a1", "alpha.md", "alpha summary", score=10, reason="semantic"),
            _hit("a2", "alpha.md", "alpha better", score=99, reason="semantic"),
            _hit("b1", "beta.md", "unrelated", score=5, reason="metadata"),
            _hit("c1", "gamma.md", "unrelated", score=999, reason="semantic"),
        ],
        terms=["alpha"],
        fuzzy_relevance=lambda terms, text: 10 if "alpha" in text else 0,
        limit=5,
    )

    assert [hit.source_path for hit in hits] == ["alpha.md", "beta.md"]
    assert hits[0].score == 99
    assert hits[0].reason == "candidate_file"
    assert hits[1].score == 55
    assert records == [
        {
            "source_path": "alpha.md",
            "normalized_path": "normalized/alpha.md",
            "evidence_type": "doc",
            "summary": "alpha better",
            "score": 99,
            "tags": ["tag"],
        },
        {
            "source_path": "beta.md",
            "normalized_path": "normalized/beta.md",
            "evidence_type": "doc",
            "summary": "unrelated",
            "score": 55,
            "tags": ["tag"],
        },
    ]


def test_with_candidate_confidence_preserves_existing_confidence() -> None:
    item = {"source_path": "docs/a.md", "confidence": 72}

    result = with_candidate_confidence(
        item,
        inputs=CandidateConfidenceInputs(focus_terms=["a"], fallback_terms=[], threshold=42),
        term_in_text=lambda term, text: term in text,
        fuzzy_relevance=lambda terms, text: 999,
        path_mentioned=lambda path: True,
    )

    assert result is item


def test_with_candidate_confidence_scores_focus_score_and_path_mentions() -> None:
    result = with_candidate_confidence(
        {
            "source_path": "docs/robot-colors.md",
            "normalized_path": "normalized/docs/robot-colors.md",
            "summary": "机器人标准色包含 #88AAFF",
            "tags": ["design"],
            "score": 50,
            "evidence_type": "doc",
        },
        inputs=CandidateConfidenceInputs(focus_terms=["机器人", "标准色"], fallback_terms=["颜色"], threshold=40),
        term_in_text=lambda term, text: term.casefold() in text.casefold(),
        fuzzy_relevance=lambda terms, text: 10 * sum(1 for term in terms if term.casefold() in text.casefold()),
        path_mentioned=lambda path: path.endswith("robot-colors.md"),
    )

    assert result["confidence"] == 100.0
    assert result["threshold"] == 40
    assert result["reason"] == "candidate confidence; focus 2/2"


def test_with_candidate_confidence_boosts_runtime_code_for_code_questions() -> None:
    inputs = CandidateConfidenceInputs(
        focus_terms=[],
        fallback_terms=["apply_safety_limit"],
        threshold=50,
        code_or_reference_requested=True,
    )

    runtime = with_candidate_confidence(
        {"source_path": "control.py", "summary": "apply_safety_limit", "evidence_type": "runtime_code"},
        inputs=inputs,
        term_in_text=lambda term, text: term in text,
        fuzzy_relevance=lambda terms, text: 0,
        path_mentioned=lambda path: False,
    )
    doc = with_candidate_confidence(
        {"source_path": "README.md", "summary": "apply_safety_limit", "evidence_type": "doc"},
        inputs=inputs,
        term_in_text=lambda term, text: term in text,
        fuzzy_relevance=lambda terms, text: 0,
        path_mentioned=lambda path: False,
    )

    assert runtime["confidence"] == 87.0
    assert doc["confidence"] == 39.0


def _hit(chunk_id: str, source_path: str, summary: str, *, score: float, reason: str) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        source_path=source_path,
        normalized_path=f"normalized/{source_path}",
        span="L1-L2",
        text=summary,
        summary=summary,
        tags=["tag"],
        evidence_type="doc",
        score=score,
        reason=reason,
    )
