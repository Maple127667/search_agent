from search_agent.agent_core.answer_preparation import (
    ReadOnlyValidationSignals,
    evidence_preview,
    hits_result,
    numeric_values_by_source,
    read_evidence_limit,
    read_only_validation_terms,
    should_run_read_only_validation,
    verify_evidence,
    web_result_preview,
)
from search_agent.retrieval import SearchHit
from search_agent.web_search import WebSearchResult


def _hit(
    text: str,
    *,
    source_path: str = "app.py",
    evidence_type: str = "runtime_code",
    score: float = 100.0,
    span: str = "L1-L2",
) -> SearchHit:
    return SearchHit(
        chunk_id=f"{source_path}:{span}",
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span=span,
        text=text,
        summary=text[:80],
        tags=["tag"],
        evidence_type=evidence_type,
        score=score,
        reason="test",
        collector="unit",
        collector_score=88,
        collector_notes="strong",
    )


def test_verify_evidence_prefers_authoritative_sources_and_reports_conflicts() -> None:
    runtime = _hit("Torque is 10 Nm.", source_path="control.py", evidence_type="runtime_code")
    doc = _hit("Torque is 12 Nm.", source_path="README.md", evidence_type="doc")

    verification = verify_evidence("10 or 12 which value is correct?", [runtime, doc], comparison_required=True)

    assert verification["sufficiency"] == "supported"
    assert verification["evidence_types"] == ["doc", "runtime_code"]
    assert verification["authoritative_sources"][0]["source_path"] == "control.py"
    assert "numeric_disagreement" in verification["conflict_signals"]
    assert "comparison_requested" in verification["conflict_signals"]
    assert "authoritative_evidence_preferred_over_docs" in verification["conflict_signals"]


def test_verify_evidence_marks_missing_and_single_secondary_as_weak() -> None:
    assert verify_evidence("missing", [], comparison_required=False)["sufficiency"] == "none"
    weak = verify_evidence("doc only", [_hit("Only doc.", evidence_type="doc")], comparison_required=False)
    assert weak["sufficiency"] == "weak"


def test_numeric_values_by_source_deduplicates_per_source_value() -> None:
    hit = _hit("Limit 10 Nm. Again 10 Nm. Delay 5ms.", source_path="control.py")

    values = numeric_values_by_source([hit])

    assert values == [
        {"value": "10", "unit": "Nm", "source_path": "control.py", "evidence_type": "runtime_code"},
        {"value": "5", "unit": "ms", "source_path": "control.py", "evidence_type": "runtime_code"},
    ]


def test_read_evidence_limit_expands_for_cross_file_and_comparison() -> None:
    hits = [_hit("body", source_path=f"file_{index}.md", evidence_type="doc") for index in range(20)]

    assert read_evidence_limit(hits, requested_limit=4, needs_cross_file_coverage=True, comparison_required=False) == 20
    assert read_evidence_limit(hits, requested_limit=4, needs_cross_file_coverage=False, comparison_required=True) == 8
    assert read_evidence_limit(hits[:3], requested_limit=2, needs_cross_file_coverage=False, comparison_required=False) == 3
    assert read_evidence_limit([], requested_limit=8, needs_cross_file_coverage=True, comparison_required=True) == 0


def test_read_only_validation_terms_use_subject_keywords_and_hit_stems() -> None:
    hits = [
        _hit("body", source_path="src/control.py"),
        _hit("body", source_path="docs/control.md"),
        _hit("body", source_path="config/settings.toml"),
    ]

    terms = read_only_validation_terms({"subject": "Torque"}, ["limit", "limit", "control"], hits, limit=8)

    assert terms == ["Torque", "limit", "control", "settings"]


def test_should_run_read_only_validation_uses_question_and_project_signals() -> None:
    code_hit = _hit("def apply(): pass", evidence_type="runtime_code")
    doc_hit = _hit("docs", evidence_type="doc")

    assert should_run_read_only_validation([], {}, ReadOnlyValidationSignals(asks_code_snippet=True)) is False
    assert should_run_read_only_validation([code_hit], {}, ReadOnlyValidationSignals()) is True
    assert should_run_read_only_validation([doc_hit], {}, ReadOnlyValidationSignals(asks_concrete_value=True)) is True
    assert should_run_read_only_validation([doc_hit], {}, ReadOnlyValidationSignals(intent="count")) is True
    assert (
        should_run_read_only_validation(
            [doc_hit],
            {"evidence_types": [{"evidence_type": "runtime_code"}]},
            ReadOnlyValidationSignals(asks_definition_location=True),
        )
        is True
    )
    assert should_run_read_only_validation([doc_hit], {}, ReadOnlyValidationSignals()) is False


def test_evidence_preview_and_hits_result_have_stable_trace_shape() -> None:
    hit = _hit("abcdef", source_path="app.py", span="L3-L4")

    preview = evidence_preview(hit, max_text=3)
    result = hits_result([hit])

    assert preview["text"] == "abc"
    assert preview["text_truncated"] is True
    assert preview["payload_text_chars"] == 3
    assert preview["full_text_chars"] == 6
    assert preview["collector"] == "unit"
    assert result["count"] == 1
    assert result["hits"][0]["chunk_id"] == "app.py:L3-L4"


def test_web_result_preview_accepts_objects_and_dicts() -> None:
    object_preview = web_result_preview(WebSearchResult(title="Title", url="https://example.com", snippet="abcdef"), max_text=3)
    dict_preview = web_result_preview({"title": "Dict", "url": "https://example.org", "snippet": "123456"}, max_text=4)

    assert object_preview == {"title": "Title", "url": "https://example.com", "snippet": "abc"}
    assert dict_preview == {"title": "Dict", "url": "https://example.org", "snippet": "1234"}
