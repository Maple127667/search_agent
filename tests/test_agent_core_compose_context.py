from search_agent.agent_core.compose_context import (
    ComposeEvidenceOptions,
    annotate_compose_evidence_item,
    compose_evidence_limit,
    compose_hit_text_limit,
    compose_local_evidence_payload,
    compose_text_budget,
    prioritize_file_mirrors_for_compose,
)
from search_agent.retrieval import SearchHit


def _hit(
    chunk_id: str,
    source_path: str,
    *,
    span: str = "L1",
    collector: str = "",
    tags: list[str] | None = None,
    score: float = 10,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span=span,
        text=f"text for {source_path}",
        summary=f"summary {source_path}",
        tags=tags or [],
        evidence_type="doc",
        score=score,
        reason="test",
        collector=collector,
    )


def test_prioritize_file_mirrors_dedupes_sources_before_chunks() -> None:
    mirror_a = _hit("mirror-a", "a.md", span="file_mirror", tags=["file_mirror"])
    chunk_a = _hit("chunk-a", "a.md", span="L1", score=999)
    mirror_b = _hit("mirror-b", "b.md", collector="read_file_mirrors")
    chunk_c = _hit("chunk-c", "c.md", span="L1")

    selected = prioritize_file_mirrors_for_compose([chunk_a, mirror_a, chunk_c, mirror_b], limit=3)

    assert [hit.chunk_id for hit in selected] == ["mirror-a", "mirror-b", "chunk-a"]


def test_compose_evidence_limit_scales_for_cross_file_and_concrete_tasks() -> None:
    hits = [_hit(f"hit-{index}", f"file-{index}.md") for index in range(20)]

    assert compose_evidence_limit(hits, ComposeEvidenceOptions(needs_cross_file_coverage=True)) == 20
    assert compose_evidence_limit(hits, ComposeEvidenceOptions(concrete_required=True)) == 12
    assert compose_evidence_limit(hits[:8], ComposeEvidenceOptions(intent="summary")) == 8
    assert compose_evidence_limit(hits, ComposeEvidenceOptions()) == 10


def test_compose_text_budget_prefers_large_budget_for_file_mirrors() -> None:
    mirrors = [
        _hit("mirror-a", "a.md", span="file_mirror", tags=["file_mirror"]),
        _hit("mirror-b", "b.md", collector="read_file_mirrors"),
    ]
    chunks = [_hit("chunk-c", "c.md")]

    summary_budget = compose_text_budget(mirrors, ComposeEvidenceOptions(intent="summary"))
    default_budget = compose_text_budget(chunks, ComposeEvidenceOptions())

    assert summary_budget >= 80000
    assert default_budget >= 46000


def test_compose_hit_text_limit_and_annotation_for_mirror() -> None:
    mirror = _hit("mirror", "a.md", span="file_mirror", tags=["file_mirror"])
    chunk = _hit("chunk", "b.md")

    mirror_limit = compose_hit_text_limit(mirror, remaining_budget=120000, selected_count=2, emitted_count=0)
    chunk_limit = compose_hit_text_limit(chunk, remaining_budget=120000, selected_count=2, emitted_count=1)
    item = annotate_compose_evidence_item({"text": "abc"}, mirror)

    assert mirror_limit == 60000
    assert chunk_limit == 3200
    assert item["evidence_granularity"] == "file_mirror"
    assert "normalized Markdown mirror" in item["instruction"]


def test_annotate_compose_evidence_item_for_chunk() -> None:
    chunk = _hit("chunk", "b.md")

    item = annotate_compose_evidence_item({"text": "abc"}, chunk)

    assert item == {"text": "abc", "evidence_granularity": "chunk_or_inspect"}


def test_compose_local_evidence_payload_prioritizes_mirrors_and_tracks_budget() -> None:
    mirror = _hit("mirror", "a.md", span="file_mirror", tags=["file_mirror"])
    chunk = _hit("chunk", "b.md", score=999)
    seen_limits: list[int] = []

    payload = compose_local_evidence_payload(
        [chunk, mirror],
        ComposeEvidenceOptions(intent="summary"),
        evidence_preview=lambda hit, max_text: seen_limits.append(max_text) or {
            "source_path": hit.source_path,
            "span": hit.span,
            "text": hit.text[:max_text],
        },
    )

    assert [item["source_path"] for item in payload] == ["a.md", "b.md"]
    assert payload[0]["evidence_granularity"] == "file_mirror"
    assert "normalized Markdown mirror" in payload[0]["instruction"]
    assert payload[1]["evidence_granularity"] == "chunk_or_inspect"
    assert seen_limits[0] > seen_limits[1]
