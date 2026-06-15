from search_agent.agent_core.answer_output import (
    build_answer_result,
    citation_evidence_items,
    citations_from_hits,
    evidence_chain_steps,
    evidence_chain_summary,
    split_answer_for_display,
)
from search_agent.retrieval import SearchHit
from search_agent.web_search import WebSearchResult


def _hit(source_path: str = "docs/spec.md", span: str = "L1-L2") -> SearchHit:
    return SearchHit(
        chunk_id=f"{source_path}:{span}",
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span=span,
        text="Evidence body",
        summary="Evidence summary",
        tags=["doc"],
        evidence_type="doc",
        score=88,
        reason="test",
    )


def _web_preview(item: WebSearchResult, max_text: int) -> dict[str, str]:
    return {"title": item.title, "url": item.url, "snippet": item.snippet[:max_text]}


def test_citations_from_hits_dedupes_source_and_span() -> None:
    first = _hit("a.md", "L1-L2")
    duplicate = _hit("a.md", "L1-L2")
    other = _hit("a.md", "L3-L4")

    citations = citations_from_hits([first, duplicate, other])

    assert [item["span"] for item in citations] == ["L1-L2", "L3-L4"]
    assert citations[0]["source_path"] == "a.md"


def test_build_answer_result_preserves_public_api_shape() -> None:
    hit = _hit()
    web = WebSearchResult(title="Official", url="https://example.com", snippet="abcdef")

    result = build_answer_result(
        display_question="问题",
        context_prompt="上下文化问题",
        answer_text="答案",
        hits=[hit],
        file_evidence=[{"source_path": "docs/spec.md"}],
        read_only_checks={"commands": []},
        tool_calls=[{"round": 1, "name": "rank_evidence", "result": {"count": 1}}],
        query_plan=["spec"],
        collector_batches=[{"collector": "retrieve", "elapsed_ms": 3}],
        timing={"agent_total_ms": 10, "compose_ms": 4},
        web_results=[web],
        web_result_preview=_web_preview,
    )

    assert result["question"] == "问题"
    assert result["contextualized_question"] == "上下文化问题"
    assert result["answer"] == "答案"
    assert result["citations"][0]["source_path"] == "docs/spec.md"
    assert result["web_citations"] == [{"title": "Official", "url": "https://example.com", "snippet": "abcdef"}]
    assert result["hits"][0]["chunk_id"] == "docs/spec.md:L1-L2"
    assert result["file_evidence"] == [{"source_path": "docs/spec.md"}]
    assert result["read_only_checks"] == {"commands": []}
    assert result["tool_calls"][0]["name"] == "rank_evidence"
    assert result["query_plan"] == ["spec"]
    assert result["collector_batches"][0]["collector"] == "retrieve"
    assert result["timing"] == {"agent_total_ms": 10, "compose_ms": 4}
    assert result["evidence_chain"]["steps"][0]["label"] == "精排证据"
    assert "short_answer" not in result
    assert "detail_answer" not in result


def test_evidence_chain_steps_keeps_known_tool_calls_and_counts() -> None:
    steps = evidence_chain_steps(
        [
            {"round": 1, "name": "plan_queries", "result": {"queries": ["alpha", "beta"]}},
            {"round": 2, "name": "retrieve", "result": {"evidence": [{"source_path": "a.md"}]}},
            {"round": 3, "name": "unknown_debug", "result": {"count": 99}},
            {"round": 4, "name": "compose_requested_tool", "result": {"count": 2}},
        ]
    )

    assert [step["name"] for step in steps] == ["plan_queries", "retrieve", "compose_requested_tool"]
    assert [step["label"] for step in steps] == ["规划检索词", "召回证据", "执行最终回答模型请求的工具"]
    assert [step["count"] for step in steps] == [2, 1, 2]


def test_citation_evidence_items_prefers_citations_and_falls_back_to_hits() -> None:
    hit = _hit("docs/spec.md", "L3-L5")
    citations = [{"source_path": "cited.md", "span": "L1", "evidence_type": "doc", "summary": "Cited"}]

    assert citation_evidence_items(citations, [hit]) == citations

    fallback = citation_evidence_items([], [hit])

    assert fallback == [
        {
            "source_path": "docs/spec.md",
            "span": "L3-L5",
            "evidence_type": "doc",
            "summary": "Evidence summary",
        }
    ]


def test_split_answer_for_display_builds_evidence_chain() -> None:
    hit = _hit("docs/spec.md", "L3-L5")
    display = split_answer_for_display(
        "Answer",
        [{"source_path": "docs/spec.md", "span": "L3-L5", "evidence_type": "doc", "summary": "Evidence summary"}],
        [hit],
        [{"round": 1, "name": "rank_evidence", "result": {"count": 1}}],
    )

    chain = display["evidence_chain"]

    assert chain["summary"] == "共执行 1 个检索/验证步骤，命中 1 条证据，形成 1 条引用。"
    assert chain["steps"][0]["label"] == "精排证据"
    assert chain["citations"][0]["source_path"] == "docs/spec.md"
    assert "short_answer" not in display
    assert "detail_answer" not in display


def test_evidence_chain_summary_without_evidence() -> None:
    assert evidence_chain_summary([], [], [{"name": "plan_queries"}]) == "共执行 1 个步骤，但没有形成可引用证据。"
