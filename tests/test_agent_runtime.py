from search_agent.agent_runtime import (
    AgentToolExecutor,
    AgentToolExecutionResult,
    AgentToolLoopResult,
    AgentToolRoundResult,
    AgentToolState,
    AgentToolStateMergeHooks,
    append_agent_tool_request,
    append_agent_tool_stop,
    apply_tool_execution_to_state,
    build_tool_execution_summary,
    collector_batches_from_execution_summary,
    evidence_collection_from_tool_execution,
    merge_hits_by_chunk,
    merge_file_evidence_records,
    run_agent_tool_loop,
    stopped_tool_round,
    tool_execution_has_new_evidence,
)
from search_agent.retrieval import SearchHit
from search_agent.web_search import WebSearchResult


def _state(label: str = "initial") -> AgentToolState:
    return AgentToolState(
        hits=[],
        coverage={"label": label},
        candidate_files=[],
        candidate_source_paths=[],
        high_value_candidate_sources=[],
        file_mirror_evidence=[],
    )


def _hit(chunk_id: str, source_path: str, *, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span="L1",
        text=f"{source_path} evidence",
        summary=source_path,
        tags=[],
        evidence_type="doc",
        score=score,
        reason="test",
    )


def test_agent_runtime_appends_tool_request_event() -> None:
    calls: list[dict] = []
    decision = {"needs_tools": True, "tool_requests": [{"tool": "search_queries", "queries": ["alpha"]}]}

    append_agent_tool_request(calls, name="llm_tool_request", round_index=2, decision=decision)

    assert calls == [
        {
            "round": 0,
            "name": "llm_tool_request",
            "args": {
                "round": 2,
                "available_tools": ["collect_evidence", "search_queries", "read_file_mirrors", "read_source_files", "web_search"],
            },
            "result": decision,
        }
    ]


def test_agent_runtime_stop_event_and_result_shape() -> None:
    calls: list[dict] = []
    state = AgentToolState(
        hits=[],
        coverage={"should_continue": False},
        candidate_files=[],
        candidate_source_paths=[],
        high_value_candidate_sources=[],
        file_mirror_evidence=[],
    )

    append_agent_tool_stop(
        calls,
        name="llm_tool_request_stop",
        round_index=3,
        reason="repeated_tool_request",
        extra={"request_key": ["search_queries", ["alpha"]]},
    )
    result = stopped_tool_round(state, executed=True)

    assert calls[0]["name"] == "llm_tool_request_stop"
    assert calls[0]["result"]["reason"] == "repeated_tool_request"
    assert result.state is state
    assert result.executed is True
    assert result.added_evidence is False
    assert result.stop is True
    assert result.web_results == []


def test_agent_tool_state_replace_returns_updated_copy() -> None:
    original = _state()
    updated = original.replace(coverage={"label": "updated"}, candidate_source_paths=["doc.md"])

    assert updated is not original
    assert original.coverage == {"label": "initial"}
    assert original.candidate_source_paths == []
    assert updated.coverage == {"label": "updated"}
    assert updated.candidate_source_paths == ["doc.md"]
    assert updated.hits is original.hits


def test_runtime_merges_file_evidence_by_source_and_confidence() -> None:
    merged = merge_file_evidence_records(
        [
            {"source_path": "a.md", "confidence": 20, "summary": "weak"},
            {"source_path": "b.md", "confidence": 90, "summary": "strong"},
        ],
        [
            {"source_path": "a.md", "confidence": 80, "summary": "better"},
            {"source_path": "", "confidence": 100, "summary": "ignored"},
        ],
    )

    assert merged == [
        {"source_path": "b.md", "confidence": 90, "summary": "strong"},
        {"source_path": "a.md", "confidence": 80, "summary": "better"},
    ]


def test_runtime_merges_hits_by_chunk_preferring_higher_score() -> None:
    target = {
        "same": _hit("same", "old.md", score=20),
        "keep": _hit("keep", "keep.md", score=90),
    }

    merge_hits_by_chunk(target, [_hit("same", "new.md", score=80), _hit("low", "low.md", score=10)])
    merge_hits_by_chunk(target, [_hit("keep", "worse.md", score=1)])

    assert target["same"].source_path == "new.md"
    assert target["keep"].source_path == "keep.md"
    assert target["low"].source_path == "low.md"


def test_runtime_merge_hits_by_chunk_can_replace_on_equal_score() -> None:
    target = {"same": _hit("same", "old.md", score=20)}

    merge_hits_by_chunk(target, [_hit("same", "ignored.md", score=20)])
    assert target["same"].source_path == "old.md"

    merge_hits_by_chunk(target, [_hit("same", "replacement.md", score=20)], replace_on_equal=True)
    assert target["same"].source_path == "replacement.md"


def test_runtime_applies_tool_execution_to_state_and_updates_candidate_metadata() -> None:
    state = AgentToolState(
        hits=[],
        coverage={},
        candidate_files=[{"source_path": "base.md", "confidence": 20}],
        candidate_source_paths=["base.md"],
        high_value_candidate_sources=[],
        file_mirror_evidence=[{"source_path": "base.md", "confidence": 20}],
    )
    merged: dict[str, SearchHit] = {"old": _hit("old", "old.md", score=10)}
    execution = AgentToolExecutionResult(
        hits=[_hit("old", "new.md", score=99), _hit("fresh", "fresh.md", score=50)],
        files=[
            {"source_path": "base.md", "confidence": 80, "evidence_type": "doc"},
            {"source_path": "fresh.md", "confidence": 70, "evidence_type": "doc"},
        ],
        web_results=[],
        summary={},
    )

    updated = apply_tool_execution_to_state(
        state,
        execution,
        merged,
        hooks=AgentToolStateMergeHooks(
            merge_candidate_files=lambda base, additions: sorted(
                [*additions, *base],
                key=lambda item: str(item.get("source_path") or ""),
            ),
            candidate_source_paths=lambda files: [str(item.get("source_path") or "") for item in files],
            high_value_candidate_sources=lambda files: [
                str(item.get("source_path") or "")
                for item in files
                if str(item.get("evidence_type") or "") == "doc"
            ],
            dedupe_sources=lambda values: list(dict.fromkeys(value for value in values if value)),
        ),
    )

    assert merged["old"].source_path == "new.md"
    assert merged["fresh"].source_path == "fresh.md"
    assert updated.candidate_source_paths == ["base.md", "fresh.md", "new.md"]
    assert updated.high_value_candidate_sources == ["base.md", "fresh.md"]
    assert updated.file_mirror_evidence == [
        {"source_path": "base.md", "confidence": 80, "evidence_type": "doc"},
        {"source_path": "fresh.md", "confidence": 70, "evidence_type": "doc"},
    ]


def test_runtime_tool_execution_has_new_evidence_uses_hits_or_web_results() -> None:
    assert tool_execution_has_new_evidence(
        AgentToolExecutionResult(hits=[_hit("a", "a.md", score=1)], files=[], web_results=[], summary={})
    ) is True
    assert tool_execution_has_new_evidence(
        AgentToolExecutionResult(
            hits=[],
            files=[],
            web_results=[WebSearchResult(title="T", url="https://example.test", snippet="s")],
            summary={},
        )
    ) is True
    assert tool_execution_has_new_evidence(
        AgentToolExecutionResult(hits=[], files=[{"source_path": "a.md"}], web_results=[], summary={})
    ) is False


def test_runtime_extracts_collector_batches_from_execution_summary() -> None:
    batches = collector_batches_from_execution_summary(
        {
            "collections": [
                {"collectors": [{"collector": "fts", "elapsed_ms": 3}, {"collector": "tags", "elapsed_ms": 5}]},
                {"collectors": ["bad", {"collector": "mirror", "elapsed_ms": 7}]},
                "bad-collection",
            ]
        }
    )

    assert batches == [
        {"collector": "fts", "elapsed_ms": 3},
        {"collector": "tags", "elapsed_ms": 5},
        {"collector": "mirror", "elapsed_ms": 7},
    ]


def test_runtime_builds_evidence_collection_from_tool_execution() -> None:
    context = [_hit("same", "context.md", score=10), _hit("context", "only-context.md", score=20)]
    execution = AgentToolExecutionResult(
        hits=[_hit("same", "execution.md", score=80), _hit("fresh", "fresh.md", score=50)],
        files=[{"source_path": "fresh.md", "confidence": 60}],
        web_results=[WebSearchResult(title="T", url="https://example.test", snippet="s")],
        summary={"collections": [{"collectors": [{"collector": "fts", "elapsed_ms": 11}]}]},
    )

    collection = evidence_collection_from_tool_execution(
        context_hits=context,
        execution=execution,
        collection_elapsed_ms=123,
        merge_candidate_files=lambda base, additions: [*base, *additions, {"source_path": "added-by-hook"}],
    )

    assert collection.merged["same"].source_path == "execution.md"
    assert collection.merged["context"].source_path == "only-context.md"
    assert collection.merged["fresh"].source_path == "fresh.md"
    assert collection.candidate_files == [{"source_path": "fresh.md", "confidence": 60}, {"source_path": "added-by-hook"}]
    assert collection.file_mirror_evidence == [{"source_path": "fresh.md", "confidence": 60}]
    assert collection.collector_batches == [{"collector": "fts", "elapsed_ms": 11}]
    assert collection.collection_elapsed_ms == 123
    assert collection.collector_sum_ms == 11


def test_runtime_builds_tool_execution_summary() -> None:
    hit = SearchHit(
        chunk_id="chunk_1",
        source_path="doc.md",
        normalized_path="doc.md.md",
        span="L1-L2",
        text="needle text",
        summary="needle",
        tags=["tag"],
        evidence_type="doc",
        score=42,
        reason="test",
    )
    web = WebSearchResult(title="Title", url="https://example.test", snippet="Snippet")

    summary = build_tool_execution_summary(
        requests=[
            {"tool": "search_queries", "queries": ["alpha"]},
            {"tool": "read_file_mirrors", "paths": ["doc.md"]},
        ],
        candidates=[{"source_path": "doc.md"}],
        unresolved_paths=["missing.md"],
        collections=[{"collector_count": 1}],
        searches=[{"query": "alpha"}],
        web_searches=[{"status": "ok"}],
        source_files=[{"source_path": "live.py"}],
        files=[{"source_path": "doc.md"}],
        web_results=[web],
        hits=[hit],
        web_result_preview=lambda item: {"title": item.title, "url": item.url},
        evidence_preview=lambda item: {"chunk_id": item.chunk_id, "source_path": item.source_path},
    )

    assert summary["tools"] == ["read_file_mirrors", "search_queries"]
    assert summary["requested_queries"] == ["alpha"]
    assert summary["requested_paths"] == ["doc.md"]
    assert summary["resolved_count"] == 1
    assert summary["unresolved_paths"] == ["missing.md"]
    assert summary["web_results"] == [{"title": "Title", "url": "https://example.test"}]
    assert summary["evidence"] == [{"chunk_id": "chunk_1", "source_path": "doc.md"}]


def test_agent_tool_executor_dispatches_callbacks_and_builds_summary() -> None:
    hit_collect = SearchHit(
        chunk_id="collect",
        source_path="collect.md",
        normalized_path="collect.md.md",
        span="L1",
        text="collect evidence",
        summary="collect",
        tags=[],
        evidence_type="doc",
        score=80,
        reason="collect",
    )
    hit_search = SearchHit(
        chunk_id="search",
        source_path="search.md",
        normalized_path="search.md.md",
        span="L2",
        text="search evidence",
        summary="search",
        tags=[],
        evidence_type="doc",
        score=70,
        reason="search",
    )
    hit_mirror = SearchHit(
        chunk_id="mirror",
        source_path="mirror.md",
        normalized_path="mirror.md.md",
        span="file_mirror",
        text="mirror evidence",
        summary="mirror",
        tags=["file_mirror"],
        evidence_type="doc",
        score=90,
        reason="mirror",
    )
    web = WebSearchResult(title="Web", url="https://example.test/web", snippet="web")
    calls: list[tuple[str, object]] = []

    executor = AgentToolExecutor(
        collect_evidence=lambda queries: (
            calls.append(("collect", queries)) or [hit_collect],
            [{"source_path": "collect.md", "confidence": 50}],
            {"queries": queries, "collector_count": 1},
        ),
        resolve_file_mirrors=lambda paths, reason: (
            calls.append(("resolve", (paths, reason))) or [{"source_path": "mirror.md", "confidence": 80}],
            [],
        ),
        read_source_files=lambda paths, reason: (
            calls.append(("source", (paths, reason))) or [],
            [{"source_path": "live.py", "status": "read"}],
        ),
        search_query=lambda query: (calls.append(("search", query)) or [hit_search], {"query": query, "accepted_hit_count": 1}),
        web_search=lambda queries: (calls.append(("web", queries)) or [web], {"queries": queries, "status": "ok"}),
        merge_candidates=lambda candidates: candidates,
        read_file_mirrors=lambda candidates: (calls.append(("mirrors", candidates)) or [hit_mirror], candidates),
        dedupe_web_results=lambda results: results,
        web_result_preview=lambda item: {"title": item.title},
        evidence_preview=lambda item: {"chunk_id": item.chunk_id},
    )

    result = executor.execute(
        [
            {"tool": "collect_evidence", "queries": []},
            {"tool": "read_file_mirrors", "paths": ["mirror.md"], "reason": "need mirror"},
            {"tool": "read_source_files", "paths": ["live.py"], "reason": "need source"},
            {"tool": "search_queries", "queries": ["needle"]},
            {"tool": "web_search", "queries": ["public needle"]},
        ],
        collect_fallback_queries=["fallback"],
    )

    assert ("collect", ["fallback"]) in calls
    assert ("resolve", (["mirror.md"], "need mirror")) in calls
    assert ("source", (["live.py"], "need source")) in calls
    assert ("search", "needle") in calls
    assert ("web", ["public needle"]) in calls
    assert [hit.chunk_id for hit in result.hits] == ["collect", "search", "mirror"]
    assert result.files == [{"source_path": "mirror.md", "confidence": 80}, {"source_path": "collect.md", "confidence": 50}]
    assert result.web_results == [web]
    assert result.summary["tools"] == ["collect_evidence", "read_file_mirrors", "read_source_files", "search_queries", "web_search"]
    assert result.summary["source_files"] == [{"source_path": "live.py", "status": "read"}]


def test_agent_tool_loop_runs_decision_rounds_until_stop() -> None:
    decisions: list[int] = []
    executions: list[tuple[int, dict]] = []
    after_rounds: list[int] = []
    web = WebSearchResult(title="Tool web", url="https://example.test", snippet="snippet")

    def decide(state: AgentToolState, round_index: int) -> dict:
        decisions.append(round_index)
        return {"round": round_index, "state": state.coverage["label"]}

    def execute_round(
        state: AgentToolState,
        decision: dict,
        seen_requests: set[tuple[str, tuple[str, ...]]],
        round_index: int,
    ) -> AgentToolRoundResult:
        executions.append((round_index, decision))
        seen_requests.add(("round", (str(round_index),)))
        return AgentToolRoundResult(
            state=_state(f"round-{round_index}"),
            executed=True,
            added_evidence=True,
            stop=round_index == 2,
            web_results=[web] if round_index == 1 else [],
        )

    result = run_agent_tool_loop(
        initial_state=_state(),
        max_rounds=4,
        decide=decide,
        execute_round=execute_round,
        after_round=lambda round_result, round_index: after_rounds.append(round_index),
    )

    assert isinstance(result, AgentToolLoopResult)
    assert decisions == [1, 2]
    assert executions[0] == (1, {"round": 1, "state": "initial"})
    assert executions[1] == (2, {"round": 2, "state": "round-1"})
    assert after_rounds == [1, 2]
    assert result.stopped is True
    assert result.budget_reached is False
    assert result.rounds == 2
    assert result.state.coverage["label"] == "round-2"
    assert result.web_results == [web]


def test_agent_tool_loop_reports_budget_reached() -> None:
    budget_events: list[tuple[str, int]] = []

    def execute_round(
        state: AgentToolState,
        decision: dict,
        seen_requests: set[tuple[str, tuple[str, ...]]],
        round_index: int,
    ) -> AgentToolRoundResult:
        return AgentToolRoundResult(
            state=_state(f"round-{round_index}"),
            executed=True,
            added_evidence=True,
            stop=False,
            web_results=[],
        )

    result = run_agent_tool_loop(
        initial_state=_state(),
        max_rounds=2,
        decide=lambda state, round_index: {"tool_requests": [{"tool": "search_queries", "queries": [str(round_index)]}]},
        execute_round=execute_round,
        on_budget_reached=lambda state, rounds: budget_events.append((state.coverage["label"], rounds)),
    )

    assert result.stopped is False
    assert result.budget_reached is True
    assert result.rounds == 2
    assert budget_events == [("round-2", 2)]


def test_agent_tool_loop_can_stop_before_empty_decision() -> None:
    executed = False

    def execute_round(
        state: AgentToolState,
        decision: dict,
        seen_requests: set[tuple[str, tuple[str, ...]]],
        round_index: int,
    ) -> AgentToolRoundResult:
        nonlocal executed
        executed = True
        return stopped_tool_round(state)

    result = run_agent_tool_loop(
        initial_state=_state(),
        max_rounds=3,
        decide=lambda state, round_index: {},
        execute_round=execute_round,
        stop_on_empty_decision=True,
    )

    assert executed is False
    assert result.stopped is True
    assert result.rounds == 0
