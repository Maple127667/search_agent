from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .agent_protocol import AGENT_TOOL_NAMES, append_tool_call
from .retrieval import SearchHit
from .web_search import WebSearchResult


@dataclass(slots=True)
class AgentToolState:
    hits: list[SearchHit]
    coverage: dict[str, Any]
    candidate_files: list[dict[str, Any]]
    candidate_source_paths: list[str]
    high_value_candidate_sources: list[str]
    file_mirror_evidence: list[dict[str, Any]]

    def replace(self, **updates: Any) -> "AgentToolState":
        values = {
            "hits": self.hits,
            "coverage": self.coverage,
            "candidate_files": self.candidate_files,
            "candidate_source_paths": self.candidate_source_paths,
            "high_value_candidate_sources": self.high_value_candidate_sources,
            "file_mirror_evidence": self.file_mirror_evidence,
        }
        values.update(updates)
        return AgentToolState(**values)


@dataclass(slots=True)
class AgentToolRoundResult:
    state: AgentToolState
    executed: bool
    added_evidence: bool
    stop: bool
    web_results: list[WebSearchResult]


@dataclass(slots=True)
class AgentToolLoopResult:
    state: AgentToolState
    rounds: int
    stopped: bool
    budget_reached: bool
    web_results: list[WebSearchResult]
    last_round: AgentToolRoundResult | None = None


@dataclass(slots=True)
class EvidenceCollectionResult:
    merged: dict[str, SearchHit]
    candidate_files: list[dict[str, Any]]
    file_mirror_evidence: list[dict[str, Any]]
    collector_batches: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    collection_elapsed_ms: int
    collector_sum_ms: int


@dataclass(slots=True)
class AgentPlanningResult:
    display_question: str
    question: str
    context_prompt: str
    context_hits: list[SearchHit]
    analysis: dict[str, Any]
    project_map: dict[str, Any]
    queries: list[str]
    web_results: list[WebSearchResult]
    initial_tool_decision: dict[str, Any]


@dataclass(slots=True)
class AgentAnswerPreparation:
    verification: dict[str, Any]
    read_only_checks: dict[str, Any]


@dataclass(slots=True)
class AgentComposeResult:
    answer_text: str
    state: AgentToolState
    web_results: list[WebSearchResult]
    elapsed_ms: int


@dataclass(slots=True)
class AgentToolExecutionResult:
    hits: list[SearchHit]
    files: list[dict[str, Any]]
    web_results: list[WebSearchResult]
    summary: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AgentToolContext:
    root: Path
    question: str
    analysis: dict[str, Any]
    limit: int
    source_root: Path | None = None
    web_search_client: Any | None = None


@dataclass(slots=True)
class AgentToolExecutor:
    collect_evidence: Callable[[list[str]], tuple[list[SearchHit], list[dict[str, Any]], dict[str, Any]]]
    resolve_file_mirrors: Callable[[list[str], str], tuple[list[dict[str, Any]], list[str]]]
    read_source_files: Callable[[list[str], str], tuple[list[SearchHit], list[dict[str, Any]]]]
    search_query: Callable[[str], tuple[list[SearchHit], dict[str, Any]]]
    web_search: Callable[[list[str]], tuple[list[WebSearchResult], dict[str, Any]]]
    merge_candidates: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
    read_file_mirrors: Callable[[list[dict[str, Any]]], tuple[list[SearchHit], list[dict[str, Any]]]]
    dedupe_web_results: Callable[[list[WebSearchResult]], list[WebSearchResult]]
    web_result_preview: Callable[[WebSearchResult], dict[str, Any]]
    evidence_preview: Callable[[SearchHit], dict[str, Any]]

    def execute(
        self,
        requests: list[dict[str, Any]],
        *,
        collect_fallback_queries: list[str],
    ) -> AgentToolExecutionResult:
        candidates: list[dict[str, Any]] = []
        unresolved: list[str] = []
        hits: list[SearchHit] = []
        web_results: list[WebSearchResult] = []
        collected_files: list[dict[str, Any]] = []
        collection_executions: list[dict[str, Any]] = []
        search_executions: list[dict[str, Any]] = []
        web_search_executions: list[dict[str, Any]] = []
        source_file_records: list[dict[str, Any]] = []

        for request in requests:
            tool = request.get("tool")
            if tool == "collect_evidence":
                requested_queries = _string_list(request.get("queries"))
                collected_hits, file_records, execution = self.collect_evidence(requested_queries or collect_fallback_queries)
                hits.extend(collected_hits)
                collected_files.extend(file_records)
                collection_executions.append(execution)
            elif tool == "read_file_mirrors":
                found, missing = self.resolve_file_mirrors(
                    _string_list(request.get("paths")),
                    str(request.get("reason") or ""),
                )
                candidates.extend(found)
                unresolved.extend(missing)
            elif tool == "read_source_files":
                source_hits, records = self.read_source_files(
                    _string_list(request.get("paths")),
                    str(request.get("reason") or ""),
                )
                hits.extend(source_hits)
                source_file_records.extend(records)
            elif tool == "search_queries":
                for query in _string_list(request.get("queries")):
                    query_hits, execution = self.search_query(query)
                    hits.extend(query_hits)
                    search_executions.append(execution)
            elif tool == "web_search":
                found, execution = self.web_search(_string_list(request.get("queries")))
                web_results.extend(found)
                web_search_executions.append(execution)

        candidates = self.merge_candidates(candidates)
        mirror_hits, files = self.read_file_mirrors(candidates)
        hits.extend(mirror_hits)
        files = merge_file_evidence_records(collected_files, files)
        web_results = self.dedupe_web_results(web_results)
        summary = build_tool_execution_summary(
            requests=requests,
            candidates=candidates,
            unresolved_paths=unresolved,
            collections=collection_executions,
            searches=search_executions,
            web_searches=web_search_executions,
            source_files=source_file_records,
            files=files,
            web_results=web_results,
            hits=hits,
            web_result_preview=self.web_result_preview,
            evidence_preview=self.evidence_preview,
        )
        return AgentToolExecutionResult(hits=hits, files=files, web_results=web_results, summary=summary)


def append_agent_tool_request(
    tool_calls: list[dict[str, Any]],
    *,
    name: str,
    round_index: int,
    decision: dict[str, Any],
) -> None:
    append_tool_call(
        tool_calls,
        name,
        {"round": round_index, "available_tools": AGENT_TOOL_NAMES},
        decision,
    )


def append_agent_tool_stop(
    tool_calls: list[dict[str, Any]],
    *,
    name: str,
    round_index: int,
    reason: str,
    extra: dict[str, Any] | None = None,
) -> None:
    result = {"reason": reason}
    if extra:
        result.update(extra)
    append_tool_call(tool_calls, name, {"round": round_index}, result)


def stopped_tool_round(state: AgentToolState, *, executed: bool = False) -> AgentToolRoundResult:
    return AgentToolRoundResult(state=state, executed=executed, added_evidence=False, stop=True, web_results=[])


def run_agent_tool_loop(
    *,
    initial_state: AgentToolState,
    max_rounds: int,
    decide: Callable[[AgentToolState, int], dict[str, Any]],
    execute_round: Callable[[AgentToolState, dict[str, Any], set[tuple[str, tuple[str, ...]]], int], AgentToolRoundResult],
    after_round: Callable[[AgentToolRoundResult, int], None] | None = None,
    on_budget_reached: Callable[[AgentToolState, int], None] | None = None,
    stop_on_empty_decision: bool = False,
) -> AgentToolLoopResult:
    state = initial_state
    seen_requests: set[tuple[str, tuple[str, ...]]] = set()
    web_results: list[WebSearchResult] = []
    last_round: AgentToolRoundResult | None = None
    rounds = 0
    if max_rounds <= 0:
        return AgentToolLoopResult(state=state, rounds=0, stopped=True, budget_reached=False, web_results=[])

    for round_index in range(1, max_rounds + 1):
        decision = decide(state, round_index)
        if stop_on_empty_decision and not decision:
            return AgentToolLoopResult(
                state=state,
                rounds=rounds,
                stopped=True,
                budget_reached=False,
                web_results=web_results,
                last_round=last_round,
            )
        rounds = round_index
        last_round = execute_round(state, decision, seen_requests, round_index)
        web_results.extend(last_round.web_results)
        state = last_round.state
        if after_round:
            after_round(last_round, round_index)
        if last_round.stop:
            return AgentToolLoopResult(
                state=state,
                rounds=rounds,
                stopped=True,
                budget_reached=False,
                web_results=web_results,
                last_round=last_round,
            )

    if on_budget_reached:
        on_budget_reached(state, rounds)
    return AgentToolLoopResult(
        state=state,
        rounds=rounds,
        stopped=False,
        budget_reached=True,
        web_results=web_results,
        last_round=last_round,
    )


def merge_file_evidence_records(base: list[dict[str, Any]], additions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in [*base, *additions]:
        if not isinstance(item, dict):
            continue
        source_path = str(item.get("source_path") or "")
        if not source_path:
            continue
        current = grouped.get(source_path)
        if current is None or float(item.get("confidence") or 0) >= float(current.get("confidence") or 0):
            grouped[source_path] = item
    return sorted(grouped.values(), key=lambda item: float(item.get("confidence") or 0), reverse=True)


def build_tool_execution_summary(
    *,
    requests: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    unresolved_paths: list[str],
    collections: list[dict[str, Any]],
    searches: list[dict[str, Any]],
    web_searches: list[dict[str, Any]],
    source_files: list[dict[str, Any]],
    files: list[dict[str, Any]],
    web_results: list[WebSearchResult],
    hits: list[SearchHit],
    web_result_preview: Callable[[WebSearchResult], dict[str, Any]],
    evidence_preview: Callable[[SearchHit], dict[str, Any]],
) -> dict[str, Any]:
    return {
        "tools": sorted({str(request.get("tool") or "") for request in requests}),
        "requested_paths": [path for request in requests for path in _string_list(request.get("paths"))],
        "requested_queries": [query for request in requests for query in _string_list(request.get("queries"))],
        "resolved_count": len(candidates),
        "unresolved_paths": unresolved_paths[:20],
        "collections": collections,
        "searches": searches,
        "web_searches": web_searches,
        "source_files": source_files[:20],
        "files": files[:20],
        "web_results": [web_result_preview(item) for item in web_results[:8]],
        "evidence": [evidence_preview(hit) for hit in hits[:10]],
    }


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
