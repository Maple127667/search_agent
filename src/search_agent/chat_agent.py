from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable
import json
import re
import sqlite3
import time

from .agent_protocol import (
    AGENT_TOOL_NAMES,
    ENTRY_TOOL_NAMES,
    agent_tool_request_key as _llm_tool_request_key,
    agent_tool_protocol_text as _agent_tool_protocol_text,
    agent_tool_response_format as _agent_tool_response_format,
    agent_tool_specs as _agent_tool_specs,
    append_entry_tool_executed as _append_entry_tool_executed,
    append_tool_call as _append_tool_call,
    clean_tool_requested_path as _clean_tool_requested_path,
    compose_answer_system_prompt as _compose_answer_system_prompt,
    entry_for_action as _entry_for_action,
    entry_intent_for_action as _entry_intent_for_action,
    entry_tool_request_payload as _entry_tool_request_payload,
    parse_agent_tool_requests as _llm_tool_requests,
    redact_args as _redact_args,
    renumber_tool_calls as _renumber_tool_calls,
    tool_result as _tool_result,
    tool_request_from_text as _tool_request_from_text,
)
from .agent_core.entry_router import route_entry_with_llm as _route_entry_with_llm
from .agent_core.entry_heuristics import (
    EntryHeuristicHooks,
    coerce_plan as _core_coerce_plan,
    conversation_system_prompt as _core_conversation_system_prompt,
    fallback_conversation_response as _core_fallback_conversation_response,
    heuristic_plan as _core_heuristic_plan,
)
from .agent_core.evidence_gate import (
    EvidenceGateSignals,
    decide_evidence_gate as _decide_evidence_gate,
    evidence_gate_threshold as _core_evidence_gate_threshold,
)
from .agent_core.evidence_ranking import (
    EvidenceRankingOptions,
    EvidenceRankingPredicates,
    adaptive_evidence_limit as _core_adaptive_evidence_limit,
    cap_low_value_duplicates as _core_cap_low_value_duplicates,
    diverse_source_hits as _core_diverse_source_hits,
    gate_ranked_evidence as _core_gate_ranked_evidence,
    rank_evidence as _core_rank_evidence,
)
from .agent_core.coverage_gate import (
    CoverageSignals,
    FocusQuality,
    decide_coverage as _decide_coverage,
)
from .agent_core.compose_context import (
    ComposeEvidenceOptions,
    compose_local_evidence_payload as _core_compose_local_evidence_payload,
)
from .agent_core.compose_answer import build_compose_answer_messages as _build_compose_answer_messages
from .agent_core.collector_runtime import (
    collector_batch_result as _collector_batch_result,
    elapsed_ms as _elapsed_ms,
    parallel_retrieve_queries as _core_parallel_retrieve_queries,
    run_parallel_read_collectors as _core_run_parallel_read_collectors,
)
from .agent_core.collector_scoring import (
    CollectorScoringPredicates,
    CollectorScoringSignals,
    collector_score_hit as _core_collector_score_hit,
    file_candidate_threshold as _core_file_candidate_threshold,
    gate_query_hits_by_file as _core_gate_query_hits_by_file,
    score_collected_hits as _core_score_collected_hits,
    with_collector_score as _core_with_collector_score,
)
from .agent_core.candidate_files import (
    CandidateConfidenceInputs,
    build_candidate_file_hits as _core_build_candidate_file_hits,
    candidate_source_paths as _candidate_source_paths,
    high_value_candidate_sources as _high_value_candidate_sources,
    merge_candidate_files as _merge_candidate_files,
    merge_query_file_candidates as _merge_query_file_candidates,
    with_candidate_confidence as _core_with_candidate_confidence,
)
from .agent_core.candidate_inspection import inspect_candidate_files as _core_inspect_candidate_files
from .agent_core.conversation_context import (
    context_has_citations as _context_has_citations,
    contextualize_question as _contextualize_question,
    contextualized_retrieval_question as _contextualized_retrieval_question,
    history_context as _history_context,
    looks_like_question_or_file_request as _looks_like_question_or_file_request,
)
from .agent_core.count_aggregation import (
    aggregate_count as _core_aggregate_count,
    aggregate_week_count as _core_aggregate_week_count,
    looks_like_week_count_question as _core_looks_like_week_count_question,
    week_markers as _core_week_markers,
)
from .agent_core.answer_planning import (
    AnalysisSignals,
    analyze_question as _core_analyze_question,
    bootstrap_agent as _core_bootstrap_agent,
    default_coverage_mode as _core_default_coverage_mode,
    normalize_analysis_payload as _core_normalize_analysis_payload,
    plan_queries as _core_plan_queries,
)
from .agent_core.answer_preparation import (
    ReadOnlyValidationSignals,
    evidence_preview as _core_evidence_preview,
    hits_result as _core_hits_result,
    read_evidence_limit as _core_read_evidence_limit,
    read_only_validation_terms as _core_read_only_validation_terms,
    should_run_read_only_validation as _core_should_run_read_only_validation,
    verify_evidence as _core_verify_evidence,
    web_result_preview as _core_web_result_preview,
)
from .agent_core.answer_output import (
    build_answer_result as _core_build_answer_result,
    citations_from_hits as _core_citations_from_hits,
)
from .agent_core.direct_retrieval import execute_direct_retrieval as _execute_direct_retrieval
from .agent_core.fallback_answer import (
    asks_definition_location as _core_asks_definition_location,
    asks_code_snippet as _asks_code_snippet,
    asks_location as _core_asks_location,
    asks_reference_location as _core_asks_reference_location,
    code_fence_language as _code_fence_language,
    column_has_numeric_values as _core_column_has_numeric_values,
    compose_count_fallback as _core_compose_count_fallback,
    compose_direct_table_fallback as _core_compose_direct_table_fallback,
    compose_fallback_answer as _core_compose_fallback_answer,
    compose_file_inventory_fallback as _core_compose_file_inventory_fallback,
    compose_line_range_fallback as _core_compose_line_range_fallback,
    compose_symbol_inventory_fallback as _core_compose_symbol_inventory_fallback,
    extract_markdown_table_aggregate_answer as _core_extract_markdown_table_aggregate_answer,
    extract_markdown_table_answer as _core_extract_markdown_table_answer,
    extract_markdown_table_row_count_answer as _core_extract_markdown_table_row_count_answer,
    fallback_code_snippet as _fallback_code_snippet,
    fallback_comparison_answer as _core_fallback_comparison_answer,
    fallback_config_answer as _core_fallback_config_answer,
    fallback_direct_answer as _core_fallback_direct_answer,
    FallbackAnswerHooks,
    fallback_hit_location as _core_fallback_hit_location,
    fallback_reference_location as _core_fallback_reference_location,
    fallback_symbol_location as _core_fallback_symbol_location,
    format_table_number as _core_format_table_number,
    hit_has_reference_line as _core_hit_has_reference_line,
    is_definition_line as _core_is_definition_line,
    is_import_only_line as _core_is_import_only_line,
    is_manifest_like_hit as _is_manifest_like_hit,
    looks_like_table_aggregate_question as _core_looks_like_table_aggregate_question,
    markdown_table_rows as _core_markdown_table_rows,
    markdown_tables as _core_markdown_tables,
    matches_table_header_term as _core_matches_table_header_term,
    parse_table_number as _core_parse_table_number,
    reference_lines as _core_reference_lines,
    reference_terms as _core_reference_terms,
    table_aggregate_mode as _core_table_aggregate_mode,
    table_row_filter_terms as _core_table_row_filter_terms,
    table_row_label_parts as _core_table_row_label_parts,
)
from .agent_core.file_evidence import (
    best_markdown_page_span as _best_markdown_page_span,
    select_file_evidence_text as _select_file_evidence_text,
)
from .agent_core.file_mirror_reader import read_file_mirrors as _core_read_file_mirrors
from .agent_core.focus_terms import (
    cjk_entity_candidates as _core_cjk_entity_candidates,
    cjk_phrase_queries as _core_cjk_phrase_queries,
    dynamic_focus_candidates as _core_dynamic_focus_candidates,
    dynamic_focus_terms as _core_dynamic_focus_terms,
    exact_token_queries as _core_exact_token_queries,
    fallback_focus_terms as _core_fallback_focus_terms,
    focus_terms as _core_focus_terms,
    metadata_focus_stats as _core_metadata_focus_stats,
    normalize_focus_term as _core_normalize_focus_term,
    term_in_hit as _core_term_in_hit,
    term_specificity_score as _core_term_specificity_score,
)
from .agent_core.inventory_aggregation import (
    aggregate_file_inventory as _core_aggregate_file_inventory,
    aggregate_symbol_inventory as _core_aggregate_symbol_inventory,
    inventory_all_chunks as _core_inventory_all_chunks,
    inventory_scan as _core_inventory_scan,
    row_to_search_hit as _core_row_to_search_hit,
    symbol_inventory_source_patterns as _core_symbol_inventory_source_patterns,
)
from .agent_core.line_range import (
    aggregate_line_range as _core_aggregate_line_range,
    asks_line_range as _core_asks_line_range,
    parse_line_range_request as _core_parse_line_range_request,
    source_line_range_hit as _core_source_line_range_hit,
)
from .agent_core.local_evidence_probe import local_evidence_route_probe as _core_local_evidence_route_probe
from .agent_core.mentioned_files import (
    read_mentioned_files as _core_read_mentioned_files,
    read_mentioned_source_files as _core_read_mentioned_source_files,
    source_text_chunk as _core_source_text_chunk,
    source_text_chunks as _core_source_text_chunks,
)
from .agent_core.progress_trace import ToolProgressCallback, ToolProgressList
from .agent_core.project_map import (
    build_project_map as _core_build_project_map,
)
from .agent_core.query_planning import (
    cjk_overlap_ratio as _cjk_overlap_ratio,
    expand_queries as _core_expand_queries,
    knowledge_expansion_terms as _core_knowledge_expansion_terms,
    retrieval_query_terms as _retrieval_query_terms,
    term_in_text as _term_in_text,
)
from .agent_core.requested_files import candidate_files_for_requested_paths as _candidate_files_for_requested_paths
from .agent_core.read_only_validation import (
    run_read_only_validation as _core_run_read_only_validation,
)
from .agent_core.source_grep import (
    should_run_source_grep_after_retrieve as _core_should_run_source_grep_after_retrieve,
    should_scan_source_grep as _core_should_scan_source_grep,
    source_grep_evidence as _core_source_grep_evidence,
    source_grep_file_allowed as _source_grep_file_allowed,
    source_grep_path_filters as _source_grep_path_filters,
    source_newer_than_index as _source_newer_than_index,
    source_path_evidence_type as _source_path_evidence_type,
)
from .agent_core.source_file_reader import (
    read_source_files as _core_read_source_files,
    read_source_text as _core_read_source_text,
    resolve_source_file as _core_resolve_source_file,
)
from .agent_core.storage_executor import (
    execute_storage_action as _execute_storage_action,
    extract_secret as _extract_secret,
    memory_title as _memory_title,
    secret_name as _secret_name,
    secret_scope as _secret_scope,
)
from .agent_core.storage_intent import extract_query_expansion as _extract_query_expansion
from .agent_core.storage_plan import plan_storage as _core_plan_storage
from .agent_core.tool_loop_policy import (
    agent_tool_round_limit as _core_agent_tool_round_limit,
    supplement_round_limit as _core_supplement_round_limit,
)
from .agent_core.web_search_tools import (
    can_web_search_text as _core_can_web_search_text,
    dedupe_web_results as _core_dedupe_web_results,
    run_agent_web_search_tool as _core_run_agent_web_search_tool,
    web_expansion_terms as _core_web_expansion_terms,
    web_search_for_expansion as _core_web_search_for_expansion,
)
from .agent_runtime import (
    AgentAnswerPreparation,
    AgentComposeResult,
    AgentPlanningResult,
    AgentToolContext,
    AgentToolExecutor,
    AgentToolExecutionResult,
    AgentToolLoopResult,
    AgentToolRoundResult,
    AgentToolState,
    AgentToolStateMergeHooks,
    EvidenceCollectionResult,
    append_agent_tool_request,
    append_agent_tool_stop,
    apply_tool_execution_to_state,
    evidence_collection_from_tool_execution,
    merge_file_evidence_records as _merge_file_evidence_records,
    merge_hits_by_chunk as _merge_hits_by_chunk,
    run_agent_tool_loop,
    stopped_tool_round,
    tool_execution_has_new_evidence,
)
from .indexer import INDEX_FILENAME, build_index, inspect_path
from .llm import ChatClient
from .retrieval import SearchHit, retrieve
from .secrets import looks_like_secret
from .web_search import WebSearchClient, WebSearchResult


ENGLISH_QUERY_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "define",
    "defined",
    "definition",
    "does",
    "file",
    "for",
    "from",
    "give",
    "how",
    "in",
    "is",
    "line",
    "list",
    "of",
    "on",
    "show",
    "tell",
    "the",
    "to",
    "value",
    "what",
    "when",
    "where",
    "which",
    "with",
}

RETRIEVE_BATCH_TIMEOUT_SECONDS = 18
READ_COLLECTOR_TIMEOUT_SECONDS = 12
SOURCE_GREP_TIME_BUDGET_SECONDS = 8
SOURCE_GREP_FILE_BUDGET = 1200
FILE_MIRROR_DIRECT_CHAR_LIMIT = 80_000
FILE_MIRROR_FOCUSED_CHAR_BUDGET = 120_000
FILE_MIRROR_SEGMENT_CHARS = 8_000
@dataclass(frozen=True, slots=True)
class ChatResult:
    message: str
    action: str
    result: dict[str, Any]
    tool_calls: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "action": self.action,
            "result": self.result,
            "tool_calls": self.tool_calls,
        }


def chat(
    normalized_root: str | Path,
    message: str,
    *,
    source_root: str | Path | None = None,
    router_client: ChatClient | None = None,
    answer_client: ChatClient | None = None,
    web_search_client: WebSearchClient | None = None,
    storage_directory: str | None = None,
    history: list[dict[str, Any]] | None = None,
    limit: int = 8,
    progress_callback: ToolProgressCallback | None = None,
) -> ChatResult:
    message = message.strip()
    if not message:
        raise ValueError("message cannot be empty")
    conversation_context = _history_context(history or [])
    root = Path(normalized_root).resolve()
    source = Path(source_root).resolve() if source_root else None
    agent_client = router_client or answer_client
    route_probe: dict[str, Any] = {}
    heuristic_plan = _heuristic_plan(message)
    heuristic_action = str(heuristic_plan.get("action") or "conversation")
    if heuristic_action in {"save_secret", "save_file", "save_memory", "save_knowledge", "send_file", "search"}:
        raw_plan = heuristic_plan
    else:
        route_probe = _local_evidence_route_probe(root, message)
        if route_probe.get("should_answer"):
            raw_plan = {"action": "answer", "args": {"question": message}}
        elif agent_client:
            raw_plan = _route_entry_with_llm(agent_client, message, conversation_context=conversation_context or None) or heuristic_plan
        else:
            raw_plan = heuristic_plan
    plan = _coerce_plan(raw_plan, message)
    action = str(plan.get("action") or "answer")
    args = plan.get("args") if isinstance(plan.get("args"), dict) else {}
    if action == "conversation" and conversation_context and _context_has_citations(conversation_context) and _looks_like_question_or_file_request(message):
        action = "answer"
        args = {"question": message}
    if action == "conversation":
        if not route_probe:
            route_probe = _local_evidence_route_probe(root, message)
        if route_probe.get("should_answer"):
            action = "answer"
            args = {"question": message}
    tool_calls: list[dict[str, Any]] = ToolProgressList(progress_callback)
    tool_calls.append(
        {
            "round": 0,
            "name": "select_entry",
            "args": {"message": _redact_message_for_log(message)},
            "result": {"entry": _entry_for_action(action), "intent": _entry_intent_for_action(action), "action": action, "args": _redact_args(args)},
        }
    )
    if route_probe.get("should_answer"):
        tool_calls.append(
            {
                "round": len(tool_calls),
                "name": "entry_route_probe",
                "args": {"message": _redact_message_for_log(message)},
                "result": route_probe,
            }
        )
    tool_calls.append(
        {
            "round": len(tool_calls),
            "name": "agent_entry_tool_request",
            "args": {"available_tools": ENTRY_TOOL_NAMES},
            "result": _entry_tool_request_payload(action, args),
        }
    )
    storage_plan = (
        _plan_storage(action, args, message, client=agent_client, preferred_category=storage_directory)
        if action in {"save_secret", "save_file", "save_memory", "save_knowledge"}
        else {}
    )
    if storage_plan:
        tool_calls.append(
            {
                "round": len(tool_calls),
                "name": "storage_plan",
                "args": {"action": action},
                "result": storage_plan,
            }
    )

    if action == "conversation":
        message_text = _conversation_response(message, agent_client)
        _append_tool_call(
            tool_calls,
            "compose_message",
            {"message": message, "use_llm": agent_client is not None},
            {"answer_chars": len(message_text)},
        )
        _append_entry_tool_executed(
            tool_calls,
            "conversation",
            {"answer_chars": len(message_text), "citation_count": 0, "tool_count": 0},
        )
        result = {
            "answer": message_text,
            "evidence_chain": {"summary": "普通对话未调用证据检索。", "steps": []},
            "citations": [],
            "hits": [],
            "tool_calls": tool_calls,
        }
        return ChatResult(message_text, action, result, tool_calls)

    storage_execution = _execute_storage_action(root, action, args, message, storage_plan)
    if storage_execution is not None:
        item = storage_execution.item
        primary_args = _redact_args(storage_execution.primary_args) if action == "save_secret" else storage_execution.primary_args
        _append_tool_call(tool_calls, storage_execution.primary_tool, primary_args, _tool_result(item))
        if storage_execution.rebuilt_index:
            _append_tool_call(tool_calls, "build_index", {}, {"ok": True})
        _append_entry_tool_executed(tool_calls, action, item)
        return ChatResult(storage_execution.message, action, item, tool_calls)

    direct_retrieval = _execute_direct_retrieval(root, action, args, message, default_limit=limit)
    if direct_retrieval is not None:
        _append_tool_call(
            tool_calls,
            "retrieve",
            {"query": direct_retrieval.query, "limit": direct_retrieval.limit},
            _hits_result(direct_retrieval.hits),
        )
        _append_entry_tool_executed(
            tool_calls,
            action,
            {
                "query": direct_retrieval.query,
                "count": len(direct_retrieval.hits),
                "file_count": len(direct_retrieval.result.get("files") or []),
            },
        )
        return ChatResult(direct_retrieval.message, action, direct_retrieval.result, tool_calls)

    question = str(args.get("question") or message)
    answer_result, answer_tools = _answer_with_tool_loop(
        root,
        question,
        source_root=source,
        client=agent_client,
        web_search_client=web_search_client,
        conversation_context=conversation_context or None,
        limit=int(args.get("limit") or limit),
        progress_callback=progress_callback,
        skip_llm_planning=bool(route_probe.get("should_answer")) and not (router_client is not None and answer_client is None),
    )
    combined_tool_calls = [*tool_calls, *answer_tools]
    _append_entry_tool_executed(
        combined_tool_calls,
        "answer",
        {
            "answer_chars": len(str(answer_result.get("answer") or "")),
            "citation_count": len(answer_result.get("citations") or []),
            "hit_count": len(answer_result.get("hits") or []),
            "tool_count": len(answer_tools),
            "timing": answer_result.get("timing") or {},
        },
    )
    answer_result["tool_calls"] = combined_tool_calls
    _renumber_tool_calls(combined_tool_calls)
    return ChatResult(answer_result["answer"], "answer", answer_result, combined_tool_calls)


def _heuristic_plan(message: str) -> dict[str, Any]:
    return _core_heuristic_plan(message, _entry_heuristic_hooks())


def _coerce_plan(plan: dict[str, Any], message: str) -> dict[str, Any]:
    return _core_coerce_plan(plan, message, _entry_heuristic_hooks(), valid_actions=set(ENTRY_TOOL_NAMES))


def _entry_heuristic_hooks() -> EntryHeuristicHooks:
    return EntryHeuristicHooks(
        looks_like_secret=looks_like_secret,
        secret_name=_secret_name,
        extract_secret=_extract_secret,
        secret_scope=_secret_scope,
        extract_query_expansion=_extract_query_expansion,
        memory_title=_memory_title,
    )


def _local_evidence_route_probe(root: Path, message: str) -> dict[str, Any]:
    return _core_local_evidence_route_probe(
        root,
        message,
        index_filename=INDEX_FILENAME,
        focus_terms=_dynamic_focus_terms(root, message, {}, {}),
        fallback_terms=_fallback_focus_terms(message),
        retrieve_fn=lambda root_path, query, query_limit: retrieve(root_path, query, limit=query_limit),
        term_in_text=_term_in_text,
        fuzzy_relevance=_fuzzy_relevance,
        dedupe_terms=lambda values, limit: _dedupe_queries(values, limit=limit),
    )


def _plan_storage(
    action: str,
    args: dict[str, Any],
    message: str,
    *,
    client: ChatClient | None,
    preferred_category: str | None = None,
) -> dict[str, Any]:
    return _core_plan_storage(
        action,
        args,
        message,
        client=client,
        preferred_category=preferred_category,
    )


def _conversation_response(message: str, client: ChatClient | None) -> str:
    if client is not None:
        try:
            return client.chat(
                [
                    {
                        "role": "system",
                        "content": _core_conversation_system_prompt(),
                    },
                    {"role": "user", "content": message},
                ],
                max_tokens=800,
                temperature=0.3,
            ).strip()
        except Exception:
            pass
    return _core_fallback_conversation_response(message)


def _project_map(root: Path, question: str, analysis: dict[str, Any]) -> dict[str, Any]:
    terms = _dedupe_queries([str(analysis.get("subject") or ""), *_keyword_terms(question)])
    return _core_build_project_map(root, terms=terms, index_filename=INDEX_FILENAME, build_index_fn=build_index)


def _answer_with_tool_loop(
    root: Path,
    question: str,
    *,
    source_root: Path | None = None,
    client: ChatClient | None,
    limit: int,
    web_search_client: WebSearchClient | None = None,
    conversation_context: dict[str, Any] | None = None,
    progress_callback: ToolProgressCallback | None = None,
    skip_llm_planning: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    agent_started = time.perf_counter()
    tool_calls: list[dict[str, Any]] = ToolProgressList(progress_callback)
    plan = _prepare_agent_planning(
        root,
        question,
        tool_calls,
        client=client,
        limit=limit,
        web_search_client=web_search_client,
        conversation_context=conversation_context,
        skip_llm_planning=skip_llm_planning,
    )
    display_question = plan.display_question
    question = plan.question
    context_prompt = plan.context_prompt
    context_hits = plan.context_hits
    analysis = plan.analysis
    project_map = plan.project_map
    queries = plan.queries
    web_results = plan.web_results
    initial_tool_decision = plan.initial_tool_decision

    collected, initial_web_results = _run_initial_agent_evidence(
        root,
        plan,
        tool_calls,
        source_root=source_root,
        web_search_client=web_search_client,
        limit=limit,
    )
    web_results.extend(initial_web_results)
    merged = collected.merged
    candidate_files = collected.candidate_files
    file_mirror_evidence = collected.file_mirror_evidence
    collector_batches = collected.collector_batches
    collection_elapsed_ms = collected.collection_elapsed_ms
    collector_sum_ms = collected.collector_sum_ms

    aggregation = _run_deterministic_aggregation(
        root,
        display_question,
        question,
        analysis,
        merged,
        tool_calls,
        source_root=source_root,
        limit=limit,
    )

    ranked_state = _rank_and_check_coverage(
        question,
        analysis,
        merged,
        tool_calls,
        candidate_files=candidate_files,
        file_mirror_evidence=file_mirror_evidence,
        limit=limit,
    )
    if client is None:
        supplement_state = _run_coverage_supplement_loop(
            root,
            question,
            analysis,
            merged,
            tool_calls,
            ranked_state,
            limit=limit,
        )
    else:
        supplement_state = ranked_state
    hits = supplement_state.hits
    coverage = supplement_state.coverage
    candidate_files = supplement_state.candidate_files
    candidate_source_paths = supplement_state.candidate_source_paths
    high_value_candidate_sources = supplement_state.high_value_candidate_sources
    file_mirror_evidence = supplement_state.file_mirror_evidence

    if client is not None:
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "coverage_advisory",
                "args": {"stage": "before_compose", "intent": analysis.get("intent")},
                "result": {
                    "policy": (
                        "Coverage is advisory. The compose LLM receives this state and either answers "
                        "from sufficient evidence or returns tool_requests for more evidence."
                    ),
                    "sufficient": coverage.get("sufficient"),
                    "should_continue": coverage.get("should_continue"),
                    "reason": coverage.get("reason"),
                    "missing_sources": _string_list(coverage.get("missing_sources"))[:20],
                },
            }
        )

    answer_preparation = _prepare_agent_answer_context(
        root,
        question,
        analysis,
        hits,
        project_map,
        web_results,
        tool_calls,
        source_root=source_root,
        limit=limit,
    )
    read_only_checks = answer_preparation.read_only_checks

    compose_result = _compose_agent_answer_stage(
        root,
        question,
        display_question,
        analysis,
        merged,
        tool_calls,
        AgentToolState(
            hits=hits,
            coverage=coverage,
            candidate_files=candidate_files,
            candidate_source_paths=candidate_source_paths,
            high_value_candidate_sources=high_value_candidate_sources,
            file_mirror_evidence=file_mirror_evidence,
        ),
        client=client,
        queries=queries,
        aggregation=aggregation,
        read_only_checks=read_only_checks,
        web_results=web_results,
        project_map=project_map,
        limit=limit,
        source_root=source_root,
        web_search_client=web_search_client,
    )
    answer_text = compose_result.answer_text
    web_results.extend(compose_result.web_results)
    agent_tool_state = compose_result.state
    hits = agent_tool_state.hits
    coverage = agent_tool_state.coverage
    candidate_files = agent_tool_state.candidate_files
    candidate_source_paths = agent_tool_state.candidate_source_paths
    high_value_candidate_sources = agent_tool_state.high_value_candidate_sources
    file_mirror_evidence = agent_tool_state.file_mirror_evidence
    compose_elapsed_ms = compose_result.elapsed_ms
    compose_llm_elapsed_ms = compose_result.llm_elapsed_ms
    planning_llm_elapsed_ms = plan.llm_elapsed_ms
    total_llm_elapsed_ms = planning_llm_elapsed_ms + compose_llm_elapsed_ms
    file_read_ms = sum(
        int(item.get("elapsed_ms") or 0)
        for item in collector_batches
        if str(item.get("collector") or "") == "read_file_mirrors"
    )
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "compose_answer",
            "args": {"evidence_count": len(hits), "use_llm": client is not None},
            "result": {
                "answer_chars": len(answer_text),
                "elapsed_ms": compose_elapsed_ms,
                "llm_elapsed_ms": compose_llm_elapsed_ms,
            },
        }
    )

    agent_total_ms = _elapsed_ms(agent_started)
    answer_result = _core_build_answer_result(
        display_question=display_question,
        context_prompt=context_prompt,
        answer_text=answer_text,
        hits=hits,
        file_evidence=file_mirror_evidence,
        read_only_checks=read_only_checks,
        tool_calls=tool_calls,
        query_plan=queries,
        collector_batches=collector_batches,
        timing={
            "agent_total_ms": agent_total_ms,
            "collection_ms": collection_elapsed_ms,
            "collector_sum_ms": collector_sum_ms,
            "file_read_ms": file_read_ms,
            "compose_ms": compose_elapsed_ms,
            "planning_llm_ms": planning_llm_elapsed_ms,
            "compose_llm_ms": compose_llm_elapsed_ms,
            "llm_ms": total_llm_elapsed_ms,
        },
        web_results=web_results,
        web_result_preview=lambda item, max_text: _web_result_preview(item, max_text=max_text),
    )
    return (
        answer_result,
        tool_calls,
    )


def _prepare_agent_planning(
    root: Path,
    question: str,
    tool_calls: list[dict[str, Any]],
    *,
    client: ChatClient | None,
    limit: int,
    web_search_client: WebSearchClient | None = None,
    conversation_context: dict[str, Any] | None = None,
    skip_llm_planning: bool = False,
) -> AgentPlanningResult:
    display_question = question
    context_prompt = ""
    context_hits: list[SearchHit] = []
    if conversation_context:
        context_prompt = _contextualize_question(question, conversation_context)
        context_hits = _context_evidence_hits(root, conversation_context, limit=limit)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "conversation_context",
                "args": {"mode": "history"},
                "result": {
                    "last_user": conversation_context.get("last_user", ""),
                    "candidate_count": len(context_hits),
                    "citation_count": len(conversation_context.get("citations") or []),
                    "citations": conversation_context.get("citations") or [],
                },
            }
        )
    if context_prompt:
        question = _contextualized_retrieval_question(display_question, conversation_context)
    planning_client = None if skip_llm_planning else client
    planning_llm_elapsed_ms = 0
    bootstrap_elapsed_ms = 0
    if planning_client is not None:
        bootstrap_started = time.perf_counter()
        bootstrap = _llm_bootstrap_agent(planning_client, question, conversation_context=conversation_context)
        bootstrap_elapsed_ms = _elapsed_ms(bootstrap_started)
        planning_llm_elapsed_ms += bootstrap_elapsed_ms
    else:
        bootstrap = {}
    if bootstrap:
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "agent_bootstrap",
                "args": {"available_tools": AGENT_TOOL_NAMES},
                "result": {**bootstrap, "elapsed_ms": bootstrap_elapsed_ms, "llm_elapsed_ms": bootstrap_elapsed_ms},
            }
        )
    analysis_elapsed_ms = 0
    if isinstance(bootstrap.get("analysis"), dict):
        analysis = bootstrap.get("analysis")
    else:
        analysis = _analyze_question(question, client=None)
    if conversation_context and analysis.get("intent") == "list" and not (
        _asks_file_inventory(display_question) or _asks_symbol_inventory(display_question)
    ):
        analysis = {**analysis, "intent": "qa", "needs_inventory": False}
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "analyze_question",
            "args": {"question": question},
            "result": {**analysis, "llm_elapsed_ms": analysis_elapsed_ms},
        }
    )
    project_map = _project_map(root, question, analysis)
    tool_calls.append({"round": len(tool_calls) + 1, "name": "project_map", "args": {"question": question}, "result": project_map})
    dynamic_focus_terms = _dynamic_focus_terms(root, question, analysis, project_map)
    if dynamic_focus_terms:
        analysis = {**analysis, "dynamic_focus_terms": dynamic_focus_terms}
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "dynamic_focus_terms",
                "args": {"source": "index_metadata"},
                "result": {"terms": dynamic_focus_terms},
            }
        )
    bootstrap_queries = _string_list(bootstrap.get("queries"))
    query_planning_elapsed_ms = 0
    if bootstrap_queries:
        queries = bootstrap_queries
    else:
        queries = _plan_queries(question, client=None, analysis=analysis)
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "plan_queries",
            "args": {"question": question, "analysis": analysis},
            "result": {"queries": queries, "llm_elapsed_ms": query_planning_elapsed_ms},
        }
    )
    queries = _expand_queries(root, question, queries, project_map, analysis)
    web_results: list[WebSearchResult] = []
    if web_search_client is not None:
        web_expansion = _web_search_for_expansion(web_search_client, question, queries)
        web_results = web_expansion["results"]
        web_expansion_terms = web_expansion["terms"]
        if web_expansion_terms:
            queries = _dedupe_queries([*queries, " ".join(web_expansion_terms[:12])], limit=10)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "web_search",
                "args": {"stage": "expand_queries", "enabled": True, "queries": web_expansion.get("queries", [])},
                "result": {
                    "count": len(web_results),
                    "terms": web_expansion_terms[:24],
                    "blocked_reason": web_expansion.get("blocked_reason", ""),
                    "results": [_web_result_preview(item) for item in web_results[:5]],
                },
            }
        )
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "expand_queries",
            "args": {"planned_count": len(queries), "subject": analysis.get("subject")},
            "result": {"queries": queries},
        }
    )

    initial_tool_decision: dict[str, Any] = {}
    bootstrap_tool_decision = bootstrap.get("tool_decision") if isinstance(bootstrap.get("tool_decision"), dict) else {}
    if bootstrap_tool_decision:
        initial_tool_decision = bootstrap_tool_decision
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "agent_initial_tool_request",
                "args": {"available_tools": AGENT_TOOL_NAMES, "source": "agent_bootstrap"},
                "result": initial_tool_decision,
            }
        )
    elif planning_client is not None:
        initial_tool_decision = {
            "needs_tools": False,
            "reason": "agent_bootstrap_did_not_return_initial_tools; use default parallel evidence collection",
            "tool_requests": [],
        }
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "agent_initial_tool_request",
                "args": {"available_tools": AGENT_TOOL_NAMES, "source": "default_parallel_fallback"},
                "result": initial_tool_decision,
            }
        )
    return AgentPlanningResult(
        display_question=display_question,
        question=question,
        context_prompt=context_prompt,
        context_hits=context_hits,
        analysis=analysis,
        project_map=project_map,
        queries=queries,
        web_results=web_results,
        initial_tool_decision=initial_tool_decision,
        llm_elapsed_ms=planning_llm_elapsed_ms,
    )


def _run_initial_agent_evidence(
    root: Path,
    plan: AgentPlanningResult,
    tool_calls: list[dict[str, Any]],
    *,
    source_root: Path | None = None,
    web_search_client: WebSearchClient | None = None,
    limit: int,
) -> tuple[EvidenceCollectionResult, list[WebSearchResult]]:
    initial_requests = _llm_tool_requests(plan.initial_tool_decision)
    if initial_requests:
        initial_started = time.perf_counter()
        initial_execution = _execute_llm_tool_requests(
            root,
            plan.question,
            initial_requests,
            analysis=plan.analysis,
            limit=max(limit, 8),
            source_root=source_root,
            web_search_client=web_search_client,
        )
        collection_elapsed_ms = _elapsed_ms(initial_started)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "agent_initial_requested_tool",
                "args": {"request_count": len(initial_requests)},
                "result": initial_execution.summary,
            }
        )
        return (
            evidence_collection_from_tool_execution(
                context_hits=plan.context_hits,
                execution=initial_execution,
                collection_elapsed_ms=collection_elapsed_ms,
                merge_candidate_files=_merge_candidate_files,
            ),
            initial_execution.web_results,
        )

    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "agent_initial_tool_fallback",
            "args": {"available_tools": AGENT_TOOL_NAMES},
            "result": {
                "tool": "collect_evidence",
                "reason": "no valid initial tool request; use default evidence collection for compatibility",
                "queries": plan.queries,
            },
        }
    )
    collected = _collect_initial_evidence(
        root,
        plan.question,
        plan.analysis,
        plan.queries,
        source_root=source_root,
        context_hits=plan.context_hits,
        limit=limit,
        round_start=len(tool_calls),
    )
    tool_calls.extend(collected.tool_calls)
    return collected, []


def _run_deterministic_aggregation(
    root: Path,
    display_question: str,
    question: str,
    analysis: dict[str, Any],
    merged: dict[str, SearchHit],
    tool_calls: list[dict[str, Any]],
    *,
    source_root: Path | None = None,
    limit: int,
) -> dict[str, Any] | None:
    aggregation: dict[str, Any] | None = None
    if _asks_line_range(display_question):
        aggregate_hits, aggregation = _aggregate_line_range(root, display_question, source_root=source_root, limit=max(limit, 20))
        aggregate_hits = _score_collected_hits("aggregate_evidence", question, analysis, aggregate_hits)
        _merge_hits_by_chunk(merged, aggregate_hits)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "aggregate_evidence",
                "args": {"mode": "line_range"},
                "result": aggregation,
            }
        )
    elif analysis.get("intent") == "count":
        aggregate_hits, aggregation = _aggregate_count(root, question, list(merged.values()), analysis, limit=max(limit, 50))
        aggregate_hits = _score_collected_hits("aggregate_evidence", question, analysis, aggregate_hits)
        _merge_hits_by_chunk(merged, aggregate_hits, replace_on_equal=True)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "aggregate_evidence",
                "args": {
                    "intent": analysis.get("intent"),
                    "subject": analysis.get("subject"),
                    "unit": analysis.get("unit"),
                },
                "result": aggregation,
            }
        )
    elif analysis.get("intent") == "list" and _asks_file_inventory(question):
        aggregate_hits, aggregation = _aggregate_file_inventory(root, question, limit=max(limit, 50))
        aggregate_hits = _score_collected_hits("aggregate_evidence", question, analysis, aggregate_hits)
        _merge_hits_by_chunk(merged, aggregate_hits)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "aggregate_evidence",
                "args": {
                    "intent": analysis.get("intent"),
                    "subject": analysis.get("subject"),
                    "mode": "file_inventory",
                },
                "result": aggregation,
            }
        )
    elif analysis.get("intent") == "list" and _asks_symbol_inventory(question):
        aggregate_hits, aggregation = _aggregate_symbol_inventory(root, question, limit=max(limit, 50))
        aggregate_hits = _score_collected_hits("aggregate_evidence", question, analysis, aggregate_hits)
        _merge_hits_by_chunk(merged, aggregate_hits)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "aggregate_evidence",
                "args": {
                    "intent": analysis.get("intent"),
                    "subject": analysis.get("subject"),
                    "mode": "symbol_inventory",
                },
                "result": aggregation,
            }
        )
    return aggregation


def _collect_initial_evidence(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    queries: list[str],
    *,
    source_root: Path | None,
    context_hits: list[SearchHit],
    limit: int,
    round_start: int,
) -> EvidenceCollectionResult:
    merged: dict[str, SearchHit] = {}
    for hit in context_hits:
        merged[hit.chunk_id] = hit
    tool_calls: list[dict[str, Any]] = []
    next_round = round_start

    def add_tool_call(name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        nonlocal next_round
        next_round += 1
        tool_calls.append({"round": next_round, "name": name, "args": args, "result": result})

    collector_batches: list[dict[str, Any]] = []
    collector_batch_started = time.perf_counter()

    retrieve_started = time.perf_counter()
    retrieve_results = _parallel_retrieve_queries(root, question, analysis, queries, limit=max(3, min(limit, 12)))
    query_file_candidates = _merge_query_file_candidates(retrieve_results)
    collector_batches.append(
        _collector_batch_result(
            "retrieve",
            retrieve_started,
            parallel=len(queries) > 1,
            worker_count=min(len(queries), 6) if queries else 0,
            query_count=len(queries),
            hit_count=sum(len(item["hits"]) for item in retrieve_results),
            file_count=len(query_file_candidates),
            error_count=sum(1 for item in retrieve_results if item["result"].get("error")),
        )
    )
    for item in retrieve_results:
        add_tool_call(
            "retrieve",
            {"query": item["query"], "limit": item["limit"], "parallel": item["parallel"]},
            item["result"],
        )
        _merge_hits_by_chunk(merged, item["hits"])

    run_source_grep = _should_run_source_grep_after_retrieve(question, analysis, list(merged.values()), source_root)
    read_collectors_started = time.perf_counter()
    source_grep_hits, source_grep_result, mentioned_hits, mentioned_result, read_batch = _parallel_read_collectors(
        root,
        question,
        analysis,
        queries,
        source_root=source_root,
        run_source_grep=run_source_grep,
        limit=max(limit, 20),
    )
    collector_batches.append(
        {
            **read_batch,
            "elapsed_ms": _elapsed_ms(read_collectors_started),
            "collectors": [
                {
                    "collector": "source_grep",
                    "elapsed_ms": source_grep_result.get("elapsed_ms", 0),
                    "hit_count": len(source_grep_hits),
                    "enabled": source_root is not None,
                },
                {
                    "collector": "read_mentioned_files",
                    "elapsed_ms": mentioned_result.get("elapsed_ms", 0),
                    "hit_count": len(mentioned_hits),
                    "enabled": True,
                },
            ],
        }
    )
    _merge_hits_by_chunk(merged, source_grep_hits)
    if source_root is not None:
        add_tool_call(
            "source_grep",
            {"policy": "read-only source_root text scan", "limit": max(limit, 20), "parallel": True},
            source_grep_result,
        )

    _merge_hits_by_chunk(merged, mentioned_hits)
    add_tool_call(
        "read_mentioned_files",
        {"question": question, "limit": max(limit, 20), "parallel": True},
        {**mentioned_result, "evidence": [_evidence_preview(hit) for hit in mentioned_hits[:10]]},
    )

    candidate_started = time.perf_counter()
    candidate_hits, candidate_files = _list_candidate_files(root, question, list(merged.values()), analysis, limit=max(limit, 20))
    candidate_files = _merge_candidate_files(candidate_files, query_file_candidates)
    candidate_hits = _score_collected_hits("list_candidate_files", question, analysis, candidate_hits)
    candidate_elapsed = _elapsed_ms(candidate_started)
    collector_batches.append(
        {
            "collector": "list_candidate_files",
            "elapsed_ms": candidate_elapsed,
            "parallel": False,
            "worker_count": 1,
            "hit_count": len(candidate_hits),
            "file_count": len(candidate_files),
        }
    )
    _merge_hits_by_chunk(merged, candidate_hits)
    add_tool_call(
        "list_candidate_files",
        {
            "subject": analysis.get("subject"),
            "intent": analysis.get("intent"),
            "limit": max(limit, 20),
        },
        {"count": len(candidate_files), "files": candidate_files[:20], "elapsed_ms": candidate_elapsed},
    )

    inspect_started = time.perf_counter()
    inspect_hits, inspections = _inspect_candidate_files(root, question, candidate_files, analysis, limit=max(limit, 12))
    inspect_hits = _score_collected_hits("inspect_candidate_files", question, analysis, inspect_hits)
    inspect_elapsed = _elapsed_ms(inspect_started)
    collector_batches.append(
        {
            "collector": "inspect_candidate_files",
            "elapsed_ms": inspect_elapsed,
            "parallel": len(candidate_files) > 1,
            "worker_count": min(len(candidate_files[: max(limit, 12)]), 6),
            "hit_count": len(inspect_hits),
            "file_count": len(inspections),
        }
    )
    _merge_hits_by_chunk(merged, inspect_hits)
    add_tool_call(
        "inspect_candidate_files",
        {"file_count": len(candidate_files), "limit": max(limit, 12), "parallel": len(candidate_files) > 1},
        {"count": len(inspections), "files": inspections[:12], "elapsed_ms": inspect_elapsed},
    )

    file_mirror_started = time.perf_counter()
    file_mirror_hits, file_mirror_evidence = _read_file_mirrors(root, question, candidate_files, analysis, limit=max(limit, 20))
    file_mirror_elapsed = _elapsed_ms(file_mirror_started)
    collector_batches.append(
        {
            "collector": "read_file_mirrors",
            "elapsed_ms": file_mirror_elapsed,
            "parallel": len(candidate_files) > 1,
            "worker_count": min(len(candidate_files[: max(limit, 20)]), 6),
            "hit_count": len(file_mirror_hits),
            "file_count": len(file_mirror_evidence),
        }
    )
    _merge_hits_by_chunk(merged, file_mirror_hits)
    add_tool_call(
        "read_file_mirrors",
        {"file_count": len(candidate_files), "limit": max(limit, 20), "parallel": len(candidate_files) > 1},
        {
            "count": len(file_mirror_hits),
            "files": file_mirror_evidence[:20],
            "evidence": [_evidence_preview(hit) for hit in file_mirror_hits[:10]],
            "elapsed_ms": file_mirror_elapsed,
        },
    )

    collection_elapsed_ms = _elapsed_ms(collector_batch_started)
    collector_sum_ms = sum(int(item.get("elapsed_ms") or 0) for item in collector_batches)
    add_tool_call(
        "collector_batch",
        {"stage": "initial_evidence_collection", "tool": "collect_evidence"},
        {
            "elapsed_ms": collection_elapsed_ms,
            "sum_elapsed_ms": collector_sum_ms,
            "collector_count": len(collector_batches),
            "collectors": collector_batches,
        },
    )
    return EvidenceCollectionResult(
        merged=merged,
        candidate_files=candidate_files,
        file_mirror_evidence=file_mirror_evidence,
        collector_batches=collector_batches,
        tool_calls=tool_calls,
        collection_elapsed_ms=collection_elapsed_ms,
        collector_sum_ms=collector_sum_ms,
    )


def _run_agent_tool_round(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    merged: dict[str, SearchHit],
    tool_calls: list[dict[str, Any]],
    state: AgentToolState,
    decision: dict[str, Any],
    seen_requests: set[tuple[str, tuple[str, ...]]],
    *,
    request_event: str,
    execute_event: str,
    stop_event: str,
    stage: str,
    round_index: int,
    limit: int,
    source_root: Path | None = None,
    web_search_client: WebSearchClient | None = None,
) -> AgentToolRoundResult:
    requests = _llm_tool_requests(decision)
    append_agent_tool_request(tool_calls, name=request_event, round_index=round_index, decision=decision)
    if not requests:
        return stopped_tool_round(state)

    request_key = _llm_tool_request_key(requests)
    if request_key in seen_requests:
        append_agent_tool_stop(
            tool_calls,
            name=stop_event,
            round_index=round_index,
            reason="repeated_tool_request",
            extra={"request_key": list(request_key)},
        )
        return stopped_tool_round(state)
    seen_requests.add(request_key)

    execution = _execute_llm_tool_requests(
        root,
        question,
        requests,
        analysis=analysis,
        limit=max(limit, 8),
        source_root=source_root,
        web_search_client=web_search_client,
    )
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": execute_event,
            "args": {"round": round_index, "request_count": len(requests)},
            "result": execution.summary,
        }
    )
    if not tool_execution_has_new_evidence(execution):
        return stopped_tool_round(state, executed=True)

    updated_state = apply_tool_execution_to_state(
        state,
        execution,
        merged,
        hooks=AgentToolStateMergeHooks(
            merge_candidate_files=_merge_candidate_files,
            candidate_source_paths=_candidate_source_paths,
            high_value_candidate_sources=_high_value_candidate_sources,
            dedupe_sources=lambda values: _dedupe_queries(values, limit=80),
        ),
    )

    ranked_state = _rank_and_check_coverage(
        question,
        analysis,
        merged,
        tool_calls,
        candidate_files=updated_state.candidate_files,
        file_mirror_evidence=updated_state.file_mirror_evidence,
        limit=limit,
        candidate_source_paths=updated_state.candidate_source_paths,
        high_value_candidate_sources=updated_state.high_value_candidate_sources,
        stage=stage,
        round_index=round_index,
    )
    return AgentToolRoundResult(
        state=ranked_state,
        executed=True,
        added_evidence=True,
        stop=False,
        web_results=execution.web_results,
    )


def _run_coverage_supplement_loop(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    merged: dict[str, SearchHit],
    tool_calls: list[dict[str, Any]],
    initial_state: AgentToolState,
    *,
    limit: int,
) -> AgentToolState:
    coverage = initial_state.coverage
    hits = initial_state.hits
    supplement_round_limit = _supplement_round_limit(coverage, analysis)
    supplement_round = 0
    seen_supplement_requests: set[tuple[str, tuple[str, ...]]] = set()

    while coverage.get("should_continue") and supplement_round < supplement_round_limit:
        supplement_round += 1
        missing_sources = _string_list(coverage.get("missing_sources"))
        supplement_key = (str(coverage.get("reason") or ""), tuple(sorted(missing_sources)))
        if supplement_key in seen_supplement_requests:
            coverage = {
                **coverage,
                "should_continue": False,
                "stopped_reason": "supplement_request_repeated",
                "supplement_rounds": supplement_round - 1,
            }
            _append_supplement_coverage_stop(
                tool_calls,
                analysis,
                coverage,
                limit=limit,
                round_index=supplement_round,
            )
            break
        seen_supplement_requests.add(supplement_key)
        supplement_limit = int(coverage.get("supplement_limit") or max(limit, 8))
        supplement_hits, supplement_result = _supplement_missing_source_evidence(
            root,
            question,
            initial_state.candidate_files,
            hits,
            analysis,
            missing_sources=missing_sources,
            limit=supplement_limit,
        )
        supplement_result["round"] = supplement_round
        for hit in supplement_hits:
            current = merged.get(hit.chunk_id)
            if current is None or hit.score > current.score:
                merged[hit.chunk_id] = hit
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "supplement_evidence",
                "args": {
                    "reason": coverage.get("reason"),
                    "round": supplement_round,
                    "limit": supplement_limit,
                    "max_rounds": supplement_round_limit,
                },
                "result": supplement_result,
            }
        )
        if not supplement_hits:
            coverage = {
                **coverage,
                "should_continue": False,
                "stopped_reason": "supplement_found_no_new_evidence",
                "supplement_rounds": supplement_round,
            }
            _append_supplement_coverage_stop(
                tool_calls,
                analysis,
                coverage,
                limit=limit,
                round_index=supplement_round,
            )
            break
        ranked_state = _rank_and_check_coverage(
            question,
            analysis,
            merged,
            tool_calls,
            candidate_files=initial_state.candidate_files,
            file_mirror_evidence=initial_state.file_mirror_evidence,
            limit=limit,
            stage="after_supplement",
            round_index=supplement_round,
        )
        hits = ranked_state.hits
        coverage = ranked_state.coverage

    if coverage.get("should_continue") and supplement_round >= supplement_round_limit:
        coverage = {
            **coverage,
            "should_continue": False,
            "stopped_reason": "adaptive_supplement_round_limit_reached",
            "supplement_rounds": supplement_round,
            "max_rounds": supplement_round_limit,
        }
        _append_supplement_coverage_stop(
            tool_calls,
            analysis,
            coverage,
            limit=limit,
            round_index=supplement_round,
        )

    return initial_state.replace(hits=hits, coverage=coverage)


def _rank_and_check_coverage(
    question: str,
    analysis: dict[str, Any],
    merged: dict[str, SearchHit],
    tool_calls: list[dict[str, Any]],
    *,
    candidate_files: list[dict[str, Any]],
    file_mirror_evidence: list[dict[str, Any]],
    limit: int,
    candidate_source_paths: list[str] | None = None,
    high_value_candidate_sources: list[str] | None = None,
    stage: str | None = None,
    round_index: int | None = None,
) -> AgentToolState:
    candidate_source_paths = candidate_source_paths if candidate_source_paths is not None else _candidate_source_paths(candidate_files)
    high_value_candidate_sources = (
        high_value_candidate_sources if high_value_candidate_sources is not None else _high_value_candidate_sources(candidate_files)
    )
    hits, ranking = _rank_evidence(
        question,
        list(merged.values()),
        analysis,
        limit=limit,
        candidate_sources=candidate_source_paths,
    )
    rank_args: dict[str, Any] = {"intent": analysis.get("intent"), "limit": limit}
    coverage_args: dict[str, Any] = {"intent": analysis.get("intent"), "requested_limit": limit}
    if stage is not None:
        rank_args["stage"] = stage
        coverage_args["stage"] = stage
    if round_index is not None:
        rank_args["round"] = round_index
        coverage_args["round"] = round_index
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "rank_evidence",
            "args": rank_args,
            "result": ranking,
        }
    )
    coverage = _coverage_check(
        question,
        hits,
        analysis,
        requested_limit=limit,
        available_sources=candidate_source_paths or sorted({hit.source_path for hit in merged.values()}),
        high_value_sources=high_value_candidate_sources,
    )
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "coverage_check",
            "args": coverage_args,
            "result": coverage,
        }
    )
    return AgentToolState(
        hits=hits,
        coverage=coverage,
        candidate_files=candidate_files,
        candidate_source_paths=candidate_source_paths,
        high_value_candidate_sources=high_value_candidate_sources,
        file_mirror_evidence=file_mirror_evidence,
    )


def _prepare_agent_answer_context(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    hits: list[SearchHit],
    project_map: dict[str, Any],
    web_results: list[WebSearchResult],
    tool_calls: list[dict[str, Any]],
    *,
    source_root: Path | None = None,
    limit: int,
) -> AgentAnswerPreparation:
    verification = _verify_evidence(question, hits, analysis)
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "verify_evidence",
            "args": {"intent": analysis.get("intent"), "evidence_count": len(hits)},
            "result": verification,
        }
    )
    read_limit = _read_evidence_limit(question, analysis, hits, requested_limit=limit)
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "read_evidence",
            "args": {"chunk_ids": [hit.chunk_id for hit in hits[:read_limit]], "read_limit": read_limit},
            "result": {"evidence": [_evidence_preview(hit) for hit in hits[:read_limit]]},
        }
    )
    read_only_checks = _run_read_only_validation(root, question, analysis, hits, project_map, source_root=source_root)
    if read_only_checks["commands"]:
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "read_only_command",
                "args": {"policy": "whitelisted read-only commands only", "cwd": str(root)},
                "result": read_only_checks,
            }
        )
    if web_results:
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "web_search",
                "args": {"stage": "compose_answer", "source": "expand_queries_results"},
                "result": {"count": len(web_results), "results": [_web_result_preview(item) for item in web_results[:5]]},
            }
        )
    return AgentAnswerPreparation(verification=verification, read_only_checks=read_only_checks)


def _compose_agent_answer_stage(
    root: Path,
    question: str,
    display_question: str,
    analysis: dict[str, Any],
    merged: dict[str, SearchHit],
    tool_calls: list[dict[str, Any]],
    initial_state: AgentToolState,
    *,
    client: ChatClient | None,
    queries: list[str],
    aggregation: dict[str, Any] | None,
    read_only_checks: dict[str, Any],
    web_results: list[WebSearchResult],
    project_map: dict[str, Any],
    limit: int,
    source_root: Path | None = None,
    web_search_client: WebSearchClient | None = None,
) -> AgentComposeResult:
    compose_started = time.perf_counter()
    answer_text = ""
    state = initial_state
    stage_web_results: list[WebSearchResult] = []
    llm_elapsed_ms = 0

    def compose_llm_timed(
        current_hits: list[SearchHit],
        *,
        current_web_results: list[WebSearchResult],
        current_coverage: dict[str, Any],
        tools_enabled: bool = True,
        stop_reason: str = "",
    ) -> str:
        nonlocal llm_elapsed_ms
        llm_started = time.perf_counter()
        try:
            return _compose_llm_answer(
                client,
                question,
                current_hits,
                analysis=analysis,
                aggregation=aggregation,
                read_only_checks=read_only_checks,
                web_results=current_web_results,
                coverage=current_coverage,
                tools_enabled=tools_enabled,
                stop_reason=stop_reason,
            )
        finally:
            llm_elapsed_ms += _elapsed_ms(llm_started)

    if client is not None:
        try:
            answer_text = compose_llm_timed(
                initial_state.hits,
                current_web_results=web_results,
                current_coverage=initial_state.coverage,
            )
            answer_text, compose_loop = _run_compose_answer_tool_loop(
                root,
                question,
                analysis,
                merged,
                tool_calls,
                answer_text,
                initial_state,
                client=client,
                aggregation=aggregation,
                read_only_checks=read_only_checks,
                web_results=web_results,
                limit=limit,
                source_root=source_root,
                web_search_client=web_search_client,
                compose_answer_fn=compose_llm_timed,
            )
            stage_web_results.extend(compose_loop.web_results)
            state = compose_loop.state
        except Exception as exc:
            answer_text = _compose_fallback_answer(
                question,
                initial_state.hits,
                queries,
                analysis=analysis,
                aggregation=aggregation,
                read_only_checks=read_only_checks,
                llm_error=str(exc),
                web_results=web_results,
                project_map=project_map,
                display_question=display_question,
            )
            tool_calls.append(
                {
                    "round": len(tool_calls) + 1,
                    "name": "llm_error",
                    "args": {"stage": "compose_answer"},
                    "result": {"error": str(exc)[:500]},
                }
            )
    else:
        answer_text = _compose_fallback_answer(
            question,
            initial_state.hits,
            queries,
            analysis=analysis,
            aggregation=aggregation,
            read_only_checks=read_only_checks,
            web_results=web_results,
            project_map=project_map,
            display_question=display_question,
        )
    return AgentComposeResult(
        answer_text=answer_text,
        state=state,
        web_results=stage_web_results,
        elapsed_ms=_elapsed_ms(compose_started),
        llm_elapsed_ms=llm_elapsed_ms,
    )


def _append_supplement_coverage_stop(
    tool_calls: list[dict[str, Any]],
    analysis: dict[str, Any],
    coverage: dict[str, Any],
    *,
    limit: int,
    round_index: int,
) -> None:
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "coverage_check",
            "args": {
                "intent": analysis.get("intent"),
                "requested_limit": limit,
                "stage": "supplement_stopped",
                "round": round_index,
            },
            "result": coverage,
        }
    )


def _run_compose_answer_tool_loop(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    merged: dict[str, SearchHit],
    tool_calls: list[dict[str, Any]],
    initial_answer: str,
    initial_state: AgentToolState,
    *,
    client: ChatClient,
    aggregation: dict[str, Any] | None,
    read_only_checks: dict[str, Any],
    web_results: list[WebSearchResult],
    limit: int,
    source_root: Path | None = None,
    web_search_client: WebSearchClient | None = None,
    compose_answer_fn: Callable[..., str] | None = None,
) -> tuple[str, AgentToolLoopResult]:
    answer_text = initial_answer
    round_limit = _agent_tool_round_limit(agent_tool_stage="compose", coverage=initial_state.coverage, analysis=analysis)
    compose_round_web_results: list[WebSearchResult] = []

    def visible_web_results() -> list[WebSearchResult]:
        return [*web_results, *compose_round_web_results]

    def decide_compose_tools(state: AgentToolState, round_index: int) -> dict[str, Any]:
        compose_tool_decision = _tool_request_from_answer_text(answer_text)
        if not compose_tool_decision:
            return {}
        return compose_tool_decision

    def execute_compose_tool_round(
        state: AgentToolState,
        tool_decision: dict[str, Any],
        seen_requests: set[tuple[str, tuple[str, ...]]],
        round_index: int,
    ) -> AgentToolRoundResult:
        return _run_agent_tool_round(
            root,
            question,
            analysis,
            merged,
            tool_calls,
            state,
            tool_decision,
            seen_requests,
            request_event="compose_tool_request",
            execute_event="compose_requested_tool",
            stop_event="compose_tool_request_stop",
            stage="after_compose_tool_request",
            round_index=round_index,
            limit=limit,
            source_root=source_root,
            web_search_client=web_search_client,
        )

    def after_compose_tool_round(round_result: AgentToolRoundResult, round_index: int) -> None:
        nonlocal answer_text
        compose_round_web_results.extend(round_result.web_results)
        if round_result.stop:
            return
        if compose_answer_fn is not None:
            answer_text = compose_answer_fn(
                round_result.state.hits,
                current_web_results=visible_web_results(),
                current_coverage=round_result.state.coverage,
            )
        else:
            answer_text = _compose_llm_answer(
                client,
                question,
                round_result.state.hits,
                analysis=analysis,
                aggregation=aggregation,
                read_only_checks=read_only_checks,
                web_results=visible_web_results(),
                coverage=round_result.state.coverage,
            )

    def stop_compose_on_budget(state: AgentToolState, rounds: int) -> None:
        final_decision = _tool_request_from_answer_text(answer_text)
        if final_decision:
            tool_calls.append(
                {
                    "round": len(tool_calls) + 1,
                    "name": "compose_tool_request_stop",
                    "args": {"round": rounds, "max_rounds": round_limit},
                    "result": {"reason": "agent_tool_round_budget_reached", "pending_decision": final_decision},
                }
            )

    loop_result = run_agent_tool_loop(
        initial_state=initial_state,
        max_rounds=round_limit,
        decide=decide_compose_tools,
        execute_round=execute_compose_tool_round,
        after_round=after_compose_tool_round,
        on_budget_reached=stop_compose_on_budget,
        stop_on_empty_decision=True,
    )
    pending_final_decision = _tool_request_from_answer_text(answer_text)
    if pending_final_decision:
        finalize_reason = (
            "compose_tool_round_budget_reached"
            if loop_result.budget_reached
            else "compose_answer_still_requested_tools"
        )
        candidate_final_answer = ""
        llm_error = ""
        try:
            if compose_answer_fn is not None:
                candidate_final_answer = compose_answer_fn(
                    loop_result.state.hits,
                    current_web_results=visible_web_results(),
                    current_coverage=loop_result.state.coverage,
                    tools_enabled=False,
                    stop_reason=finalize_reason,
                )
            else:
                candidate_final_answer = _compose_llm_answer(
                    client,
                    question,
                    loop_result.state.hits,
                    analysis=analysis,
                    aggregation=aggregation,
                    read_only_checks=read_only_checks,
                    web_results=visible_web_results(),
                    coverage=loop_result.state.coverage,
                    tools_enabled=False,
                    stop_reason=finalize_reason,
                )
        except Exception as exc:
            llm_error = str(exc)[:300]
        fallback_used = False
        if not candidate_final_answer.strip() or _tool_request_from_answer_text(candidate_final_answer):
            fallback_used = True
            candidate_final_answer = _compose_fallback_answer(
                question,
                loop_result.state.hits,
                [question],
                analysis=analysis,
                aggregation=aggregation,
                read_only_checks=read_only_checks,
                llm_error=llm_error or None,
                web_results=visible_web_results(),
            )
        answer_text = candidate_final_answer
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "compose_finalized_after_tool_request",
                "args": {
                    "reason": finalize_reason,
                    "rounds": loop_result.rounds,
                    "max_rounds": round_limit,
                },
                "result": {
                    "fallback_used": fallback_used,
                    "answer_chars": len(answer_text),
                    "pending_tool_count": len(_llm_tool_requests(pending_final_decision)),
                },
            }
        )
    return answer_text, loop_result


def _tool_gate_context_hits(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    if limit <= 0:
        return []
    ordered = sorted(hits, key=lambda hit: hit.score, reverse=True)
    return _diverse_source_hits(ordered, limit=limit, per_source_cap=2)


def _parallel_retrieve_queries(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    queries: list[str],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    return _core_parallel_retrieve_queries(
        root,
        queries,
        limit=limit,
        retrieve_fn=lambda root_path, query, query_limit: retrieve(root_path, query, limit=query_limit),
        score_hits=lambda query, hits, collector: _score_collected_hits(collector, question, analysis, hits, query=query),
        gate_hits_by_file=lambda hits, query: _gate_query_hits_by_file(question, analysis, hits, query=query),
        hits_result=_hits_result,
        timeout_seconds=RETRIEVE_BATCH_TIMEOUT_SECONDS,
    )


def _gate_query_hits_by_file(
    question: str,
    analysis: dict[str, Any],
    hits: list[SearchHit],
    *,
    query: str,
) -> tuple[list[SearchHit], dict[str, Any]]:
    return _core_gate_query_hits_by_file(
        hits,
        query=query,
        signals=_collector_scoring_signals(question, analysis, query=query),
        predicates=_collector_scoring_predicates(question),
    )


def _file_candidate_threshold(question: str, analysis: dict[str, Any]) -> int:
    return _core_file_candidate_threshold(_collector_scoring_signals(question, analysis))


def _should_run_source_grep_after_retrieve(
    question: str,
    analysis: dict[str, Any],
    indexed_hits: list[SearchHit],
    source_root: Path | None,
) -> bool:
    focus_terms = _focus_terms(question, analysis)
    return _core_should_run_source_grep_after_retrieve(
        source_root_available=source_root is not None,
        has_path_filters=bool(_source_grep_path_filters(question)),
        wants_code_snippet=_asks_code_snippet(question),
        wants_reference_location=_asks_reference_location(question),
        wants_concrete_value=_asks_concrete_value_question(question),
        coverage_mode=str(analysis.get("coverage_mode") or ""),
        indexed_hit_count=len(indexed_hits),
        focus_terms=focus_terms,
        indexed_hits_cover_focus=bool(
            focus_terms and any(_hit_covers_focus_terms(question, analysis, hit) for hit in indexed_hits[:12])
        ),
    )


def _parallel_read_collectors(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    queries: list[str],
    *,
    source_root: Path | None,
    run_source_grep: bool,
    limit: int,
) -> tuple[list[SearchHit], dict[str, Any], list[SearchHit], dict[str, Any], dict[str, Any]]:
    def source_grep_task() -> tuple[list[SearchHit], dict[str, Any]]:
        if not run_source_grep:
            return [], {
                "count": 0,
                "terms": _source_grep_terms(question, analysis, queries),
                "policy": "skipped: source is synced; indexed evidence already covers dynamic focus terms",
                "elapsed_ms": 0,
            }
        started = time.perf_counter()
        hits, result = _source_grep_evidence(root, source_root, question, analysis, queries, limit=limit)
        result = {**result, "elapsed_ms": _elapsed_ms(started)}
        return _score_collected_hits("source_grep", question, analysis, hits), result

    def mentioned_files_task() -> tuple[list[SearchHit], dict[str, Any]]:
        started = time.perf_counter()
        hits = _read_mentioned_files(root, question, source_root=source_root, limit=limit)
        scored = _score_collected_hits("read_mentioned_files", question, analysis, hits)
        return scored, {"count": len(scored), "elapsed_ms": _elapsed_ms(started)}

    return _core_run_parallel_read_collectors(
        source_grep_task,
        mentioned_files_task,
        timeout_seconds=READ_COLLECTOR_TIMEOUT_SECONDS,
    )


def _analyze_question(question: str, *, client: ChatClient | None) -> dict[str, Any]:
    return _core_analyze_question(client, question, signals=_analysis_signals(question))


def _normalize_analysis_payload(question: str, parsed: dict[str, Any]) -> dict[str, Any]:
    return _core_normalize_analysis_payload(question, parsed, signals=_analysis_signals(question))


def _llm_bootstrap_agent(
    client: ChatClient,
    question: str,
    *,
    conversation_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _core_bootstrap_agent(
        client,
        question,
        signals=_analysis_signals(question),
        conversation_context=conversation_context,
        extra_queries=_ngram_queries(question),
    )


def _default_coverage_mode(question: str, intent: str) -> str:
    return _core_default_coverage_mode(intent, comparison_question=_asks_comparison_question(question))


def _analysis_signals(question: str) -> AnalysisSignals:
    return AnalysisSignals(
        count_question=_looks_like_count_question(question),
        file_inventory=_asks_file_inventory(question),
        symbol_inventory=_asks_symbol_inventory(question),
        specific_evidence_lookup=_asks_specific_evidence_lookup(question),
        comparison_question=_asks_comparison_question(question),
        guessed_subject=_guess_subject(question),
        guessed_unit=_guess_unit(question),
    )


def _plan_queries(question: str, *, client: ChatClient | None, analysis: dict[str, Any] | None = None) -> list[str]:
    analysis = analysis or {}
    fallback_queries = [
        question,
        *_exact_token_queries(question),
        *_cjk_phrase_queries(question),
        str(analysis.get("subject") or ""),
        *_uploaded_queries(question),
        *_keyword_queries(question),
        *_ngram_queries(question),
    ]
    return _core_plan_queries(
        client,
        question,
        analysis=analysis,
        fallback_queries=fallback_queries,
        extra_queries=_ngram_queries(question),
    )


def _expand_queries(
    root: Path,
    question: str,
    queries: list[str],
    project_map: dict[str, Any],
    analysis: dict[str, Any],
) -> list[str]:
    dynamic_terms = _string_list(analysis.get("dynamic_focus_terms"))
    knowledge_terms = _knowledge_expansion_terms(root, " ".join([question, str(analysis.get("subject") or "")]))
    return _core_expand_queries(
        queries,
        project_map=project_map,
        dynamic_terms=dynamic_terms,
        knowledge_terms=knowledge_terms,
        limit=8,
    )


def _knowledge_expansion_terms(root: Path, text: str) -> list[str]:
    return _core_knowledge_expansion_terms(root, text)


def _web_search_for_expansion(
    client: WebSearchClient,
    question: str,
    queries: list[str],
) -> dict[str, Any]:
    return _core_web_search_for_expansion(
        client,
        question,
        queries,
        secret_predicate=looks_like_secret,
        dedupe_queries=lambda values, limit: _dedupe_queries(values, limit=limit),
        keyword_terms=_keyword_terms,
    )


def _can_web_search_question(question: str) -> bool:
    return _core_can_web_search_text(question, secret_predicate=looks_like_secret)


def _web_expansion_terms(results: list[WebSearchResult]) -> list[str]:
    return _core_web_expansion_terms(
        results,
        keyword_terms=_keyword_terms,
        dedupe_terms=lambda values, limit: _dedupe_queries(values, limit=limit),
    )


def _dedupe_web_results(results: list[WebSearchResult]) -> list[WebSearchResult]:
    return _core_dedupe_web_results(results)


def _looks_like_count_question(question: str) -> bool:
    lowered = question.casefold()
    count_markers = (
        "多少",
        "几个",
        "几份",
        "几条",
        "几篇",
        "几周",
        "一共",
        "总共",
        "总数",
        "数量",
        "how many",
        "count",
    )
    return any(marker in lowered for marker in count_markers)


def _asks_file_inventory(question: str) -> bool:
    lowered = question.casefold()
    has_inventory_verb = any(marker in lowered for marker in ("list", "show", "what", "which", "有哪些", "列出", "显示", "都有什么"))
    has_file_noun = any(marker in lowered for marker in ("file", "files", "文件", "目录", "path", "paths"))
    has_type_hint = any(
        marker in lowered
        for marker in (
            "python",
            ".py",
            "test",
            "tests",
            "config",
            "configuration",
            "doc",
            "docs",
            "document",
            "测试",
            "配置",
            "文档",
        )
    )
    return has_file_noun and (has_inventory_verb or has_type_hint)


def _asks_specific_evidence_lookup(question: str) -> bool:
    tokens = [
        token
        for token in re.findall(r"[A-Za-z0-9_./:-]{4,}", question)
        if token.casefold() not in ENGLISH_QUERY_STOPWORDS
    ]
    distinctive = [
        token
        for token in tokens
        if len(token) >= 8
        and (
            any(char.isupper() for char in token)
            or any(char.isdigit() for char in token)
            or "_" in token
            or "/" in token
            or ":" in token
        )
    ]
    return len(distinctive) >= 2


def _asks_line_range(question: str) -> bool:
    return _core_asks_line_range(question)


def _parse_line_range_request(question: str) -> tuple[str, int, int] | None:
    return _core_parse_line_range_request(question)


def _asks_symbol_inventory(question: str) -> bool:
    lowered = question.casefold()
    has_inventory_verb = any(marker in lowered for marker in ("list", "show", "what", "which", "有哪些", "列出", "显示", "都有什么"))
    has_symbol_noun = any(
        marker in lowered
        for marker in (
            "function",
            "functions",
            "class",
            "classes",
            "symbol",
            "symbols",
            "method",
            "methods",
            "import",
            "imports",
            "config keys",
            "函数",
            "方法",
            "类",
            "符号",
            "导入",
            "配置键",
        )
    )
    mentions_file = bool(re.search(r"[\w./\\-]+\.[A-Za-z0-9]{1,8}", question))
    return has_symbol_noun and (has_inventory_verb or mentions_file)


def _guess_subject(question: str) -> str:
    text = re.sub(r"[?？。！!]", " ", question).strip()
    patterns = [
        r"(?:多少|几个|几份|几条|几篇|几周|数量|总数)(?:个|份|条|篇|周|的)?\s*([\u4e00-\u9fffA-Za-z0-9_./:-]{2,})",
        r"(?:一共|总共|共有|有)\s*(?:多少|几个|几份|几条|几篇|几周)?(?:个|份|条|篇|周|的)?\s*([\u4e00-\u9fffA-Za-z0-9_./:-]{2,})",
        r"(?:count|how many)\s+([A-Za-z0-9_./:-]{2,})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            subject = _trim_subject(match.group(1))
            if subject:
                return subject
    terms = _keyword_terms(text)
    return " ".join(terms[:4]) if terms else text[:40]


def _guess_unit(question: str) -> str:
    for unit in ("周", "份", "篇", "条", "个", "file", "files"):
        if unit in question.casefold():
            return unit
    return ""


def _trim_subject(value: str) -> str:
    text = value.strip()
    text = re.sub(r"^(的|了|有|是|为|关于)+", "", text)
    text = re.sub(r"(在哪里|是什么|有哪些|有多少|多少|几个|几份|几条|几篇)$", "", text)
    return text[:80].strip()


def _keyword_terms(question: str) -> list[str]:
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9_./:-]{2,}", question.casefold()):
        if token not in ENGLISH_QUERY_STOPWORDS:
            terms.append(token)
    for block in re.findall(r"[\u4e00-\u9fff]{2,}", question):
        if len(block) <= 6:
            terms.append(block)
        else:
            terms.extend(_cjk_ngrams(block, min_n=2, max_n=4)[:10])
    stop = {
        "什么",
        "怎么",
        "如何",
        "这个",
        "这些",
        "文件",
        "请问",
        "帮我",
        "一共",
        "总共",
        "多少",
        "几个",
        "几份",
        "几条",
        "几篇",
        "数量",
    }
    result: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term not in stop and term not in seen:
            seen.add(term)
            result.append(term)
    return result


def _ngram_queries(question: str) -> list[str]:
    terms = _keyword_terms(question)
    cjk_terms = [term for term in terms if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", term)]
    if not cjk_terms:
        return []
    joined = " ".join(cjk_terms[:8])
    compact = " ".join(term for term in terms[:8] if len(term) >= 2)
    return _dedupe_queries([joined, compact])


def _cjk_ngrams(text: str, *, min_n: int, max_n: int) -> list[str]:
    result: list[str] = []
    for size in range(min_n, max_n + 1):
        for index in range(0, max(0, len(text) - size + 1)):
            result.append(text[index : index + size])
    return result


def _aggregate_count(
    root: Path,
    question: str,
    existing_hits: list[SearchHit],
    analysis: dict[str, Any],
    *,
    limit: int,
) -> tuple[list[SearchHit], dict[str, Any]]:
    subject = str(analysis.get("subject") or _guess_subject(question))
    terms = _dedupe_queries([subject, *_keyword_terms(question), *_keyword_terms(subject)])
    return _core_aggregate_count(
        root,
        question,
        existing_hits,
        analysis,
        subject=subject,
        terms=terms,
        limit=limit,
        index_filename=INDEX_FILENAME,
        build_index_fn=build_index,
        relevance_scorer=lambda haystack: _fuzzy_relevance(terms, haystack),
    )


def _looks_like_week_count_question(question: str, analysis: dict[str, Any]) -> bool:
    return _core_looks_like_week_count_question(question, analysis)


def _aggregate_week_count(
    question: str,
    candidates: list[SearchHit],
    analysis: dict[str, Any],
    *,
    limit: int,
) -> tuple[list[SearchHit], dict[str, Any]]:
    subject = str(analysis.get("subject") or _guess_subject(question))
    terms = _dedupe_queries([subject, *_keyword_terms(question), *_keyword_terms(subject)])
    return _core_aggregate_week_count(
        question,
        candidates,
        analysis,
        subject=subject,
        terms=terms,
        limit=limit,
        relevance_scorer=lambda haystack: _fuzzy_relevance(terms, haystack),
    )


def _week_markers(text: str, *, source_path: str, span: str) -> list[dict[str, Any]]:
    return _core_week_markers(text, source_path=source_path, span=span)


def _aggregate_line_range(root: Path, question: str, *, source_root: Path | None = None, limit: int) -> tuple[list[SearchHit], dict[str, Any]]:
    return _core_aggregate_line_range(
        root,
        question,
        source_root=source_root,
        limit=limit,
        index_filename=INDEX_FILENAME,
        build_index_fn=build_index,
    )


def _source_line_range_hit(
    normalized_root: Path,
    source_root: Path,
    requested_path: str,
    start_line: int,
    end_line: int,
) -> tuple[SearchHit | None, dict[str, Any]]:
    return _core_source_line_range_hit(normalized_root, source_root, requested_path, start_line, end_line)


def _resolve_source_file(source_root: Path, requested_path: str) -> Path | None:
    return _core_resolve_source_file(source_root, requested_path)


def _read_source_text(path: Path) -> str:
    return _core_read_source_text(path)


def _aggregate_file_inventory(root: Path, question: str, *, limit: int) -> tuple[list[SearchHit], dict[str, Any]]:
    return _core_aggregate_file_inventory(
        root,
        question,
        limit=limit,
        index_filename=INDEX_FILENAME,
        build_index_fn=build_index,
    )


def _aggregate_symbol_inventory(root: Path, question: str, *, limit: int) -> tuple[list[SearchHit], dict[str, Any]]:
    return _core_aggregate_symbol_inventory(
        root,
        question,
        limit=limit,
        index_filename=INDEX_FILENAME,
        build_index_fn=build_index,
        english_stopwords=ENGLISH_QUERY_STOPWORDS,
    )


def _symbol_inventory_source_patterns(question: str) -> list[str]:
    return _core_symbol_inventory_source_patterns(question, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _list_candidate_files(
    root: Path,
    question: str,
    existing_hits: list[SearchHit],
    analysis: dict[str, Any],
    *,
    limit: int,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    subject = str(analysis.get("subject") or _guess_subject(question))
    terms = _dedupe_queries([subject, *_keyword_terms(question), *_keyword_terms(subject)])
    inventory_hits = _inventory_scan(root, terms, limit=limit)
    return _core_build_candidate_file_hits(
        [*existing_hits, *inventory_hits],
        terms=terms,
        fuzzy_relevance=_fuzzy_relevance,
        limit=limit,
    )


def _read_file_mirrors(
    root: Path,
    question: str,
    candidate_files: list[dict[str, Any]],
    analysis: dict[str, Any],
    *,
    limit: int,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    if not candidate_files:
        return [], []
    threshold = _file_candidate_threshold(question, analysis)
    selected = [
        _with_candidate_confidence(question, analysis, item, threshold=threshold)
        for item in candidate_files
        if isinstance(item, dict)
    ]
    selected = [item for item in selected if float(item.get("confidence") or 0) >= threshold]
    selected.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    selected = selected[:limit]
    return _core_read_file_mirrors(
        root,
        selected,
        threshold=threshold,
        evidence_text_selector=lambda text: _file_mirror_evidence_text(text, question, analysis),
    )


def _with_candidate_confidence(
    question: str,
    analysis: dict[str, Any],
    item: dict[str, Any],
    *,
    threshold: int | None = None,
) -> dict[str, Any]:
    return _core_with_candidate_confidence(
        item,
        inputs=CandidateConfidenceInputs(
            focus_terms=_focus_terms(question, analysis),
            fallback_terms=_keyword_terms(question),
            threshold=_file_candidate_threshold(question, analysis) if threshold is None else threshold,
            code_or_reference_requested=_asks_code_snippet(question) or _asks_reference_location(question),
        ),
        term_in_text=_term_in_text,
        fuzzy_relevance=_fuzzy_relevance,
        path_mentioned=lambda source_path: _path_mentioned(question, source_path),
    )


def _file_mirror_evidence_text(text: str, question: str, analysis: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    terms = _dedupe_queries([*_focus_terms(question, analysis), *_keyword_terms(question)], limit=18)
    summary_like = str(analysis.get("intent") or "").casefold() in {"summary", "count", "list"} or _needs_cross_file_coverage(question, analysis)
    evidence_text, meta = _select_file_evidence_text(
        text,
        terms,
        summary_like=summary_like,
        direct_char_limit=FILE_MIRROR_DIRECT_CHAR_LIMIT,
        focused_char_budget=FILE_MIRROR_FOCUSED_CHAR_BUDGET,
        segment_chars=FILE_MIRROR_SEGMENT_CHARS,
    )
    page_span = _best_markdown_page_span(text, terms)
    if page_span:
        meta["span"] = page_span
    return evidence_text, meta


def _inspect_candidate_files(
    root: Path,
    question: str,
    candidate_files: list[dict[str, Any]],
    analysis: dict[str, Any],
    *,
    limit: int,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    if not candidate_files:
        return [], []
    wants_structure = _asks_structured_inspect(question)
    terms = _dedupe_queries([str(analysis.get("subject") or ""), *_keyword_terms(question)], limit=12)
    return _core_inspect_candidate_files(
        root,
        candidate_files,
        terms=terms,
        wants_structure=wants_structure,
        inspect_path_fn=inspect_path,
        relevance_scorer=lambda text: _fuzzy_relevance(terms, text),
        path_mentioned_fn=lambda source_path: _path_mentioned(question, source_path),
        limit=limit,
    )


def _asks_structured_inspect(question: str) -> bool:
    lowered = question.casefold()
    markers = (
        "inspect",
        "overview",
        "structure",
        "metadata",
        "manifest",
        "attributes",
        "chunks",
        "tags",
        "概览",
        "结构",
        "元数据",
        "标签",
        "属性",
        "证据块",
        "有哪些内容",
        "里面有什么",
    )
    return any(marker in lowered or marker in question for marker in markers)


def _path_mentioned(question: str, source_path: str) -> bool:
    normalized_question = question.replace("\\", "/").casefold()
    source_folded = source_path.replace("\\", "/").casefold()
    basename = Path(source_path).name.casefold()
    return (source_folded and source_folded in normalized_question) or (basename and basename in normalized_question)


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _rank_evidence(
    question: str,
    hits: list[SearchHit],
    analysis: dict[str, Any],
    *,
    limit: int,
    candidate_sources: list[str] | None = None,
) -> tuple[list[SearchHit], dict[str, Any]]:
    terms = _dedupe_queries([str(analysis.get("subject") or ""), *_keyword_terms(question)])
    return _core_rank_evidence(
        question,
        hits,
        analysis,
        terms=terms,
        limit=limit,
        options=EvidenceRankingOptions(
            needs_cross_file_coverage=_needs_cross_file_coverage(question, analysis),
            comparison_required=_asks_comparison_question(question),
            wants_code=_asks_code_snippet(question),
            wants_reference=_asks_reference_location(question),
            asks_concrete_value=_asks_concrete_value_question(question),
            asks_structured_inspect=_asks_structured_inspect(question),
        ),
        predicates=EvidenceRankingPredicates(
            covers_focus=lambda hit: _hit_covers_focus_terms(question, analysis, hit),
            fuzzy_relevance=_fuzzy_relevance,
            hit_has_concrete_value=_hit_has_concrete_value,
            hit_has_reference_line=lambda hit: _hit_has_reference_line(question, hit),
            gate_decision=lambda hit: _evidence_gate_decision(question, analysis, hit),
        ),
        candidate_sources=candidate_sources,
    )


def _gate_ranked_evidence(question: str, analysis: dict[str, Any], hits: list[SearchHit]) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    return _core_gate_ranked_evidence(hits, lambda hit: _evidence_gate_decision(question, analysis, hit))


def _evidence_gate_decision(question: str, analysis: dict[str, Any], hit: SearchHit) -> dict[str, Any]:
    focus_terms = _focus_terms(question, analysis)
    haystack = " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text[:3000], " ".join(hit.tags)])
    focus_hits = [term for term in focus_terms if _term_in_hit(term, hit)]
    relevance = _fuzzy_relevance(focus_terms or _keyword_terms(question), haystack)
    collector_score = float(hit.collector_score or 0.0)
    strong_path = _path_mentioned(question, hit.source_path) or "mentioned_file" in hit.reason or "mentioned_source_file" in hit.reason
    concrete_required = _asks_concrete_value_question(question)
    threshold = _evidence_gate_threshold(question, analysis, focus_terms)
    return _decide_evidence_gate(
        EvidenceGateSignals(
            focus_term_count=len(focus_terms),
            focus_hit_count=len(focus_hits),
            relevance=relevance,
            collector_score=collector_score,
            strong_path=strong_path,
            deep_collector=hit.collector in {"inspect_candidate_files", "read_mentioned_files", "aggregate_evidence"},
            structured_aggregate=hit.reason in {"line_range"} or "line_range" in hit.reason or "aggregate" in hit.reason,
            authoritative_type=hit.evidence_type in {"runtime_code", "test", "config", "memory"},
            conversation_context="conversation_context" in hit.tags,
            concrete_required=concrete_required,
            has_concrete_value=_hit_has_concrete_value(hit),
            aggregate_collector=hit.collector == "aggregate_evidence",
            agent_collect_evidence=hit.collector == "agent_collect_evidence",
            read_source_files=hit.collector == "read_source_files",
            agent_requested_search="agent requested search" in hit.collector_notes,
            has_source_path=bool(hit.source_path),
        ),
        threshold=threshold,
    )


def _evidence_gate_threshold(question: str, analysis: dict[str, Any], focus_terms: list[str]) -> int:
    return _core_evidence_gate_threshold(
        has_focus_terms=bool(focus_terms),
        concrete_required=_asks_concrete_value_question(question),
        needs_cross_file_coverage=_needs_cross_file_coverage(question, analysis),
        comparison_required=_asks_comparison_question(question),
        intent=str(analysis.get("intent") or ""),
    )


def _append_note(notes: str, extra: str) -> str:
    if not notes:
        return extra
    return f"{notes}; {extra}"


def _verify_evidence(question: str, hits: list[SearchHit], analysis: dict[str, Any]) -> dict[str, Any]:
    _ = analysis
    return _core_verify_evidence(question, hits, comparison_required=_asks_comparison_question(question))


def _needs_cross_file_coverage(question: str, analysis: dict[str, Any]) -> bool:
    if _asks_code_snippet(question) or _asks_reference_location(question) or _asks_specific_evidence_lookup(question):
        return False
    if str(analysis.get("coverage_mode") or "").casefold() == "cross_file":
        return True
    return analysis.get("intent") == "summary"


def _adaptive_evidence_limit(
    question: str,
    analysis: dict[str, Any],
    ranked_all: list[SearchHit],
    *,
    requested_limit: int,
    candidate_sources: list[str] | None = None,
) -> int:
    return _core_adaptive_evidence_limit(
        analysis,
        ranked_all,
        requested_limit=requested_limit,
        candidate_sources=candidate_sources,
        needs_cross_file_coverage=_needs_cross_file_coverage(question, analysis),
        comparison_required=_asks_comparison_question(question),
    )


def _diverse_source_hits(hits: list[SearchHit], *, limit: int, per_source_cap: int = 2) -> list[SearchHit]:
    return _core_diverse_source_hits(hits, limit=limit, per_source_cap=per_source_cap)


def _cap_low_value_duplicates(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    return _core_cap_low_value_duplicates(hits, limit=limit)


def _focus_evidence_quality(question: str, analysis: dict[str, Any], hits: list[SearchHit]) -> dict[str, Any]:
    focus_terms = _focus_terms(question, analysis)
    if not focus_terms:
        return {"sufficient": True, "reason": "no_focus_terms", "focus_terms": [], "covered_focus_terms": []}
    covered: list[str] = []
    for term in focus_terms:
        if any(_term_in_hit(term, hit) for hit in hits):
            covered.append(term)
    required = min(len(focus_terms), 2 if len(focus_terms) >= 2 else 1)
    sufficient = len(covered) >= required
    return {
        "sufficient": sufficient,
        "reason": "focus_terms_covered" if sufficient else "missing_focus_terms",
        "focus_terms": focus_terms,
        "covered_focus_terms": covered,
    }


def _hit_covers_focus_terms(question: str, analysis: dict[str, Any], hit: SearchHit) -> bool:
    focus_terms = _focus_terms(question, analysis)
    if not focus_terms:
        return True
    covered = [term for term in focus_terms if _term_in_hit(term, hit)]
    return len(covered) >= min(len(focus_terms), 2 if len(focus_terms) >= 2 else 1)


def _dynamic_focus_terms(root: Path, question: str, analysis: dict[str, Any], project_map: dict[str, Any]) -> list[str]:
    return _core_dynamic_focus_terms(
        root,
        question,
        analysis,
        project_map,
        index_filename=INDEX_FILENAME,
        allow_wide_terms=_needs_cross_file_coverage(question, analysis),
        english_stopwords=ENGLISH_QUERY_STOPWORDS,
    )


def _dynamic_focus_candidates(question: str, analysis: dict[str, Any], project_map: dict[str, Any]) -> list[str]:
    return _core_dynamic_focus_candidates(
        question,
        analysis,
        project_map,
        english_stopwords=ENGLISH_QUERY_STOPWORDS,
    )


def _cjk_entity_candidates(text: str) -> list[str]:
    return _core_cjk_entity_candidates(text)


def _metadata_focus_stats(conn: sqlite3.Connection, term: str, *, limit: int) -> dict[str, Any]:
    return _core_metadata_focus_stats(conn, term, limit=limit)


def _term_specificity_score(term: str) -> float:
    return _core_term_specificity_score(term)


def _normalize_focus_term(term: str) -> str:
    return _core_normalize_focus_term(term)


def _fallback_focus_terms(question: str) -> list[str]:
    return _core_fallback_focus_terms(question, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _focus_terms(question: str, analysis: dict[str, Any]) -> list[str]:
    return _core_focus_terms(question, analysis, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _term_in_hit(term: str, hit: SearchHit) -> bool:
    return _core_term_in_hit(term, hit)


def _collector_scoring_signals(question: str, analysis: dict[str, Any], *, query: str | None = None) -> CollectorScoringSignals:
    return CollectorScoringSignals(
        focus_terms=_focus_terms(question, analysis),
        question_terms=_keyword_terms(question),
        query_terms=_keyword_terms(query or ""),
        intent=str(analysis.get("intent") or "").casefold(),
        wants_code=_asks_code_snippet(question),
        wants_reference=_asks_reference_location(question),
        asks_concrete_value=_asks_concrete_value_question(question),
        needs_cross_file_coverage=_needs_cross_file_coverage(question, analysis),
        comparison_required=_asks_comparison_question(question),
    )


def _collector_scoring_predicates(question: str) -> CollectorScoringPredicates:
    return CollectorScoringPredicates(
        term_in_hit=_term_in_hit,
        term_in_text=_term_in_text,
        fuzzy_relevance=_fuzzy_relevance,
        path_mentioned=lambda source_path: _path_mentioned(question, source_path),
        hit_has_concrete_value=_hit_has_concrete_value,
    )


def _score_collected_hits(
    collector: str,
    question: str,
    analysis: dict[str, Any],
    hits: list[SearchHit],
    *,
    query: str | None = None,
) -> list[SearchHit]:
    return _core_score_collected_hits(
        collector,
        hits,
        signals=_collector_scoring_signals(question, analysis, query=query),
        predicates=_collector_scoring_predicates(question),
    )


def _collector_score_hit(
    collector: str,
    question: str,
    analysis: dict[str, Any],
    hit: SearchHit,
    *,
    query: str | None = None,
) -> tuple[float, str]:
    return _core_collector_score_hit(
        collector,
        hit,
        signals=_collector_scoring_signals(question, analysis, query=query),
        predicates=_collector_scoring_predicates(question),
    )


def _with_collector_score(hit: SearchHit, collector: str, scored: tuple[float, str]) -> SearchHit:
    return _core_with_collector_score(hit, collector, scored)


def _asks_concrete_value_question(question: str) -> bool:
    lowered = question.casefold()
    markers = (
        "value",
        "color",
        "colour",
        "hex",
        "rgb",
        "token",
        "version",
        "date",
        "price",
        "parameter",
        "config",
        "standard",
        "spec",
        "色值",
        "颜色",
        "标准色",
        "版本",
        "日期",
        "价格",
        "参数",
        "配置",
        "规格",
        "规范",
    )
    return any(marker in lowered or marker in question for marker in markers)


def _hit_has_concrete_value(hit: SearchHit) -> bool:
    metadata_prefixes = (
        "File type:",
        "Status:",
        "Tags:",
        "Chunk count:",
        "Symbols:",
        "Imports:",
        "Config keys:",
        "Segments:",
        "Chunks:",
    )
    raw_text = " ".join([hit.summary, hit.text])
    text = "\n".join(
        line
        for line in raw_text.splitlines()
        if not line.strip().startswith(metadata_prefixes)
    )
    return bool(
        re.search(r"#[0-9A-Fa-f]{3,8}\b", text)
        or re.search(r"\brgba?\s*\(", text, flags=re.IGNORECASE)
        or re.search(r"\bsk-[A-Za-z0-9_-]{6,}\b", text)
        or re.search(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+){2,}\b", text)
        or re.search(r"\b[A-Za-z_][\w.-]*\s*[:=]\s*['\"]?(?:#[0-9A-Fa-f]{3,8}|v?\d[\w.-]*|true|false|[A-Z][A-Z0-9_]{2,})\b", text)
        or re.search(r"\b\d+(?:\.\d+)?\s*(?:px|rem|em|kg|g|mm|cm|m|hz|khz|mhz|v|w|nm|n·m|nm|%|元|美元|rmb|usd)\b", text, flags=re.IGNORECASE)
        or re.search(r"\bv?\d+\.\d+(?:\.\d+)?\b", text, flags=re.IGNORECASE)
    )


def _coverage_check(
    question: str,
    hits: list[SearchHit],
    analysis: dict[str, Any],
    *,
    requested_limit: int,
    available_sources: list[str],
    high_value_sources: list[str] | None = None,
) -> dict[str, Any]:
    selected_sources = _dedupe_queries([hit.source_path for hit in hits if hit.source_path], limit=80)
    available_sources = _dedupe_queries(available_sources, limit=80)
    high_value_sources = _dedupe_queries(high_value_sources or [], limit=80)
    needs_cross_file = _needs_cross_file_coverage(question, analysis)
    evidence_goal = str(analysis.get("evidence_goal") or "").strip()
    stop_when = str(analysis.get("stop_when") or "").strip()
    concrete_required = _asks_concrete_value_question(question)
    concrete_sources = _dedupe_queries([hit.source_path for hit in hits if _hit_has_concrete_value(hit)], limit=80)
    focus_quality = _focus_evidence_quality(question, analysis, hits)
    stop_terms = _retrieval_query_terms(stop_when)
    stop_condition_met = not stop_terms or all(any(_term_in_hit(term, hit) for hit in hits) for term in stop_terms)
    return _decide_coverage(
        CoverageSignals(
            has_ranked_hits=bool(hits),
            requested_limit=requested_limit,
            selected_sources=selected_sources,
            available_sources=available_sources,
            high_value_sources=high_value_sources,
            concrete_sources=concrete_sources,
            concrete_required=concrete_required,
            needs_cross_file_coverage=needs_cross_file,
            comparison_required=_asks_comparison_question(question),
            evidence_goal=evidence_goal,
            stop_when=stop_when,
            stop_condition_met=stop_condition_met,
            focus_quality=FocusQuality(
                sufficient=bool(focus_quality.get("sufficient")),
                reason=str(focus_quality.get("reason") or ""),
                focus_terms=_string_list(focus_quality.get("focus_terms")),
                covered_focus_terms=_string_list(focus_quality.get("covered_focus_terms")),
            ),
        )
    )


def _supplement_round_limit(coverage: dict[str, Any], analysis: dict[str, Any]) -> int:
    return _core_supplement_round_limit(coverage, analysis)


def _agent_tool_round_limit(*, agent_tool_stage: str, coverage: dict[str, Any], analysis: dict[str, Any]) -> int:
    return _core_agent_tool_round_limit(stage=agent_tool_stage, coverage=coverage, analysis=analysis)


def _supplement_missing_source_evidence(
    root: Path,
    question: str,
    candidate_files: list[dict[str, Any]],
    selected_hits: list[SearchHit],
    analysis: dict[str, Any],
    *,
    missing_sources: list[str],
    limit: int,
) -> tuple[list[SearchHit], dict[str, Any]]:
    if not missing_sources:
        return [], {"count": 0, "policy": "skipped: no missing sources"}
    missing_set = set(missing_sources)
    candidates = [
        item
        for item in candidate_files
        if isinstance(item, dict)
        and str(item.get("source_path") or "") in missing_set
    ]
    inspect_hits, inspections = _inspect_candidate_files(root, question, candidates, analysis, limit=limit)
    return inspect_hits, {
        "count": len(inspect_hits),
        "inspected_source_count": len(inspections),
        "missing_sources": missing_sources[:30],
        "files": inspections[:20],
        "policy": "Coverage supplement only reads already discovered candidate files; it does not invent biased domain knowledge.",
    }


def _read_evidence_limit(question: str, analysis: dict[str, Any], hits: list[SearchHit], *, requested_limit: int) -> int:
    return _core_read_evidence_limit(
        hits,
        requested_limit=requested_limit,
        needs_cross_file_coverage=_needs_cross_file_coverage(question, analysis),
        comparison_required=_asks_comparison_question(question),
    )


def _run_read_only_validation(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    hits: list[SearchHit],
    project_map: dict[str, Any],
    *,
    source_root: Path | None = None,
) -> dict[str, Any]:
    terms = _core_read_only_validation_terms(analysis, _keyword_terms(question), hits, limit=8)
    command_validation_needed = _core_should_run_read_only_validation(
        hits,
        project_map,
        ReadOnlyValidationSignals(
            intent=str(analysis.get("intent") or ""),
            asks_code_snippet=_asks_code_snippet(question),
            asks_reference_location=_asks_reference_location(question),
            asks_concrete_value=_asks_concrete_value_question(question),
            asks_definition_location=_asks_definition_location(question),
        ),
    )
    return _core_run_read_only_validation(
        root,
        terms,
        should_run=command_validation_needed,
        source_root=source_root,
        index_filename=INDEX_FILENAME,
        secret_predicate=looks_like_secret,
    )


def _asks_comparison_question(question: str) -> bool:
    lowered = question.casefold()
    if re.search(r"\b(compare|comparison|difference|differences|diff|conflict|conflicts|disagree|disagreement|versus|vs)\b", lowered):
        return True
    return any(marker in lowered for marker in ("对比", "比较", "差异", "区别", "冲突", "矛盾", "不一致", "哪里不同", "有什么不同"))


def _source_grep_evidence(
    normalized_root: Path,
    source_root: Path | None,
    question: str,
    analysis: dict[str, Any],
    queries: list[str],
    *,
    limit: int,
) -> tuple[list[SearchHit], dict[str, Any]]:
    if source_root is None or not source_root.exists():
        return [], {"count": 0, "terms": [], "policy": "skipped: no source_root"}
    if analysis.get("intent") in {"count", "list"}:
        return [], {"count": 0, "terms": [], "policy": "skipped: aggregate inventory/count question"}
    terms = _source_grep_terms(question, analysis, queries)
    path_filters = _source_grep_path_filters(question)
    return _core_source_grep_evidence(
        normalized_root,
        source_root,
        terms=terms,
        path_filters=path_filters,
        should_scan=_should_scan_source_grep(normalized_root, source_root, question, analysis, path_filters),
        limit=limit,
        time_budget_seconds=SOURCE_GREP_TIME_BUDGET_SECONDS,
        file_budget=SOURCE_GREP_FILE_BUDGET,
        index_filename=INDEX_FILENAME,
        evidence_preview=lambda hit: _evidence_preview(hit, max_text=300),
    )


def _source_grep_terms(question: str, analysis: dict[str, Any], queries: list[str]) -> list[str]:
    focus_terms = _focus_terms(question, analysis)
    if focus_terms:
        terms = [*focus_terms]
        for term in focus_terms:
            if not re.fullmatch(r"[\u4e00-\u9fff]+", str(term or "")):
                terms.extend(_retrieval_query_terms(term))
    else:
        terms = [
            str(analysis.get("subject") or ""),
            *_exact_token_queries(question),
            *_keyword_terms(question),
        ]
        for query in queries[:4]:
            terms.extend(_exact_token_queries(query))
            terms.extend(_keyword_terms(query)[:8])
    clean_terms: list[str] = []
    for term in terms:
        clean = str(term).strip().strip("`'\"")
        if len(clean) < 2 or looks_like_secret(clean):
            continue
        if clean.casefold() in ENGLISH_QUERY_STOPWORDS:
            continue
        clean_terms.append(clean)
    return _dedupe_queries(clean_terms, limit=16)


def _should_scan_source_grep(
    normalized_root: Path,
    source_root: Path,
    question: str,
    analysis: dict[str, Any],
    path_filters: list[str],
) -> bool:
    _ = (normalized_root, source_root)
    return _core_should_scan_source_grep(
        path_filters=path_filters,
        wants_code_snippet=_asks_code_snippet(question),
        wants_reference_location=_asks_reference_location(question),
        wants_concrete_value=_asks_concrete_value_question(question),
        coverage_mode=str(analysis.get("coverage_mode") or ""),
    )


def _inventory_scan(root: Path, terms: list[str], *, limit: int) -> list[SearchHit]:
    return _core_inventory_scan(
        root,
        terms,
        limit=limit,
        index_filename=INDEX_FILENAME,
        build_index_fn=build_index,
        relevance_scorer=lambda haystack: _fuzzy_relevance(terms, haystack),
    )


def _inventory_all_chunks(root: Path, *, limit: int) -> list[SearchHit]:
    return _core_inventory_all_chunks(root, limit=limit, index_filename=INDEX_FILENAME, build_index_fn=build_index)


def _row_to_search_hit(row: sqlite3.Row, *, score: float, reason: str) -> SearchHit:
    return _core_row_to_search_hit(row, score=score, reason=reason)


def _context_evidence_hits(root: Path, context: dict[str, Any], *, limit: int) -> list[SearchHit]:
    citations = [item for item in (context.get("citations") or []) if isinstance(item, dict)]
    if not citations:
        context_text = " ".join(
            str(item.get("content") or "")
            for item in (context.get("messages") or [])
            if isinstance(item, dict)
        )
        terms = _keyword_terms(context_text)
        if not terms:
            return []
        return [
            SearchHit(
                chunk_id=f"context:{hit.chunk_id}",
                source_path=hit.source_path,
                normalized_path=hit.normalized_path,
                span=hit.span,
                text=hit.text,
                summary=hit.summary,
                tags=[*hit.tags, "conversation_context"],
                evidence_type=hit.evidence_type,
                score=min(hit.score, 70),
                reason="context_text",
            )
            for hit in retrieve(root, " ".join(terms[:8]), limit=limit)
        ]
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    hits: list[SearchHit] = []
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        for citation in citations[: min(limit, 8)]:
            source_path = str(citation.get("source_path") or "").strip()
            span = str(citation.get("span") or "").strip()
            if not source_path:
                continue
            rows = []
            if span:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM chunks
                    WHERE source_path = ? AND span = ?
                    ORDER BY span
                    LIMIT 2
                    """,
                    (source_path, span),
                ).fetchall()
            if not rows:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM chunks
                    WHERE source_path = ?
                    ORDER BY span
                    LIMIT 2
                    """,
                    (source_path,),
                ).fetchall()
            for row in rows:
                hit = _row_to_search_hit(row, score=70, reason="context_citation")
                hits.append(
                    SearchHit(
                        chunk_id=f"context:{hit.chunk_id}",
                        source_path=hit.source_path,
                        normalized_path=hit.normalized_path,
                        span=hit.span,
                        text=hit.text,
                        summary=hit.summary,
                        tags=[*hit.tags, "conversation_context"],
                        evidence_type=hit.evidence_type,
                        score=hit.score,
                        reason="context_citation",
                    )
                )
    finally:
        conn.close()
    if hits:
        return hits[:limit]
    fallback_hits: list[SearchHit] = []
    for citation in citations[: min(limit, 8)]:
        source_path = str(citation.get("source_path") or "").strip()
        if not source_path:
            continue
        span = str(citation.get("span") or "").strip()
        summary = str(citation.get("summary") or "").strip()
        fallback_hits.append(
            SearchHit(
                chunk_id=f"context:{stable_hash(source_path + span + summary)}",
                source_path=source_path,
                normalized_path="context://citation",
                span=span,
                text=summary,
                summary=summary,
                tags=["conversation_context"],
                evidence_type=str(citation.get("evidence_type") or "generic"),
                score=50,
                reason="context_citation",
            )
        )
    return fallback_hits


def _read_mentioned_files(root: Path, question: str, *, source_root: Path | None = None, limit: int) -> list[SearchHit]:
    return _core_read_mentioned_files(
        root,
        question,
        source_root=source_root,
        limit=limit,
        index_filename=INDEX_FILENAME,
        build_index_fn=build_index,
    )


def _read_mentioned_source_files(
    normalized_root: Path,
    source_root: Path | None,
    mentioned_sources: list[str],
    *,
    limit: int,
) -> list[SearchHit]:
    return _core_read_mentioned_source_files(normalized_root, source_root, mentioned_sources, limit=limit)


def _source_text_chunks(
    source_path: str,
    text: str,
    *,
    evidence_type: str,
    tags: list[str],
    limit: int,
    max_chars: int = 2400,
) -> list[SearchHit]:
    return _core_source_text_chunks(
        source_path,
        text,
        evidence_type=evidence_type,
        tags=tags,
        limit=limit,
        max_chars=max_chars,
    )


def _source_text_chunk(source_path: str, start_line: int, end_line: int, text: str, evidence_type: str, tags: list[str]) -> SearchHit:
    return _core_source_text_chunk(source_path, start_line, end_line, text, evidence_type, tags)


def _fuzzy_relevance(terms: list[str], haystack: str) -> float:
    folded = haystack.casefold()
    score = 0.0
    for term in terms:
        text = str(term).strip().casefold()
        if not text:
            continue
        if text in folded:
            score += 8 + min(len(text), 8)
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]{2,}", text):
            ratio = _cjk_overlap_ratio(text, folded)
            if ratio <= 0:
                continue
            if ratio >= 0.72:
                score += 4 + min(len(text), 10) * ratio
    return score


def _uploaded_queries(question: str) -> list[str]:
    queries: list[str] = []
    queries.extend(re.findall(r"（([^）]+)）", question))
    queries.extend(re.findall(r"\(([^)]+)\)", question))
    queries.extend(re.findall(r"(_agent_workspace/uploads/[^\s。；，,]+)", question))
    names = re.findall(r"已上传文件：(.+?)。", question, flags=re.DOTALL)
    for item in names:
        queries.extend(part.strip(" 、,，") for part in re.split(r"[、,，]", item) if part.strip())
    return queries


def _exact_token_queries(question: str) -> list[str]:
    return _core_exact_token_queries(question, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _cjk_phrase_queries(question: str) -> list[str]:
    return _core_cjk_phrase_queries(question)


def _keyword_queries(question: str) -> list[str]:
    useful = [term for term in _keyword_terms(question) if not term.startswith("_agent_workspace")]
    if not useful:
        return []
    compact = " ".join(useful[:8])
    return [compact] if compact and compact != question else []


def _execute_llm_tool_requests(
    root: Path,
    question: str,
    requests: list[dict[str, Any]],
    *,
    analysis: dict[str, Any],
    limit: int,
    source_root: Path | None = None,
    web_search_client: WebSearchClient | None = None,
) -> AgentToolExecutionResult:
    context = AgentToolContext(
        root=root,
        question=question,
        analysis=analysis,
        limit=limit,
        source_root=source_root,
        web_search_client=web_search_client,
    )
    executor = _build_agent_tool_executor(context)
    result = executor.execute(
        requests,
        collect_fallback_queries=_dedupe_queries([question, str(analysis.get("subject") or "")], limit=4),
    )
    return result


def _build_agent_tool_executor(
    context: AgentToolContext,
) -> AgentToolExecutor:
    root = context.root
    question = context.question
    analysis = context.analysis
    limit = context.limit
    source_root = context.source_root

    def collect_evidence_tool(collect_queries: list[str]) -> tuple[list[SearchHit], list[dict[str, Any]], dict[str, Any]]:
        collected = _collect_initial_evidence(
            root,
            question,
            analysis,
            collect_queries,
            source_root=source_root,
            context_hits=[],
            limit=limit,
            round_start=0,
        )
        scored_hits = _score_collected_hits("agent_collect_evidence", question, analysis, list(collected.merged.values()))
        return scored_hits, collected.file_mirror_evidence, {
            "queries": collect_queries,
            "elapsed_ms": collected.collection_elapsed_ms,
            "collector_sum_ms": collected.collector_sum_ms,
            "collector_count": len(collected.collector_batches),
            "collectors": collected.collector_batches,
            "tool_calls": collected.tool_calls,
        }

    def search_query_tool(query: str) -> tuple[list[SearchHit], dict[str, Any]]:
        started = time.perf_counter()
        raw_hits = retrieve(root, query, limit=max(3, min(limit, 12)))
        scored_hits = _score_collected_hits("agent_search_queries", question, analysis, raw_hits, query=query)
        accepted_hits, file_gate = _gate_query_hits_by_file(question, analysis, scored_hits, query=query)
        return accepted_hits, {
            "query": query,
            "elapsed_ms": _elapsed_ms(started),
            "raw_hit_count": len(raw_hits),
            "accepted_hit_count": len(accepted_hits),
            "accepted_files": file_gate.get("accepted_files", [])[:8],
            "rejected_files": file_gate.get("rejected_files", [])[:8],
        }

    return AgentToolExecutor(
        collect_evidence=collect_evidence_tool,
        resolve_file_mirrors=lambda paths, reason: _candidate_files_for_requested_paths(
            root,
            paths,
            index_filename=INDEX_FILENAME,
            clean_path=_clean_tool_requested_path,
            reason=reason,
        ),
        read_source_files=lambda paths, reason: _read_source_files_tool(
            root,
            source_root,
            question,
            analysis,
            paths,
            reason=reason,
        ),
        search_query=search_query_tool,
        web_search=lambda queries: _run_agent_web_search_tool(context.web_search_client, question, queries),
        merge_candidates=lambda candidates: _merge_candidate_files([], candidates)[:limit],
        read_file_mirrors=lambda candidates: _read_file_mirrors(root, question, candidates, analysis, limit=limit),
        dedupe_web_results=_dedupe_web_results,
        web_result_preview=_web_result_preview,
        evidence_preview=_evidence_preview,
    )


def _run_agent_web_search_tool(
    client: WebSearchClient | None,
    question: str,
    queries: list[str],
) -> tuple[list[WebSearchResult], dict[str, Any]]:
    return _core_run_agent_web_search_tool(
        client,
        question,
        queries,
        secret_predicate=looks_like_secret,
        dedupe_queries=lambda values, limit: _dedupe_queries(values, limit=limit),
        web_result_preview=lambda item, max_text: _web_result_preview(item, max_text=max_text),
    )


def _read_source_files_tool(
    normalized_root: Path,
    source_root: Path | None,
    question: str,
    analysis: dict[str, Any],
    paths: list[str],
    *,
    reason: str,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    return _core_read_source_files(
        normalized_root,
        source_root,
        paths,
        reason=reason,
        clean_path_fn=_clean_tool_requested_path,
        evidence_text_selector=lambda text: _file_mirror_evidence_text(text, question, analysis),
    )


def _tool_request_from_answer_text(text: str) -> dict[str, Any]:
    return _tool_request_from_text(text)


def _compose_llm_answer(
    client: ChatClient,
    question: str,
    hits: list[SearchHit],
    *,
    analysis: dict[str, Any] | None = None,
    aggregation: dict[str, Any] | None = None,
    read_only_checks: dict[str, Any] | None = None,
    web_results: list[WebSearchResult] | None = None,
    coverage: dict[str, Any] | None = None,
    tools_enabled: bool = True,
    stop_reason: str = "",
) -> str:
    evidence = _compose_local_evidence_payload(question, analysis or {}, hits)
    web_evidence = [_web_result_preview(item, max_text=900) for item in (web_results or [])[:5]]
    messages = _build_compose_answer_messages(
        question=question,
        analysis=analysis or {},
        evidence=evidence,
        available_tools=_agent_tool_specs(),
        tool_response_format=_agent_tool_response_format(),
        base_system_prompt=_compose_answer_system_prompt(),
        tool_protocol_text=_agent_tool_protocol_text(),
        aggregation=aggregation or {},
        coverage=coverage or {},
        read_only_checks=read_only_checks or {},
        web_evidence=web_evidence,
        available_ranked_hits=len(hits),
        tools_enabled=tools_enabled,
        stop_reason=stop_reason,
    )
    response = client.chat(
        messages,
        max_tokens=2600,
        temperature=0.1,
    )
    return response.strip()


def _compose_local_evidence_payload(question: str, analysis: dict[str, Any], hits: list[SearchHit]) -> list[dict[str, Any]]:
    options = ComposeEvidenceOptions(
        intent=str(analysis.get("intent") or ""),
        needs_cross_file_coverage=_needs_cross_file_coverage(question, analysis),
        comparison_required=_asks_comparison_question(question),
        concrete_required=_asks_concrete_value_question(question),
    )
    return _core_compose_local_evidence_payload(
        hits,
        options,
        evidence_preview=lambda hit, max_text: _evidence_preview(hit, max_text=max_text),
    )


def _compose_fallback_answer(
    question: str,
    hits: list[SearchHit],
    queries: list[str],
    *,
    analysis: dict[str, Any] | None = None,
    aggregation: dict[str, Any] | None = None,
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
    web_results: list[WebSearchResult] | None = None,
    project_map: dict[str, Any] | None = None,
    display_question: str | None = None,
) -> str:
    return _core_compose_fallback_answer(
        question,
        hits,
        queries,
        hooks=FallbackAnswerHooks(
            direct_answer=_fallback_direct_answer,
            looks_like_table_aggregate_question=_looks_like_table_aggregate_question,
            snippet_providers=[
                _fallback_reference_location,
                lambda current_question, current_hits: _fallback_symbol_location(current_question, project_map or {}, current_hits),
                _fallback_code_snippet,
                _fallback_config_answer,
                _fallback_direct_answer,
                _fallback_comparison_answer,
                _fallback_hit_location,
            ],
        ),
        analysis=analysis,
        aggregation=aggregation,
        read_only_checks=read_only_checks,
        llm_error=llm_error,
        display_question=display_question,
        web_results=[
            {"title": item.title, "url": item.url}
            for item in (web_results or [])
        ],
    )


def _fallback_direct_answer(question: str, hits: list[SearchHit]) -> str:
    return _core_fallback_direct_answer(
        question,
        hits,
        path_mentioned=lambda source_path: _path_mentioned(question, source_path),
        table_answer=_extract_markdown_table_answer,
    )


def _fallback_comparison_answer(question: str, hits: list[SearchHit]) -> str:
    return _core_fallback_comparison_answer(
        question,
        hits,
        asks_comparison_question=_asks_comparison_question,
    )


def _compose_direct_table_fallback(
    question: str,
    table_answer: str,
    hits: list[SearchHit],
    queries: list[str],
    *,
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
) -> str:
    return _core_compose_direct_table_fallback(
        question,
        table_answer,
        hits,
        queries,
        read_only_checks=read_only_checks,
        llm_error=llm_error,
    )


def _fallback_reference_location(question: str, hits: list[SearchHit]) -> str:
    return _core_fallback_reference_location(question, hits, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _fallback_symbol_location(question: str, project_map: dict[str, Any], hits: list[SearchHit]) -> str:
    return _core_fallback_symbol_location(question, project_map, hits, keyword_terms=_keyword_terms(question))


def _fallback_config_answer(question: str, hits: list[SearchHit]) -> str:
    terms = {term.casefold() for term in _keyword_terms(question)}
    return _core_fallback_config_answer(question, hits, terms)


def _asks_definition_location(question: str) -> bool:
    return _core_asks_definition_location(question)


def _asks_reference_location(question: str) -> bool:
    return _core_asks_reference_location(question)


def _hit_has_reference_line(question: str, hit: SearchHit) -> bool:
    return _core_hit_has_reference_line(question, hit, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _reference_lines(question: str, hit: SearchHit) -> list[tuple[int, str]]:
    return _core_reference_lines(question, hit, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _reference_terms(question: str) -> list[str]:
    return _core_reference_terms(question, english_stopwords=ENGLISH_QUERY_STOPWORDS)


def _is_definition_line(line: str, names: list[str]) -> bool:
    return _core_is_definition_line(line, names)


def _is_import_only_line(line: str) -> bool:
    return _core_is_import_only_line(line)


def _fallback_hit_location(question: str, hits: list[SearchHit]) -> str:
    return _core_fallback_hit_location(question, hits)


def _asks_location(question: str) -> bool:
    return _core_asks_location(question)


def _extract_markdown_table_answer(question: str, text: str) -> str:
    return _core_extract_markdown_table_answer(question, text, keyword_terms=_keyword_terms(question))


def _looks_like_table_aggregate_question(question: str) -> bool:
    return _core_looks_like_table_aggregate_question(question)


def _table_aggregate_mode(question: str) -> str:
    return _core_table_aggregate_mode(question)


def _extract_markdown_table_aggregate_answer(question: str, headers: list[str], rows: list[list[str]]) -> str:
    return _core_extract_markdown_table_aggregate_answer(
        question,
        headers,
        rows,
        keyword_terms=_keyword_terms(question),
    )


def _extract_markdown_table_row_count_answer(question: str, headers: list[str], rows: list[list[str]]) -> str:
    return _core_extract_markdown_table_row_count_answer(
        question,
        headers,
        rows,
        keyword_terms=_keyword_terms(question),
    )


def _table_row_filter_terms(question: str, headers: list[str]) -> list[str]:
    return _core_table_row_filter_terms(question, headers, keyword_terms=_keyword_terms(question))


def _matches_table_header_term(term: str, header_terms: set[str]) -> bool:
    return _core_matches_table_header_term(term, header_terms)


def _table_row_label_parts(question: str, headers: list[str], row: list[str], *, numeric_index: int) -> list[str]:
    return _core_table_row_label_parts(question, headers, row, numeric_index=numeric_index)


def _column_has_numeric_values(rows: list[list[str]], index: int) -> bool:
    return _core_column_has_numeric_values(rows, index)


def _parse_table_number(value: str) -> float | None:
    return _core_parse_table_number(value)


def _format_table_number(value: float) -> str:
    return _core_format_table_number(value)


def _markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    return _core_markdown_tables(text)


def _markdown_table_rows(text: str) -> list[list[str]]:
    return _core_markdown_table_rows(text)


def _compose_count_fallback(
    question: str,
    hits: list[SearchHit],
    queries: list[str],
    analysis: dict[str, Any],
    aggregation: dict[str, Any],
    *,
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
) -> str:
    return _core_compose_count_fallback(
        question,
        hits,
        queries,
        analysis,
        aggregation,
        read_only_checks=read_only_checks,
        llm_error=llm_error,
    )


def _compose_line_range_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    return _core_compose_line_range_fallback(question, hits, aggregation, llm_error=llm_error)


def _compose_file_inventory_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    return _core_compose_file_inventory_fallback(question, hits, aggregation, llm_error=llm_error)


def _compose_symbol_inventory_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    return _core_compose_symbol_inventory_fallback(question, hits, aggregation, llm_error=llm_error)


def _citations(hits: list[SearchHit]) -> list[dict[str, Any]]:
    return _core_citations_from_hits(hits)


def _hits_result(hits: list[SearchHit]) -> dict[str, Any]:
    return _core_hits_result(hits)


def _evidence_preview(hit: SearchHit, *, max_text: int = 700) -> dict[str, Any]:
    return _core_evidence_preview(hit, max_text=max_text)


def _web_result_preview(item: WebSearchResult, *, max_text: int = 500) -> dict[str, Any]:
    return _core_web_result_preview(item, max_text=max_text)


def _dedupe_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def _redact_message_for_log(message: str) -> str:
    if looks_like_secret(message):
        return "[redacted sensitive message]"
    return message


def _dedupe_queries(values: list[str], *, limit: int = 6) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]



