from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from ..retrieval import SearchHit


TOOL_STEP_LABELS: dict[str, str] = {
    "analyze_question": "分析问题意图",
    "project_map": "读取项目地图",
    "plan_queries": "规划检索词",
    "expand_queries": "扩展检索词",
    "retrieve": "召回证据",
    "source_grep": "扫描源文件",
    "read_mentioned_files": "读取指定文件",
    "list_candidate_files": "列出候选文件",
    "inspect_candidate_files": "检查候选文件结构",
    "read_file_mirrors": "读取文件镜像",
    "aggregate_evidence": "聚合证据",
    "rank_evidence": "精排证据",
    "verify_evidence": "验证证据",
    "read_evidence": "读取证据片段",
    "read_only_command": "只读验证",
    "web_search": "WebSearch 辅助",
    "compose_answer": "组织最终回答",
    "llm_tool_request": "Agent 判断是否继续调用工具",
    "llm_requested_tool": "执行 Agent 请求的工具",
    "compose_tool_request": "最终回答模型请求工具",
    "compose_requested_tool": "执行最终回答模型请求的工具",
    "agent_initial_tool_request": "Agent 首轮选择工具",
    "agent_initial_requested_tool": "执行 Agent 首轮工具",
    "agent_initial_tool_fallback": "默认首轮证据收集",
}


def citations_from_hits(hits: list[SearchHit]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for hit in hits:
        key = (hit.source_path, hit.span)
        if key in seen:
            continue
        seen.add(key)
        result.append(asdict(hit.citation()))
    return result


def split_answer_for_display(
    answer_text: str,
    citations: list[dict[str, Any]],
    hits: list[SearchHit],
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    _ = answer_text
    steps = evidence_chain_steps(tool_calls)
    evidence_items = citation_evidence_items(citations, hits)
    return {
        "evidence_chain": {
            "summary": evidence_chain_summary(citations, hits, steps),
            "steps": steps,
            "citations": evidence_items,
        },
    }


def citation_evidence_items(citations: list[dict[str, Any]], hits: list[SearchHit]) -> list[dict[str, Any]]:
    evidence_items = [
        {
            "source_path": citation.get("source_path", ""),
            "span": citation.get("span", ""),
            "evidence_type": citation.get("evidence_type", ""),
            "summary": citation.get("summary", ""),
        }
        for citation in citations[:12]
    ]
    if evidence_items:
        return evidence_items
    return [
        {
            "source_path": hit.source_path,
            "span": hit.span,
            "evidence_type": hit.evidence_type,
            "summary": hit.summary or hit.text[:240],
        }
        for hit in hits[:8]
    ]


def evidence_chain_steps(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for call in tool_calls:
        name = str(call.get("name") or "")
        if name not in TOOL_STEP_LABELS:
            continue
        result = call.get("result") if isinstance(call.get("result"), dict) else {}
        count = result.get("count")
        if count is None and isinstance(result.get("evidence"), list):
            count = len(result.get("evidence") or [])
        if count is None and isinstance(result.get("queries"), list):
            count = len(result.get("queries") or [])
        steps.append(
            {
                "round": call.get("round"),
                "name": name,
                "label": TOOL_STEP_LABELS[name],
                "count": count,
            }
        )
    return steps


def evidence_chain_summary(citations: list[dict[str, Any]], hits: list[SearchHit], steps: list[dict[str, Any]]) -> str:
    citation_count = len(citations)
    hit_count = len(hits)
    step_count = len(steps)
    if citation_count or hit_count:
        return f"共执行 {step_count} 个检索/验证步骤，命中 {hit_count} 条证据，形成 {citation_count} 条引用。"
    return f"共执行 {step_count} 个步骤，但没有形成可引用证据。"


def build_answer_result(
    *,
    display_question: str,
    context_prompt: str,
    answer_text: str,
    hits: list[SearchHit],
    file_evidence: list[dict[str, Any]],
    read_only_checks: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    query_plan: list[str],
    collector_batches: list[dict[str, Any]],
    timing: dict[str, int],
    web_results: list[Any],
    web_result_preview: Callable[[Any, int], dict[str, Any]],
) -> dict[str, Any]:
    citations = citations_from_hits(hits)
    split_answer = split_answer_for_display(answer_text, citations, hits, tool_calls)
    return {
        "question": display_question,
        "contextualized_question": context_prompt,
        "answer": answer_text,
        **split_answer,
        "citations": citations,
        "web_citations": [web_result_preview(item, 220) for item in web_results[:5]],
        "hits": [asdict(hit) for hit in hits],
        "file_evidence": file_evidence,
        "read_only_checks": read_only_checks,
        "tool_calls": tool_calls,
        "query_plan": query_plan,
        "collector_batches": collector_batches,
        "timing": dict(timing),
    }


__all__ = [
    "TOOL_STEP_LABELS",
    "build_answer_result",
    "citation_evidence_items",
    "citations_from_hits",
    "evidence_chain_steps",
    "evidence_chain_summary",
    "split_answer_for_display",
]
