from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import json

from ..agent_protocol import (
    agent_tool_protocol_text,
    agent_tool_response_format,
    agent_tool_specs,
    parse_agent_tool_requests,
    parse_json_object,
    tool_scheduler_system_prompt,
)
from ..llm import ChatClient
from .query_planning import dedupe_queries, string_list


@dataclass(frozen=True, slots=True)
class AnalysisSignals:
    count_question: bool = False
    file_inventory: bool = False
    symbol_inventory: bool = False
    specific_evidence_lookup: bool = False
    comparison_question: bool = False
    guessed_subject: str = ""
    guessed_unit: str = ""


def analyze_question(client: ChatClient | None, question: str, *, signals: AnalysisSignals) -> dict[str, Any]:
    if client is not None:
        try:
            response = client.chat(build_analyze_question_messages(question), max_tokens=500, temperature=0)
            parsed = parse_json_object(response)
            return normalize_analysis_payload(question, parsed, signals=signals)
        except Exception:
            pass
    return fallback_analysis(signals)


def build_analyze_question_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": analyze_question_system_prompt()},
        {"role": "user", "content": question},
    ]


def plan_queries(
    client: ChatClient | None,
    question: str,
    *,
    analysis: dict[str, Any],
    fallback_queries: list[str],
    extra_queries: list[str] | None = None,
) -> list[str]:
    if client is not None:
        try:
            response = client.chat(
                build_plan_queries_messages(question, analysis=analysis),
                max_tokens=600,
                temperature=0,
            )
            parsed = parse_json_object(response)
            queries = string_list(parsed.get("queries"))
            if queries:
                return dedupe_queries([question, str(analysis.get("subject") or ""), *queries, *(extra_queries or [])])
        except Exception:
            pass
    return dedupe_queries(fallback_queries)


def build_plan_queries_messages(question: str, *, analysis: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": plan_queries_system_prompt()},
        {"role": "user", "content": json.dumps({"question": question, "analysis": analysis}, ensure_ascii=False)},
    ]


def plan_queries_system_prompt() -> str:
    return (
        "为文件知识库问答生成 3-6 个检索 query。只返回严格 JSON："
        "{\"queries\":[\"...\"]}。第一个 query 应保持用户原问题。"
        "后续 query 要覆盖：主题短语、可能的文件名/路径、同义词、属性 tags、标题词、时间或数量单位。"
        "如果问题是具体属性/数值/标准/规范查询，query 必须同时包含对象词和属性词，"
        "并扩展可能的值形态，例如 color/colour/#hex/RGB/token/spec/standard/brand/VI/manual。"
        "如果用户暗示答案在 PDF、手册、规范、表格、图片或视频里，至少生成一个包含该文件类型或资料类型的 query。"
        "不要只生成宽泛主题词；宽泛词只能辅助召回，不能替代精准属性词。"
        "如果是 count/list 问题，至少给一个能召回候选文件清单的宽查询。"
    )


def analyze_question_system_prompt() -> str:
    return (
        "分析用户问题要怎样检索文件库。只返回严格 JSON："
        "{\"intent\":\"qa|count|list|summary\", \"subject\":\"...\", \"unit\":\"\", "
        "\"needs_inventory\":true|false, "
        "\"coverage_mode\":\"direct|cross_file|comparison|inventory\", "
        "\"evidence_goal\":\"...\", \"stop_when\":\"...\"}。"
        "count 用于询问数量、多少个、几份、几周、总数这类问题；"
        "coverage_mode 要根据问题语义决定："
        "direct 表示单点事实或闲聊式问答；cross_file 表示需要覆盖多个候选文件/多份资料后才能回答；"
        "comparison 表示需要对比冲突或差异；inventory 表示需要目录/符号/数量清单。"
        "evidence_goal 要写成可验证的证据目标，例如“找到明确包含标准色值/#HEX 的品牌规范证据”，"
        "而不是笼统写“找到相关资料”。"
        "stop_when 写清楚什么证据条件才算够，不要用固定证据条数当停止条件；"
        "直接事实题也必须要求证据覆盖问题中的关键属性/值/对象。"
        "如果问题问颜色、色值、尺寸、版本、参数、价格、日期、配置值、token 等具体属性，"
        "stop_when 必须要求读到具体值及其出处；只有标题、文件名、粗略摘要或弱关键词匹配不算够。"
        "如果用户提示 PDF/手册/规范/标准/表格/图片/视频中可能有答案，"
        "把候选文件细读作为 stop_when 的一部分。subject 是要查找或计数的对象，不要写答案。"
    )


def fallback_analysis(signals: AnalysisSignals) -> dict[str, Any]:
    if signals.count_question:
        intent = "count"
    elif (signals.file_inventory or signals.symbol_inventory) and not signals.specific_evidence_lookup:
        intent = "list"
    else:
        intent = "qa"
    return {
        "intent": intent,
        "subject": signals.guessed_subject,
        "unit": signals.guessed_unit,
        "needs_inventory": intent in {"count", "list"},
        "coverage_mode": default_coverage_mode(intent, comparison_question=signals.comparison_question),
        "evidence_goal": "",
        "stop_when": "",
    }


def normalize_analysis_payload(question: str, parsed: dict[str, Any], *, signals: AnalysisSignals) -> dict[str, Any]:
    intent = str(parsed.get("intent") or "qa")
    if intent not in {"qa", "count", "list", "summary"}:
        intent = "qa"
    if intent == "list" and signals.specific_evidence_lookup:
        intent = "qa"
    coverage_mode = str(parsed.get("coverage_mode") or "").strip().casefold()
    if coverage_mode not in {"direct", "cross_file", "comparison", "inventory"}:
        coverage_mode = default_coverage_mode(intent, comparison_question=signals.comparison_question)
    return {
        "intent": intent,
        "subject": str(parsed.get("subject") or signals.guessed_subject).strip(),
        "unit": str(parsed.get("unit") or signals.guessed_unit).strip(),
        "needs_inventory": bool(parsed.get("needs_inventory", intent in {"count", "list"})) and intent in {"count", "list"},
        "coverage_mode": coverage_mode,
        "evidence_goal": str(parsed.get("evidence_goal") or "").strip()[:300],
        "stop_when": str(parsed.get("stop_when") or "").strip()[:300],
    }


def default_coverage_mode(intent: str, *, comparison_question: bool) -> str:
    if comparison_question:
        return "comparison"
    if intent in {"count", "list"}:
        return "inventory"
    if intent == "summary":
        return "cross_file"
    return "direct"


def bootstrap_agent(
    client: ChatClient,
    question: str,
    *,
    signals: AnalysisSignals,
    conversation_context: dict[str, Any] | None = None,
    extra_queries: list[str] | None = None,
) -> dict[str, Any]:
    try:
        response = client.chat(
            build_bootstrap_messages(question, conversation_context=conversation_context),
            max_tokens=1000,
            temperature=0,
        )
        parsed = parse_json_object(response)
    except Exception:
        return {}
    return bootstrap_result_from_payload(
        question,
        parsed,
        signals=signals,
        extra_queries=extra_queries or [],
    )


def build_bootstrap_messages(
    question: str,
    *,
    conversation_context: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": bootstrap_system_prompt()},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": question,
                    "conversation_context": conversation_context or {},
                    "available_tools": agent_tool_specs(),
                    "tool_response_format": agent_tool_response_format(),
                },
                ensure_ascii=False,
            ),
        },
    ]


def bootstrap_system_prompt() -> str:
    return (
        tool_scheduler_system_prompt("bootstrap")
        + "\n\n"
        + "Agent bootstrap planner. Return strict JSON only. "
        "You may provide analysis, planned query strings, and an optional initial tool decision. "
        "Use the latest user instruction as primary; conversation context is only reference. "
        "Schema: {\"analysis\":{...},\"queries\":[...],\"needs_tools\":true|false,\"reason\":\"...\",\"initial_tools\":[...]}. "
        "The analysis object should include intent, subject, unit, needs_inventory, coverage_mode, evidence_goal, stop_when."
        + agent_tool_protocol_text()
    )


def bootstrap_result_from_payload(
    question: str,
    parsed: dict[str, Any],
    *,
    signals: AnalysisSignals,
    extra_queries: list[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    analysis_raw = parsed.get("analysis")
    if isinstance(analysis_raw, dict):
        result["analysis"] = normalize_analysis_payload(question, analysis_raw, signals=signals)
    queries = string_list(parsed.get("queries") or parsed.get("planned_queries"))
    if queries:
        subject = str((result.get("analysis") or {}).get("subject") or "")
        result["queries"] = dedupe_queries([question, subject, *queries, *extra_queries])
    tool_payload = {
        "needs_tools": parsed.get("needs_tools"),
        "reason": parsed.get("reason"),
        "tool_requests": parsed.get("tool_requests") or parsed.get("initial_tools") or parsed.get("tools"),
    }
    requests = parse_agent_tool_requests(tool_payload)
    if requests or parsed.get("needs_tools") is not None:
        result["tool_decision"] = {
            "needs_tools": bool(parsed.get("needs_tools") and requests),
            "reason": str(parsed.get("reason") or ""),
            "tool_requests": requests,
        }
    if not (result.get("analysis") or result.get("queries") or result.get("tool_decision")):
        return {}
    return result


__all__ = [
    "AnalysisSignals",
    "analyze_question",
    "analyze_question_system_prompt",
    "bootstrap_agent",
    "bootstrap_result_from_payload",
    "bootstrap_system_prompt",
    "build_analyze_question_messages",
    "build_bootstrap_messages",
    "build_plan_queries_messages",
    "default_coverage_mode",
    "fallback_analysis",
    "plan_queries",
    "plan_queries_system_prompt",
    "normalize_analysis_payload",
]
