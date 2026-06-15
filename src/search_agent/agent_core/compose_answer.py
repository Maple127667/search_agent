from __future__ import annotations

import json
from typing import Any


def build_compose_answer_messages(
    *,
    question: str,
    analysis: dict[str, Any],
    evidence: list[dict[str, Any]],
    available_tools: list[dict[str, Any]],
    tool_response_format: dict[str, Any],
    base_system_prompt: str,
    tool_protocol_text: str,
    aggregation: dict[str, Any] | None = None,
    coverage: dict[str, Any] | None = None,
    read_only_checks: dict[str, Any] | None = None,
    web_evidence: list[dict[str, Any]] | None = None,
    available_ranked_hits: int | None = None,
    tools_enabled: bool = True,
    stop_reason: str = "",
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": compose_answer_system_content(
                base_system_prompt=base_system_prompt,
                tool_protocol_text=tool_protocol_text,
                tools_enabled=tools_enabled,
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                compose_answer_payload(
                    question=question,
                    analysis=analysis,
                    evidence=evidence,
                    available_tools=available_tools,
                    tool_response_format=tool_response_format,
                    aggregation=aggregation,
                    coverage=coverage,
                    read_only_checks=read_only_checks,
                    web_evidence=web_evidence,
                    available_ranked_hits=available_ranked_hits,
                    tools_enabled=tools_enabled,
                    stop_reason=stop_reason,
                ),
                ensure_ascii=False,
            ),
        },
    ]


def compose_answer_system_content(*, base_system_prompt: str, tool_protocol_text: str, tools_enabled: bool = True) -> str:
    if not tools_enabled:
        return (
            "你是一个基于工具检索证据回答的中文 agent。工具循环已经停止，本轮不能再请求任何工具。"
            "禁止返回 JSON、needs_tools、tool_requests 或工具调用协议；必须输出自然语言最终答案。"
            "优先根据 local_evidence 回答；使用本地证据时必须引用 source_path 和 span。"
            "如果证据仍不足或冲突，说明已经获得了哪些证据、仍缺什么、为什么不能给出确定结论。"
            "不要把内部停止原因或 LLM 错误当作面向用户的错误；只把它转成可理解的证据不足说明。"
            "local_evidence 中 evidence_granularity=file_mirror 的条目是文件的归一化 Markdown 镜像，"
            "应按文件级证据综合，不要只按 chunk 标题段提前结束。"
            "最终回答使用一个统一回复，不要拆成“简要回答/详细回答”两段。"
            "开头直接给实质结论，不要写寒暄或元说明。"
        )
    system_prefix = base_system_prompt + "\n\nLegacy notes:\n"
    return (
        system_prefix
        + "你是一个基于工具检索证据回答的中文 agent。优先根据 local_evidence 回答。"
        "如果 question 中包含上下文，必须遵循其中标注的当前最后一条用户指令；"
        "历史上下文只能作为参考，不能覆盖或改写最后一条用户指令。"
        "使用本地证据时必须引用 source_path 和 span；证据不足或冲突时明确说明。"
        "local_evidence 里的 collector、collector_score、collector_notes 是证据收集工具的自评。"
        "local_evidence 中 evidence_granularity=file_mirror 的条目是文件的归一化 Markdown 镜像，"
        "优先按完整文件证据阅读；不要把它当作普通 chunk 或标题摘要。"
        "local_evidence 是工具链已经筛选和读取过的证据窗口；如果里面有多条不同来源证据，必须综合这些证据回答，"
        "不要因为其中某一条是粗读或标题段，就把整个回答提前结束为“目前只读到某段”。"
        "rank_evidence 已经用 evidence_gate 过滤掉与原问题相关度或置信度太低的召回结果；"
        "你只能把 local_evidence 当作可用证据，不要复活未提供的低置信度召回。"
        "coverage_state 是工具链对证据覆盖度的参考信号，不是最终结论；"
        "你必须自己比较 question、coverage_state 和 local_evidence。"
        "不要因为 coverage_state.should_continue 为 true 就自动请求工具；"
        "只有当你亲自判断 local_evidence 无法回答核心问题且可用工具能补足时，才返回 tool_requests。"
        "coverage_state 显示的缺口只能提示你复核证据窗口；"
        "如果你判断已有证据已经覆盖 question 的核心要求，就直接回答并说明依据，"
        "不要为了满足 coverage_state 而额外请求工具。"
        "如果你亲自判断证据确实不足，而且缺口可以通过 available_tools 补足，才返回 tool_requests。"
        "如果 local_evidence 仍然和 question 的核心要求有差距，必须明确说明差距是什么，"
        "例如缺少具体值、缺少目标文件细读、缺少跨文件覆盖，而不是用不相干证据补齐结论。"
        "collector_score 低或 notes 表示 rough/weak/missing concrete value 的证据只能当线索，不能作为具体结论。"
        "回答颜色、色值、尺寸、版本、参数、日期、配置等具体值时，必须优先使用包含具体值且 collector_score 较高的证据；"
        "如果只有粗读、文件名、目录、摘要或弱关键词匹配，不要编造具体值，要明确说还需要细读对应文件。"
        "如果你判断还需要读取某个本地文件镜像才能回答，不要把“需要打开某文件”写成最终答案；"
        "此时只返回严格 JSON："
        "{\"needs_tools\":true,\"reason\":\"...\",\"tool_requests\":[{\"tool\":\"read_file_mirrors\",\"paths\":[\"source/path/or/suffix\"],\"reason\":\"...\"}]}"
        "The example above is not a tool limit; available_tools/tool_response_format is authoritative and may include search_queries, read_source_files, or web_search. "
        "可用工具以 available_tools/tool_response_format 为准；只有证据已经足够时，才返回自然语言最终答案。"
        "web_evidence 只能用于补充外部背景、术语和最新公开信息，使用时必须引用 title 和 url，"
        "并明确它不是本地知识库证据。不要把 web_evidence 推断成本地文件事实。"
        "最终回答使用一个统一回复，不要拆成“简要回答/详细回答”两段。"
        "开头直接给实质结论，不要写“好的”“根据证据”“这里是概括”这类寒暄或元说明；"
        "随后自然展开证据、出处、冲突和不确定性。"
        + tool_protocol_text
    )


def compose_answer_payload(
    *,
    question: str,
    analysis: dict[str, Any],
    evidence: list[dict[str, Any]],
    available_tools: list[dict[str, Any]],
    tool_response_format: dict[str, Any],
    aggregation: dict[str, Any] | None = None,
    coverage: dict[str, Any] | None = None,
    read_only_checks: dict[str, Any] | None = None,
    web_evidence: list[dict[str, Any]] | None = None,
    available_ranked_hits: int | None = None,
    tools_enabled: bool = True,
    stop_reason: str = "",
) -> dict[str, Any]:
    return {
        "question": question,
        "analysis": analysis or {},
        "evidence_window": {
            "provided": len(evidence),
            "available_ranked_hits": len(evidence) if available_ranked_hits is None else available_ranked_hits,
        },
        "available_tools": available_tools if tools_enabled else [],
        "tool_response_format": tool_response_format if tools_enabled else {},
        "tools_enabled": tools_enabled,
        "tool_loop_stop_reason": stop_reason,
        "aggregation": aggregation or {},
        "coverage_state": coverage or {},
        "local_evidence": evidence,
        "read_only_checks": read_only_checks or {},
        "web_evidence": web_evidence or [],
    }


__all__ = ["build_compose_answer_messages", "compose_answer_payload", "compose_answer_system_content"]
