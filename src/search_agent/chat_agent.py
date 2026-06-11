from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import configparser
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any
import json
import re
import shutil
import sqlite3
import subprocess
import time
import tomllib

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
    entry_plan_from_tool_response as _entry_plan_from_tool_response,
    entry_tool_request_payload as _entry_tool_request_payload,
    entry_tool_specs as _entry_tool_specs,
    parse_agent_tool_requests as _llm_tool_requests,
    redact_args as _redact_args,
    renumber_tool_calls as _renumber_tool_calls,
    tool_result as _tool_result,
    tool_scheduler_system_prompt as _tool_scheduler_system_prompt,
)
from .agent_runtime import (
    AgentAnswerPreparation,
    AgentComposeResult,
    AgentPlanningResult,
    AgentToolContext,
    AgentToolExecutor,
    AgentToolLoopResult,
    AgentToolRoundResult,
    AgentToolState,
    EvidenceCollectionResult,
    append_agent_tool_request,
    append_agent_tool_stop,
    merge_file_evidence_records as _merge_file_evidence_records,
    run_agent_tool_loop,
    stopped_tool_round,
)
from .indexer import INDEX_FILENAME, build_index, inspect_path
from .llm import ChatClient
from .memory import save_agent_file, save_memory, save_query_expansion
from .retrieval import SearchHit, retrieve
from .secrets import looks_like_secret, save_secret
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
) -> ChatResult:
    message = message.strip()
    if not message:
        raise ValueError("message cannot be empty")
    conversation_context = _history_context(history or [])
    agent_client = router_client or answer_client
    plan = _coerce_plan(
        _llm_plan(agent_client, message, conversation_context=conversation_context or None)
        if agent_client
        else _heuristic_plan(message),
        message,
    )
    action = str(plan.get("action") or "answer")
    args = plan.get("args") if isinstance(plan.get("args"), dict) else {}
    if action == "conversation" and conversation_context and _context_has_citations(conversation_context) and _looks_like_question_or_file_request(message):
        action = "answer"
        args = {"question": message}
    tool_calls = [
        {
            "round": 0,
            "name": "select_entry",
            "args": {"message": _redact_message_for_log(message)},
            "result": {"entry": _entry_for_action(action), "action": action, "args": _redact_args(args)},
        }
    ]
    tool_calls.append(
        {
            "round": len(tool_calls),
            "name": "agent_entry_tool_request",
            "args": {"available_tools": ENTRY_TOOL_NAMES},
            "result": _entry_tool_request_payload(action, args),
        }
    )
    root = Path(normalized_root).resolve()
    source = Path(source_root).resolve() if source_root else None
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

    if action == "save_secret":
        item = save_secret(
            root,
            name=str(args.get("name") or _secret_name(message)),
            value=str(args.get("value") or _extract_secret(message)),
            scope=str(args.get("scope") or storage_plan.get("category") or "general"),
            tags=_dedupe_strings([*_string_list(args.get("tags")), *_string_list(storage_plan.get("tags"))]),
        )
        _append_tool_call(tool_calls, "save_secret", _redact_args(args), _tool_result(item))
        _append_entry_tool_executed(tool_calls, "save_secret", item)
        return ChatResult("已保存到敏感信息库。", action, item, tool_calls)

    if action == "save_knowledge":
        item = save_query_expansion(
            root,
            triggers=_string_list(args.get("triggers") or args.get("trigger")),
            terms=_string_list(args.get("terms") or args.get("queries") or args.get("synonyms")),
            note=str(args.get("note") or message),
        )
        build_index(root)
        _append_tool_call(tool_calls, "save_query_expansion", args, _tool_result(item))
        _append_tool_call(tool_calls, "build_index", {}, {"ok": True})
        _append_entry_tool_executed(tool_calls, "save_knowledge", item)
        return ChatResult("已保存为检索扩展知识。", action, item, tool_calls)

    if action == "save_file":
        item = save_agent_file(
            root,
            relative_path=str(args.get("path") or storage_plan.get("path") or "notes/chat_note.md"),
            content=str(args.get("content") or message),
            tags=_dedupe_strings([*_string_list(args.get("tags")), *_string_list(storage_plan.get("tags"))]),
        )
        build_index(root)
        _append_tool_call(tool_calls, "save_file", args, _tool_result(item))
        _append_tool_call(tool_calls, "build_index", {}, {"ok": True})
        _append_entry_tool_executed(tool_calls, "save_file", item)
        return ChatResult(f"已保存文件：{item['path']}", action, item, tool_calls)

    if action == "save_memory":
        item = save_memory(
            root,
            title=str(args.get("title") or _memory_title(message)),
            content=str(args.get("content") or message),
            kind=str(args.get("kind") or "note"),
            category=str(args.get("category") or storage_plan.get("category") or "notes"),
            tags=_dedupe_strings([*_string_list(args.get("tags")), *_string_list(storage_plan.get("tags"))]),
        )
        build_index(root)
        _append_tool_call(tool_calls, "save_memory", args, _tool_result(item))
        _append_tool_call(tool_calls, "build_index", {}, {"ok": True})
        _append_entry_tool_executed(tool_calls, "save_memory", item)
        return ChatResult("已保存为长期记忆。", action, item, tool_calls)

    if action in {"search", "send_file"}:
        query = str(args.get("query") or message)
        hits = retrieve(root, query, limit=int(args.get("limit") or limit))
        _append_tool_call(tool_calls, "retrieve", {"query": query, "limit": int(args.get("limit") or limit)}, _hits_result(hits))
        result: dict[str, Any] = {"hits": [asdict(hit) for hit in hits], "count": len(hits)}
        if action == "send_file":
            result["files"] = _file_candidates(hits)
        _append_entry_tool_executed(
            tool_calls,
            action,
            {"query": query, "count": len(hits), "file_count": len(result.get("files") or [])},
        )
        return ChatResult(
            f"找到 {len(hits)} 条相关证据。" if action == "search" else f"找到 {len(result['files'])} 个候选文件。",
            action,
            result,
            tool_calls,
        )

    question = str(args.get("question") or message)
    answer_result, answer_tools = _answer_with_tool_loop(
        root,
        question,
        source_root=source,
        client=agent_client,
        web_search_client=web_search_client,
        conversation_context=conversation_context or None,
        limit=int(args.get("limit") or limit),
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


def _history_context(history: list[dict[str, Any]]) -> dict[str, Any]:
    if not history:
        return {}
    last_user = ""
    last_answer = ""
    messages: list[dict[str, str]] = []
    citations: list[dict[str, Any]] = []
    for item in history[-8:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").casefold()
        content = str(item.get("content") or item.get("message") or "").strip()
        if role in {"user", "assistant", "system"} and content:
            messages.append({"role": role, "content": content[:700]})
        if role == "user" and content:
            last_user = content
        if role == "assistant" and content:
            last_answer = content
        result = item.get("result")
        if isinstance(result, dict):
            for citation in result.get("citations") or []:
                if isinstance(citation, dict):
                    citations.append(
                        {
                            "source_path": str(citation.get("source_path") or ""),
                            "span": str(citation.get("span") or ""),
                            "evidence_type": str(citation.get("evidence_type") or ""),
                            "summary": str(citation.get("summary") or "")[:180],
                        }
                    )
    unique_citations: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for citation in reversed(citations):
        key = (citation["source_path"], citation["span"])
        if citation["source_path"] and key not in seen:
            seen.add(key)
            unique_citations.append(citation)
        if len(unique_citations) >= 6:
            break
    unique_citations.reverse()
    return {
        "last_user": last_user[:500],
        "last_answer": last_answer[:700],
        "messages": messages[-8:],
        "citations": unique_citations,
    }


def _context_has_citations(context: dict[str, Any] | None) -> bool:
    return bool(context and context.get("citations"))


def _looks_like_question_or_file_request(message: str) -> bool:
    text = " ".join(message.split()).strip().casefold()
    if not text:
        return False
    if text.endswith(("?", "？")):
        return True
    tokens = (
        "where",
        "what",
        "which",
        "who",
        "when",
        "how",
        "show",
        "list",
        "read",
        "find",
        "search",
        "explain",
        "summarize",
        "compare",
        "defined",
        "definition",
        "called",
        "文件",
        "检索",
        "搜索",
        "读取",
        "总结",
        "解释",
        "在哪里",
        "是什么",
    )
    return any(token in text for token in tokens)


def _contextualize_question(question: str, context: dict[str, Any] | None) -> str:
    if not context:
        return question
    lines = [
        f"当前最后一条用户指令：{question}",
        "优先级规则：必须遵循当前最后一条用户指令；以下上文只作为参考，用于理解代词、省略、背景和已有引用，不能覆盖当前指令。",
    ]
    messages = context.get("messages") or []
    if messages:
        lines.append("最近上下文（最多 8 条）：")
        for item in messages[-8:]:
            if isinstance(item, dict):
                role = str(item.get("role") or "")
                content = str(item.get("content") or "").strip()
                if content:
                    lines.append(f" - {role}: {content[:700]}")
    if context.get("last_user"):
        lines.append(f"上一轮用户问题：{context['last_user']}")
    if context.get("last_answer"):
        lines.append(f"上一轮回答摘要：{context['last_answer']}")
    citations = context.get("citations") or []
    if citations:
        lines.append("上一轮引用证据：")
        for item in citations[:6]:
            summary = f" - {item.get('source_path')} {item.get('span')} [{item.get('evidence_type')}]"
            if item.get("summary"):
                summary += f": {item.get('summary')}"
            lines.append(summary)
    lines.append("请只在有助于理解当前最后一条用户指令时使用上文，然后检索并回答当前指令。")
    return "\n".join(lines)


def _contextualized_retrieval_question(question: str, context: dict[str, Any] | None) -> str:
    if not context:
        return question
    lines = [
        f"Current user request: {question}",
        "Use the following context only to resolve pronouns or omitted subjects; the current request remains authoritative.",
    ]
    last_user = str(context.get("last_user") or "").strip()
    if last_user:
        lines.append(f"Previous user request: {last_user[:500]}")
    citations = [item for item in (context.get("citations") or []) if isinstance(item, dict)]
    if citations:
        lines.append("Prior cited evidence:")
        for item in citations[:6]:
            source = str(item.get("source_path") or "")
            span = str(item.get("span") or "")
            evidence_type = str(item.get("evidence_type") or "")
            summary = str(item.get("summary") or "")[:180]
            lines.append(f"- {source} {span} [{evidence_type}]: {summary}")
    return "\n".join(line for line in lines if line.strip())


def _llm_plan(client: ChatClient | None, message: str, *, conversation_context: dict[str, Any] | None = None) -> dict[str, Any]:
    if client is None:
        return _heuristic_plan(message)
    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Route the user message to one entry tool. Return strict JSON only. "
                        "Preferred schema: {\"needs_tools\":true,\"tool_requests\":[{\"tool\":\"conversation|answer|search|send_file|save_memory|save_file|save_secret|save_knowledge\",\"arguments\":{...},\"reason\":\"...\"}]}. "
                        "Legacy schema is still accepted: {\"action\":\"conversation|answer|search|send_file|save_memory|save_file|save_secret|save_knowledge\", \"args\":{...}}. "
                        "Use save_secret for API keys, tokens, passwords, sk-* values, or credentials. "
                        "Use save_knowledge when the user teaches retrieval synonyms, aliases, query expansion rules, or says one term should be searched as another; args should include triggers and terms arrays. "
                        "Use save_file only when the user asks to create/save a named .md/.json/.txt file. "
                        "Use save_memory for durable preferences, facts, decisions, and notes. "
                        "Use conversation for greetings, capability questions, casual chat, general knowledge questions, advice, reasoning, and any non-knowledge-base discussion that does not need local files. "
                        "Use send_file when the user asks to send, export, download, or return a file. "
                        "Use search only for explicit evidence-search commands like '只搜索', '只列出证据', or '检索一下'. "
                        "Use answer only when the user asks about local files, uploaded attachments, project/codebase contents, saved memories, evidence, citations, or explicitly asks to search/summarize/analyze the local knowledge base. "
                        "The current message is the final instruction. Context is only reference for follow-ups, pronouns, and omitted subjects; "
                        "never let context override or replace the current message."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "current_message": message,
                            "context": _planning_context(conversation_context),
                            "available_tools": _entry_tool_specs(),
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=600,
            temperature=0,
        )
        parsed = _parse_json_object(response)
    except Exception:
        return _heuristic_plan(message)
    planned = _entry_plan_from_tool_response(parsed)
    if planned:
        return planned
    if parsed.get("action") not in set(ENTRY_TOOL_NAMES):
        return _heuristic_plan(message)
    return parsed


def _planning_context(context: dict[str, Any] | None) -> dict[str, Any]:
    if not context:
        return {}
    return {
        "last_user": str(context.get("last_user") or "")[:500],
        "last_answer": str(context.get("last_answer") or "")[:700],
        "messages": [
            {
                "role": str(item.get("role") or "")[:20],
                "content": str(item.get("content") or "")[:700],
            }
            for item in (context.get("messages") or [])[-8:]
            if isinstance(item, dict)
        ],
        "citations": [
            {
                "source_path": str(item.get("source_path") or "")[:300],
                "span": str(item.get("span") or "")[:120],
                "evidence_type": str(item.get("evidence_type") or "")[:80],
                "summary": str(item.get("summary") or "")[:180],
            }
            for item in (context.get("citations") or [])[:6]
            if isinstance(item, dict)
        ],
    }


def _heuristic_plan(message: str) -> dict[str, Any]:
    if looks_like_secret(message):
        return {
            "action": "save_secret",
            "args": {
                "name": _secret_name(message),
                "value": _extract_secret(message),
                "scope": _secret_scope(message),
                "tags": ["secret"],
            },
        }
    query_expansion = _extract_query_expansion(message)
    if query_expansion:
        return {"action": "save_knowledge", "args": query_expansion}
    file_match = re.search(r"([\w./\\-]+\.(?:md|json|txt))", message, re.IGNORECASE)
    if file_match and any(token in message for token in ("保存", "写入", "存成", "save")):
        return {
            "action": "save_file",
            "args": {"path": file_match.group(1).replace("\\", "/"), "content": message, "tags": ["chat_saved"]},
        }
    if any(token in message for token in ("记一下", "记住", "保存为记忆", "长期记忆")):
        return {
            "action": "save_memory",
            "args": {"title": _memory_title(message), "content": message, "kind": "note", "tags": ["chat_memory"]},
        }
    if _is_conversation_request(message):
        return {"action": "conversation", "args": {"message": message}}
    if any(token in message for token in ("发送文件", "发文件", "发给我", "给我文件", "下载文件", "send file", "download")):
        return {"action": "send_file", "args": {"query": _strip_command_words(message)}}
    if _is_pure_search_request(message):
        return {"action": "search", "args": {"query": _strip_command_words(message)}}
    return {"action": "answer", "args": {"question": message}}


def _coerce_plan(plan: dict[str, Any], message: str) -> dict[str, Any]:
    action = str(plan.get("action") or "answer")
    if action not in set(ENTRY_TOOL_NAMES):
        return _heuristic_plan(message)
    if action in {"answer", "search"} and _is_conversation_request(message):
        return {"action": "conversation", "args": {"message": message}}
    if action == "search" and not _is_pure_search_request(message):
        args = plan.get("args") if isinstance(plan.get("args"), dict) else {}
        return {"action": "answer", "args": {"question": str(args.get("query") or args.get("question") or message)}}
    return plan


def _plan_storage(
    action: str,
    args: dict[str, Any],
    message: str,
    *,
    client: ChatClient | None,
    preferred_category: str | None = None,
) -> dict[str, Any]:
    fallback = _fallback_storage_plan(action, args, message, preferred_category=preferred_category)
    if client is None or action == "save_secret":
        return fallback
    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "为一个本地文件检索助手规划自动存储分类。只返回严格 JSON："
                        "{\"category\":\"短目录名\","
                        "\"path\":\"可选的相对路径\", \"tags\":[\"...\"], \"reason\":\"...\"}。"
                        "目录名应根据内容动态生成，保持通用、简短、可复用，不要写入任何项目偏置知识。path 只能是相对路径，不能包含 ..，"
                        "保存文件时 path 应该带 .md/.json/.txt；保存记忆时只需要 category。"
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "action": action,
                            "message": message[:2000],
                            "preferred_category": _safe_storage_category(preferred_category) if preferred_category else "",
                            "args": {key: value for key, value in args.items() if key not in {"value", "api_key", "password"}},
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=500,
            temperature=0,
        )
        parsed = _parse_json_object(response)
        plan = _sanitize_storage_plan(action, parsed, fallback)
        return _apply_preferred_category_to_plan(action, plan, preferred_category)
    except Exception:
        return fallback


def _fallback_storage_plan(
    action: str,
    args: dict[str, Any],
    message: str,
    *,
    preferred_category: str | None = None,
) -> dict[str, Any]:
    text = "\n".join(str(value) for value in [message, args.get("content"), args.get("title"), args.get("path")] if value)
    category = _safe_storage_category(preferred_category) if preferred_category else _storage_category(text, action=action)
    tags = _dedupe_strings([category, *_string_list(args.get("tags"))])
    plan: dict[str, Any] = {
        "category": category,
        "tags": tags,
        "reason": "通用本地规则分类",
    }
    if action == "save_file":
        explicit_path = str(args.get("path") or "").strip()
        path = explicit_path if explicit_path else f"{category}/{_storage_slug(text or 'chat_note')}{_agent_file_suffix(explicit_path, text)}"
        plan["path"] = _safe_storage_relative_path(path, default=f"{category}/chat_note.md")
    return plan


def _sanitize_storage_plan(action: str, parsed: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    category = _safe_storage_category(str(parsed.get("category") or fallback.get("category") or "notes"))
    tags = _dedupe_strings([category, *_string_list(parsed.get("tags")), *_string_list(fallback.get("tags"))])[:12]
    plan: dict[str, Any] = {
        "category": category,
        "tags": tags,
        "reason": str(parsed.get("reason") or fallback.get("reason") or "自动分类")[:240],
    }
    if action == "save_file":
        default_path = str(fallback.get("path") or f"{category}/chat_note.md")
        plan["path"] = _safe_storage_relative_path(str(parsed.get("path") or default_path), default=default_path)
    return plan


def _apply_preferred_category_to_plan(action: str, plan: dict[str, Any], preferred_category: str | None) -> dict[str, Any]:
    if not preferred_category:
        return plan
    category = _safe_storage_category(preferred_category)
    updated = {**plan, "category": category}
    updated["tags"] = _dedupe_strings([category, *_string_list(plan.get("tags"))])[:12]
    if action == "save_file":
        path = _safe_storage_relative_path(str(plan.get("path") or f"{category}/chat_note.md"), default=f"{category}/chat_note.md")
        if not path.startswith(f"{category}/"):
            path = f"{category}/{Path(path).name}"
        updated["path"] = path
    return updated


def _storage_category(text: str, *, action: str) -> str:
    lowered = text.casefold()
    if action == "save_knowledge":
        return "knowledge"
    if action == "save_secret":
        if any(marker in lowered for marker in ("openai", "deepseek", "api", "apikey", "api_key")):
            return "api_keys"
        return "credentials"
    if any(marker in lowered for marker in ("喜欢", "偏好", "prefer", "preference", "habit", "习惯", "爱吃", "不喜欢")):
        return "preferences"
    if any(marker in lowered for marker in ("todo", "待办", "任务", "计划", "提醒", "deadline")):
        return "tasks"
    if any(marker in lowered for marker in ("决定", "决策", "decision", "结论", "方案")):
        return "decisions"
    if any(marker in lowered for marker in ("项目", "project", "需求", "架构", "代码", "repo")):
        return "projects"
    if action == "save_file":
        return "documents"
    return "notes"


def _safe_storage_category(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(value or "")).strip("._-")
    return clean[:48] or "notes"


def _safe_storage_relative_path(value: str, *, default: str) -> str:
    clean = str(value or default).strip().replace("\\", "/").lstrip("/")
    parts = [part for part in clean.split("/") if part]
    if not parts or any(part == ".." for part in parts):
        clean = default
    suffix = Path(clean).suffix.casefold()
    if suffix not in {".md", ".json", ".txt"}:
        clean = clean.rstrip("/") + ".md"
    return clean


def _storage_slug(text: str, *, limit: int = 40) -> str:
    candidates = re.findall(r"[A-Za-z0-9_-]{2,}", text)
    if candidates:
        slug = "_".join(candidates[:4])
    else:
        slug = stable_hash(text)[:12]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", slug).strip("_").casefold()
    return slug[:limit] or "chat_note"


def _agent_file_suffix(explicit_path: str, text: str) -> str:
    suffix = Path(explicit_path).suffix.casefold()
    if suffix in {".md", ".json", ".txt"}:
        return suffix
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return ".json"
    return ".md"


def _conversation_response(message: str, client: ChatClient | None) -> str:
    if client is not None:
        try:
            return client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是一个偏文件检索和证据问答的中文助手，但普通对话不需要调用检索工具。"
                            "自然、简洁地回应；可以说明你能上传/归一化文件、多轮检索、引用证据、保存记忆。"
                        ),
                    },
                    {"role": "user", "content": message},
                ],
                max_tokens=800,
                temperature=0.3,
            ).strip()
        except Exception:
            pass
    if _is_greeting(message):
        return "你好，我在。你可以直接和我聊天，也可以把文件拖进来，让我做多轮检索、读证据并回答。"
    if any(token in message for token in ("你能做什么", "你可以做什么", "你是谁", "介绍一下")):
        return "我是一个偏检索的文件助手：可以上传和归一化文件，围绕文件做多轮工具检索与证据问答，也能保存长期记忆和受控的敏感信息。普通聊天不需要检索时，我会直接回答。"
    return "我可以直接回答这个问题；如果你希望我基于文件证据回答，可以上传文件或明确说明要检索哪个资料库。"


def _is_greeting(message: str) -> bool:
    text = " ".join(message.split()).strip().casefold()
    return text in {"你好", "您好", "hello", "hi", "hey", "在吗", "你在吗", "早上好", "晚上好"}


def _is_conversation_request(message: str) -> bool:
    text = " ".join(message.split()).strip()
    lowered = text.casefold()
    if not text:
        return False
    if "已上传文件" in text or "_agent_workspace/" in text:
        return False
    if any(token in text for token in ("搜索", "检索", "查找", "找一下", "列出", "总结", "分析", "根据", "基于", "文件", "证据")):
        return False
    exact = {
        "你好",
        "您好",
        "hello",
        "hi",
        "hey",
        "在吗",
        "你在吗",
        "早上好",
        "晚上好",
        "谢谢",
        "谢谢你",
        "ok",
        "好的",
    }
    if lowered in exact or text in exact:
        return True
    casual_markers = (
        "你是谁",
        "你能做什么",
        "你可以做什么",
        "介绍一下你自己",
        "聊聊天",
        "陪我聊",
        "讲个笑话",
        "开个玩笑",
    )
    return any(marker in text for marker in casual_markers)


def _is_pure_search_request(message: str) -> bool:
    lowered = message.casefold().strip()
    if "已上传文件" in message or "_agent_workspace/uploads/" in message:
        return False
    answer_markers = (
        "?",
        "？",
        "为什么",
        "怎么",
        "如何",
        "是什么",
        "总结",
        "概括",
        "分析",
        "解释",
        "回答",
        "说明",
        "根据",
        "基于",
        "这个文件",
        "这些文件",
        "告诉我",
    )
    if any(marker in message for marker in answer_markers):
        return False
    pure_markers = (
        "只搜索",
        "只检索",
        "只查找",
        "只列出",
        "列出证据",
        "显示证据",
        "检索一下",
        "搜索一下",
        "search ",
        "find ",
    )
    if any(marker in lowered for marker in pure_markers):
        return True
    return bool(re.match(r"^(帮我)?(搜索|检索|查找|找一下|列出)\s+.{1,80}$", message))


def _extract_secret(message: str) -> str:
    match = re.search(r"\bsk-[A-Za-z0-9_-]{8,}\b", message)
    if match:
        return match.group(0)
    match = re.search(r"(?:api[_-]?key|token|secret)\s*(?:是|为|:|=)\s*([A-Za-z0-9_\-./]{8,})", message, re.IGNORECASE)
    if match:
        return match.group(1)
    return message.strip()


def _secret_name(message: str) -> str:
    lowered = message.casefold()
    if "openai" in lowered:
        return "OpenAI API Key"
    if "deepseek" in lowered:
        return "DeepSeek API Key"
    return "聊天保存的敏感信息"


def _secret_scope(message: str) -> str:
    lowered = message.casefold()
    if "openai" in lowered:
        return "openai"
    if "deepseek" in lowered:
        return "deepseek"
    return "general"


def _memory_title(message: str) -> str:
    text = re.sub(r"^(帮我)?(记一下|记住|保存为记忆)[:：]?", "", message).strip()
    return (text[:24] or "聊天记忆").strip()


def _strip_command_words(message: str) -> str:
    return re.sub(r"^(帮我)?(搜索|检索|查找|找一下|列出|发送文件|发文件|发给我|给我文件|下载文件)\s*", "", message).strip() or message


def _extract_query_expansion(message: str) -> dict[str, Any] | None:
    if not _looks_like_query_expansion_instruction(message):
        return None
    patterns = [
        r"(?:以后|后续|之后|记住|保存)?\s*把\s+(.+?)\s*(?:当作|作为|等同于|等价于|映射到|关联到)\s+(.+?)(?:\s*(?:搜索|检索|查找|召回|来搜|来检索))?[。.!！]?$",
        r"(?:检索扩展|搜索扩展|同义词|别名|query\s*expansion)\s*[:：]\s*(.+?)\s*(?:=>|->|=|：|:)\s*(.+)$",
        r"(?:map|alias)\s+(.+?)\s+(?:to|as)\s+(.+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if not match:
            continue
        triggers = _split_query_terms(match.group(1))
        terms = _split_query_terms(match.group(2))
        if triggers and terms:
            return {"triggers": triggers, "terms": terms, "note": message}
    return None


def _looks_like_query_expansion_instruction(message: str) -> bool:
    lowered = message.casefold()
    if looks_like_secret(message):
        return False
    explicit = ("检索扩展", "搜索扩展", "query expansion", "同义词", "别名")
    relational = ("当作", "作为", "等同于", "等价于", "映射到", "关联到")
    search_context = ("搜索", "检索", "查找", "召回", "query", "search")
    return any(token in lowered for token in explicit) or (
        "把" in message and any(token in message for token in relational) and any(token in lowered for token in search_context)
    )


def _split_query_terms(value: str) -> list[str]:
    text = re.sub(r"\s*(?:搜索|检索|查找|召回|来搜|来检索)\s*$", "", str(value).strip(), flags=re.IGNORECASE)
    parts = re.split(r"[,，、/|;；\n]+", text)
    cleaned: list[str] = []
    for part in parts:
        item = part.strip().strip("`'\"“”‘’")
        if item:
            cleaned.append(item)
    return _dedupe_queries(cleaned, limit=12)


def _file_candidates(hits: list[Any]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    files: list[dict[str, Any]] = []
    sorted_hits = sorted(hits, key=lambda item: (str(item.source_path).startswith("_agent_workspace/memory/"), -item.score))
    for hit in sorted_hits:
        key = (hit.source_path, hit.normalized_path)
        if key in seen:
            continue
        seen.add(key)
        files.append(
            {
                "source_path": hit.source_path,
                "normalized_path": hit.normalized_path,
                "evidence_type": hit.evidence_type,
                "summary": hit.summary,
                "score": hit.score,
                "tags": hit.tags,
            }
        )
    return files


def _project_map(root: Path, question: str, analysis: dict[str, Any]) -> dict[str, Any]:
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    terms = _dedupe_queries([str(analysis.get("subject") or ""), *_keyword_terms(question)])
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        file_count = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        chunk_count = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        evidence_types = [
            {"evidence_type": str(row["evidence_type"] or ""), "count": int(row["count"])}
            for row in conn.execute(
                """
                SELECT evidence_type, COUNT(*) AS count
                FROM chunks
                GROUP BY evidence_type
                ORDER BY count DESC, evidence_type
                """
            )
        ]
        file_types = [
            {"file_type": str(row["file_type"] or ""), "count": int(row["count"])}
            for row in conn.execute(
                """
                SELECT file_type, COUNT(*) AS count
                FROM files
                GROUP BY file_type
                ORDER BY count DESC, file_type
                LIMIT 12
                """
            )
        ]
        relevant_paths = _project_map_paths(conn, terms)
        relevant_symbols = _project_map_symbols(conn, terms)
    finally:
        conn.close()
    return {
        "file_count": file_count,
        "chunk_count": chunk_count,
        "evidence_types": evidence_types,
        "file_types": file_types,
        "relevant_paths": relevant_paths,
        "relevant_symbols": relevant_symbols,
    }


def _project_map_paths(conn: sqlite3.Connection, terms: list[str]) -> list[dict[str, Any]]:
    if not terms:
        rows = conn.execute(
            """
            SELECT source_path, file_type, evidence_type, summary
            FROM files
            ORDER BY
              CASE evidence_type
                WHEN 'runtime_code' THEN 0
                WHEN 'test' THEN 1
                WHEN 'config' THEN 2
                WHEN 'doc' THEN 3
                ELSE 4
              END,
              source_path
            LIMIT 12
            """
        ).fetchall()
    else:
        patterns = [f"%{term}%" for term in terms[:8]]
        rows = []
        seen: set[str] = set()
        for pattern in patterns:
            for row in conn.execute(
                """
                SELECT source_path, file_type, evidence_type, summary
                FROM files
                WHERE source_path LIKE ?
                   OR normalized_path LIKE ?
                   OR summary LIKE ?
                ORDER BY
                  CASE evidence_type
                    WHEN 'runtime_code' THEN 0
                    WHEN 'test' THEN 1
                    WHEN 'config' THEN 2
                    WHEN 'doc' THEN 3
                    ELSE 4
                  END,
                  source_path
                LIMIT 8
                """,
                (pattern, pattern, pattern),
            ):
                key = str(row["source_path"])
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
                if len(rows) >= 12:
                    break
            if len(rows) >= 12:
                break
    return [
        {
            "source_path": str(row["source_path"]),
            "file_type": str(row["file_type"] or ""),
            "evidence_type": str(row["evidence_type"] or ""),
            "summary": str(row["summary"] or "")[:180],
        }
        for row in rows[:12]
    ]


def _project_map_symbols(conn: sqlite3.Connection, terms: list[str]) -> list[dict[str, Any]]:
    rows = []
    seen: set[tuple[str, str]] = set()
    matched_symbols = False
    if terms:
        for term in terms[:8]:
            pattern = f"%{term}%"
            for row in conn.execute(
                """
                SELECT source_path, symbol, kind, line
                FROM symbols
                WHERE symbol LIKE ?
                ORDER BY kind, line, source_path, symbol
                LIMIT 8
                """,
                (pattern,),
            ):
                key = (str(row["source_path"]), str(row["symbol"]))
                if key not in seen:
                    seen.add(key)
                    rows.append(row)
                    matched_symbols = True
                if len(rows) >= 12:
                    break
            if len(rows) >= 12:
                break
    if not rows:
        rows = conn.execute(
            """
            SELECT source_path, symbol, kind, line
            FROM symbols
            ORDER BY kind, line, source_path, symbol
            LIMIT 12
            """
        ).fetchall()
    return [
        {
            "source_path": str(row["source_path"]),
            "symbol": str(row["symbol"]),
            "kind": str(row["kind"] or "symbol"),
            "line": int(row["line"] or 0),
            "matched": matched_symbols,
        }
        for row in rows[:12]
    ]


def _answer_with_tool_loop(
    root: Path,
    question: str,
    *,
    source_root: Path | None = None,
    client: ChatClient | None,
    limit: int,
    web_search_client: WebSearchClient | None = None,
    conversation_context: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    agent_started = time.perf_counter()
    tool_calls: list[dict[str, Any]] = []
    plan = _prepare_agent_planning(
        root,
        question,
        tool_calls,
        client=client,
        limit=limit,
        web_search_client=web_search_client,
        conversation_context=conversation_context,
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
    supplement_state = _run_coverage_supplement_loop(
        root,
        question,
        analysis,
        merged,
        tool_calls,
        ranked_state,
        limit=limit,
    )
    hits = supplement_state.hits
    coverage = supplement_state.coverage
    candidate_files = supplement_state.candidate_files
    candidate_source_paths = supplement_state.candidate_source_paths
    high_value_candidate_sources = supplement_state.high_value_candidate_sources
    file_mirror_evidence = supplement_state.file_mirror_evidence

    if client is not None and (hits or merged):
        agent_tool_state = AgentToolState(
            hits=hits,
            coverage=coverage,
            candidate_files=candidate_files,
            candidate_source_paths=candidate_source_paths,
            high_value_candidate_sources=high_value_candidate_sources,
            file_mirror_evidence=file_mirror_evidence,
        )
        llm_loop = _run_llm_evidence_tool_loop(
            root,
            question,
            analysis,
            merged,
            tool_calls,
            agent_tool_state,
            client=client,
            limit=limit,
            source_root=source_root,
            web_search_client=web_search_client,
        )
        web_results.extend(llm_loop.web_results)
        agent_tool_state = llm_loop.state
        hits = agent_tool_state.hits
        coverage = agent_tool_state.coverage
        candidate_files = agent_tool_state.candidate_files
        candidate_source_paths = agent_tool_state.candidate_source_paths
        high_value_candidate_sources = agent_tool_state.high_value_candidate_sources
        file_mirror_evidence = agent_tool_state.file_mirror_evidence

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
    tool_calls.append(
        {
            "round": len(tool_calls) + 1,
            "name": "compose_answer",
            "args": {"evidence_count": len(hits), "use_llm": client is not None},
            "result": {"answer_chars": len(answer_text), "elapsed_ms": compose_elapsed_ms},
        }
    )

    citations = _citations(hits)
    split_answer = _split_answer_for_display(answer_text, citations, hits, tool_calls)
    agent_total_ms = _elapsed_ms(agent_started)
    return (
        {
            "question": display_question,
            "contextualized_question": context_prompt,
            "answer": answer_text,
            **split_answer,
            "citations": citations,
            "web_citations": [_web_result_preview(item, max_text=220) for item in web_results[:5]],
            "hits": [asdict(hit) for hit in hits],
            "file_evidence": file_mirror_evidence,
            "read_only_checks": read_only_checks,
            "tool_calls": tool_calls,
            "query_plan": queries,
            "collector_batches": collector_batches,
            "timing": {
                "agent_total_ms": agent_total_ms,
                "collection_ms": collection_elapsed_ms,
                "collector_sum_ms": collector_sum_ms,
                "compose_ms": compose_elapsed_ms,
            },
        },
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
    bootstrap = _llm_bootstrap_agent(client, question, conversation_context=conversation_context) if client is not None else {}
    if bootstrap:
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "agent_bootstrap",
                "args": {"available_tools": AGENT_TOOL_NAMES},
                "result": bootstrap,
            }
        )
    analysis = bootstrap.get("analysis") if isinstance(bootstrap.get("analysis"), dict) else _analyze_question(question, client=client)
    if conversation_context and analysis.get("intent") == "list" and not (
        _asks_file_inventory(display_question) or _asks_symbol_inventory(display_question)
    ):
        analysis = {**analysis, "intent": "qa", "needs_inventory": False}
    tool_calls.append({"round": len(tool_calls) + 1, "name": "analyze_question", "args": {"question": question}, "result": analysis})
    project_map = _project_map(root, question, analysis)
    tool_calls.append({"round": len(tool_calls) + 1, "name": "project_map", "args": {"question": question}, "result": project_map})
    bootstrap_queries = _string_list(bootstrap.get("queries"))
    queries = bootstrap_queries or _plan_queries(question, client=client, analysis=analysis)
    tool_calls.append({"round": len(tool_calls) + 1, "name": "plan_queries", "args": {"question": question, "analysis": analysis}, "result": {"queries": queries}})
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
    elif client is not None:
        initial_tool_decision = _llm_select_initial_tools(
            client,
            question,
            analysis=analysis,
            queries=queries,
            project_map=project_map,
            conversation_context=conversation_context,
        )
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "agent_initial_tool_request",
                "args": {"available_tools": AGENT_TOOL_NAMES},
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
        merged = {hit.chunk_id: hit for hit in plan.context_hits}
        initial_started = time.perf_counter()
        initial_hits, initial_files, initial_web_results, initial_execution = _execute_llm_tool_requests(
            root,
            plan.question,
            initial_requests,
            analysis=plan.analysis,
            limit=max(limit, 8),
            source_root=source_root,
            web_search_client=web_search_client,
        )
        _merge_hits(merged, initial_hits)
        candidate_files = _merge_candidate_files([], initial_files)
        collector_batches = [
            batch
            for collection in initial_execution.get("collections", [])
            if isinstance(collection, dict)
            for batch in collection.get("collectors", [])
            if isinstance(batch, dict)
        ]
        collection_elapsed_ms = _elapsed_ms(initial_started)
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "agent_initial_requested_tool",
                "args": {"request_count": len(initial_requests)},
                "result": initial_execution,
            }
        )
        return (
            EvidenceCollectionResult(
                merged=merged,
                candidate_files=candidate_files,
                file_mirror_evidence=initial_files,
                collector_batches=collector_batches,
                tool_calls=[],
                collection_elapsed_ms=collection_elapsed_ms,
                collector_sum_ms=sum(int(batch.get("elapsed_ms") or 0) for batch in collector_batches),
            ),
            initial_web_results,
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
        _merge_aggregate_hits(merged, aggregate_hits, replace_on_equal=False)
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
        _merge_aggregate_hits(merged, aggregate_hits, replace_on_equal=True)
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
        _merge_aggregate_hits(merged, aggregate_hits, replace_on_equal=False)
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
        _merge_aggregate_hits(merged, aggregate_hits, replace_on_equal=False)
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


def _merge_aggregate_hits(merged: dict[str, SearchHit], hits: list[SearchHit], *, replace_on_equal: bool) -> None:
    for hit in hits:
        current = merged.get(hit.chunk_id)
        if current is None or hit.score > current.score or (replace_on_equal and hit.score == current.score):
            merged[hit.chunk_id] = hit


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
        _merge_hits(merged, item["hits"])

    read_collectors_started = time.perf_counter()
    source_grep_hits, source_grep_result, mentioned_hits, mentioned_result, read_batch = _parallel_read_collectors(
        root,
        question,
        analysis,
        queries,
        source_root=source_root,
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
    _merge_hits(merged, source_grep_hits)
    if source_root is not None:
        add_tool_call(
            "source_grep",
            {"policy": "read-only source_root text scan", "limit": max(limit, 20), "parallel": True},
            source_grep_result,
        )

    _merge_hits(merged, mentioned_hits)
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
    _merge_hits(merged, candidate_hits)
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
    _merge_hits(merged, inspect_hits)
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
    _merge_hits(merged, file_mirror_hits)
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

    requested_hits, requested_files, requested_web_results, execution = _execute_llm_tool_requests(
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
            "result": execution,
        }
    )
    if not requested_hits and not requested_web_results:
        return stopped_tool_round(state, executed=True)

    for hit in requested_hits:
        current = merged.get(hit.chunk_id)
        if current is None or hit.score > current.score:
            merged[hit.chunk_id] = hit

    candidate_files = state.candidate_files
    candidate_source_paths = state.candidate_source_paths
    high_value_candidate_sources = state.high_value_candidate_sources
    file_mirror_evidence = state.file_mirror_evidence
    if requested_hits:
        candidate_source_paths = _dedupe_queries(
            [*candidate_source_paths, *[hit.source_path for hit in requested_hits if hit.source_path]],
            limit=80,
        )
    if requested_files:
        candidate_files = _merge_candidate_files(candidate_files, requested_files)
        candidate_source_paths = _dedupe_queries(
            [*_candidate_source_paths(candidate_files), *[hit.source_path for hit in requested_hits if hit.source_path]],
            limit=80,
        )
        high_value_candidate_sources = _high_value_candidate_sources(candidate_files)
        file_mirror_evidence = _merge_file_evidence_records(file_mirror_evidence, requested_files)

    ranked_state = _rank_and_check_coverage(
        question,
        analysis,
        merged,
        tool_calls,
        candidate_files=candidate_files,
        file_mirror_evidence=file_mirror_evidence,
        limit=limit,
        candidate_source_paths=candidate_source_paths,
        high_value_candidate_sources=high_value_candidate_sources,
        stage=stage,
        round_index=round_index,
    )
    return AgentToolRoundResult(
        state=ranked_state,
        executed=True,
        added_evidence=True,
        stop=False,
        web_results=requested_web_results,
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
    if not initial_state.hits and not web_results:
        answer_text = "我做了多轮检索，但没有找到足够证据。请确认文件已经上传、同步并完成索引。"
    elif client is not None:
        try:
            answer_text = _compose_llm_answer(
                client,
                question,
                initial_state.hits,
                analysis=analysis,
                aggregation=aggregation,
                read_only_checks=read_only_checks,
                web_results=web_results,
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


def _run_llm_evidence_tool_loop(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    merged: dict[str, SearchHit],
    tool_calls: list[dict[str, Any]],
    initial_state: AgentToolState,
    *,
    client: ChatClient,
    limit: int,
    source_root: Path | None = None,
    web_search_client: WebSearchClient | None = None,
) -> AgentToolLoopResult:
    round_limit = _agent_tool_round_limit(agent_tool_stage="evidence", coverage=initial_state.coverage, analysis=analysis)

    def decide_evidence_tools(state: AgentToolState, round_index: int) -> dict[str, Any]:
        decision_hits = state.hits or _tool_gate_context_hits(list(merged.values()), limit=max(limit, 8))
        return _llm_request_additional_tools(
            client,
            question,
            decision_hits,
            analysis=analysis,
            coverage=state.coverage,
            read_only_checks=None,
        )

    def execute_evidence_tool_round(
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
            request_event="llm_tool_request",
            execute_event="llm_requested_tool",
            stop_event="llm_tool_request_stop",
            stage="after_llm_tool_request",
            round_index=round_index,
            limit=limit,
            source_root=source_root,
            web_search_client=web_search_client,
        )

    def stop_evidence_on_budget(state: AgentToolState, rounds: int) -> None:
        tool_calls.append(
            {
                "round": len(tool_calls) + 1,
                "name": "llm_tool_request_stop",
                "args": {"round": rounds, "max_rounds": round_limit},
                "result": {"reason": "agent_tool_round_budget_reached"},
            }
        )

    return run_agent_tool_loop(
        initial_state=initial_state,
        max_rounds=round_limit,
        decide=decide_evidence_tools,
        execute_round=execute_evidence_tool_round,
        on_budget_reached=stop_evidence_on_budget,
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
) -> tuple[str, AgentToolLoopResult]:
    answer_text = initial_answer
    round_limit = _agent_tool_round_limit(agent_tool_stage="compose", coverage=initial_state.coverage, analysis=analysis)
    guard_started = False
    compose_round_web_results: list[WebSearchResult] = []

    def visible_web_results() -> list[WebSearchResult]:
        return [*web_results, *compose_round_web_results]

    def decide_compose_tools(state: AgentToolState, round_index: int) -> dict[str, Any]:
        nonlocal guard_started
        compose_tool_decision = _tool_request_from_answer_text(answer_text)
        if not compose_tool_decision:
            compose_tool_decision = _llm_guard_final_answer_tool_request(
                client,
                question,
                answer_text,
                state.hits,
                analysis=analysis,
                coverage=state.coverage,
                read_only_checks=read_only_checks,
                web_results=visible_web_results(),
            )
            if compose_tool_decision:
                guard_started = True
                tool_calls.append(
                    {
                        "round": len(tool_calls) + 1,
                        "name": "compose_answer_guard",
                        "args": {"policy": "final answers that still need tools must become tool calls"},
                        "result": compose_tool_decision,
                    }
                )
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
        answer_text = _compose_llm_answer(
            client,
            question,
            round_result.state.hits,
            analysis=analysis,
            aggregation=aggregation,
            read_only_checks=read_only_checks,
            web_results=visible_web_results(),
        )

    def stop_compose_on_budget(state: AgentToolState, rounds: int) -> None:
        final_decision = _tool_request_from_answer_text(answer_text)
        if not final_decision and guard_started:
            final_decision = _llm_guard_final_answer_tool_request(
                client,
                question,
                answer_text,
                state.hits,
                analysis=analysis,
                coverage=state.coverage,
                read_only_checks=read_only_checks,
                web_results=visible_web_results(),
            )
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
    if not queries:
        return []
    workers = min(len(queries), 6)
    if workers <= 1:
        started = time.perf_counter()
        hits = _score_collected_hits("retrieve", question, analysis, retrieve(root, queries[0], limit=limit), query=queries[0])
        accepted_hits, file_gate = _gate_query_hits_by_file(question, analysis, hits, query=queries[0])
        result = _hits_result(hits)
        result["elapsed_ms"] = _elapsed_ms(started)
        result["searched_files"] = file_gate["searched_files"]
        result["accepted_files"] = file_gate["accepted_files"]
        result["rejected_files"] = file_gate["rejected_files"]
        return [{"query": queries[0], "limit": limit, "parallel": False, "hits": accepted_hits, "raw_hits": hits, "file_gate": file_gate, "result": result}]

    results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_timed_retrieve, root, query, limit): (index, query)
            for index, query in enumerate(queries)
        }
        for future in as_completed(futures):
            index, query = futures[future]
            try:
                raw_hits, elapsed_ms = future.result()
                hits = _score_collected_hits("retrieve", question, analysis, raw_hits, query=query)
                accepted_hits, file_gate = _gate_query_hits_by_file(question, analysis, hits, query=query)
                result = _hits_result(hits)
                result["elapsed_ms"] = elapsed_ms
                result["searched_files"] = file_gate["searched_files"]
                result["accepted_files"] = file_gate["accepted_files"]
                result["rejected_files"] = file_gate["rejected_files"]
            except Exception as exc:
                hits = []
                accepted_hits = []
                file_gate = {"searched_files": [], "accepted_files": [], "rejected_files": []}
                result = {"count": 0, "evidence": [], "elapsed_ms": 0, "error": str(exc)[:500]}
            results[index] = {
                "query": query,
                "limit": limit,
                "parallel": True,
                "hits": accepted_hits,
                "raw_hits": hits,
                "file_gate": file_gate,
                "result": result,
            }
    return [results[index] for index in sorted(results)]


def _timed_retrieve(root: Path, query: str, limit: int) -> tuple[list[SearchHit], int]:
    started = time.perf_counter()
    return retrieve(root, query, limit=limit), _elapsed_ms(started)


def _gate_query_hits_by_file(
    question: str,
    analysis: dict[str, Any],
    hits: list[SearchHit],
    *,
    query: str,
) -> tuple[list[SearchHit], dict[str, Any]]:
    grouped: dict[str, list[SearchHit]] = {}
    for hit in hits:
        if not hit.source_path:
            continue
        grouped.setdefault(hit.source_path, []).append(hit)
    threshold = _file_candidate_threshold(question, analysis)
    accepted_hits: list[SearchHit] = []
    searched_files: list[dict[str, Any]] = []
    accepted_files: list[dict[str, Any]] = []
    rejected_files: list[dict[str, Any]] = []
    for source_path, source_hits in grouped.items():
        confidence, reason = _file_candidate_confidence(question, analysis, source_path, source_hits, query=query)
        best_hit = max(source_hits, key=lambda item: item.score)
        record = {
            "source_path": source_path,
            "normalized_path": best_hit.normalized_path,
            "evidence_type": best_hit.evidence_type,
            "summary": best_hit.summary,
            "confidence": round(confidence, 1),
            "threshold": threshold,
            "query": query,
            "reason": reason,
            "hit_count": len(source_hits),
        }
        searched_files.append(record)
        if confidence >= threshold:
            accepted_files.append(record)
            accepted_hits.extend(
                _with_collector_score(
                    hit,
                    "retrieve",
                    (max(float(hit.collector_score or 0.0), confidence), _append_note(hit.collector_notes, f"file gate {confidence:.0f}: {reason}")),
                )
                for hit in source_hits
            )
        else:
            rejected_files.append(record)
    searched_files.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    accepted_files.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    rejected_files.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    return accepted_hits, {
        "threshold": threshold,
        "searched_files": searched_files[:30],
        "accepted_files": accepted_files[:30],
        "rejected_files": rejected_files[:30],
    }


def _file_candidate_threshold(question: str, analysis: dict[str, Any]) -> int:
    if _asks_code_snippet(question) or _asks_reference_location(question):
        return 36
    if _asks_concrete_value_question(question):
        return 58
    if _needs_cross_file_coverage(question, analysis) or str(analysis.get("intent") or "").casefold() in {"summary", "count", "list"}:
        return 42
    if _asks_comparison_question(question):
        return 44
    return 48


def _file_candidate_confidence(
    question: str,
    analysis: dict[str, Any],
    source_path: str,
    hits: list[SearchHit],
    *,
    query: str,
) -> tuple[float, str]:
    focus_terms = _focus_terms(question, analysis)
    query_terms = _keyword_terms(query)
    haystack = " ".join(
        [
            source_path,
            *[hit.normalized_path for hit in hits[:6]],
            *[hit.summary for hit in hits[:6]],
            *[hit.text[:1800] for hit in hits[:4]],
            *[" ".join(hit.tags) for hit in hits[:4]],
        ]
    )
    focus_hits = [term for term in focus_terms if _term_in_text(term, haystack)]
    focus_ratio = len(focus_hits) / max(len(focus_terms), 1) if focus_terms else 1.0
    query_hits = [term for term in query_terms[:10] if _term_in_text(term, haystack)]
    query_ratio = len(query_hits) / max(min(len(query_terms), 10), 1) if query_terms else 0.0
    relevance = _fuzzy_relevance(focus_terms or _keyword_terms(question), haystack)
    query_relevance = _fuzzy_relevance(query_terms, haystack)
    best_collector = max((float(hit.collector_score or 0.0) for hit in hits), default=0.0)
    confidence = (
        best_collector * 0.4
        + min(relevance, 55.0) * 0.55
        + min(query_relevance, 55.0) * 0.85
        + focus_ratio * 18.0
        + query_ratio * 18.0
    )
    reasons = [
        f"focus {len(focus_hits)}/{len(focus_terms)}",
        f"query {len(query_hits)}/{min(len(query_terms), 10)}",
        f"collector {best_collector:.0f}",
        f"hits {len(hits)}",
    ]
    if _path_mentioned(question, source_path):
        confidence += 32
        reasons.append("explicit path")
    has_authoritative = any(hit.evidence_type in {"runtime_code", "test", "config", "memory"} for hit in hits)
    if has_authoritative:
        confidence += 14
        reasons.append("authoritative type")
    if _asks_code_snippet(question) or _asks_reference_location(question):
        if any(hit.evidence_type == "runtime_code" for hit in hits):
            confidence += 34
            reasons.append("runtime code for code question")
        elif any(hit.evidence_type == "doc" for hit in hits):
            confidence -= 14
            reasons.append("doc weaker for code question")
    if len(hits) >= 2:
        confidence += min(10, len(hits) * 2)
        reasons.append("multiple chunks")
    if _asks_concrete_value_question(question):
        if any(_hit_has_concrete_value(hit) for hit in hits):
            confidence += 18
            reasons.append("contains concrete value")
        else:
            confidence -= 30
            reasons.append("missing concrete value")
    return max(0.0, min(100.0, confidence)), "; ".join(reasons[:8])


def _term_in_text(term: str, text: str) -> bool:
    folded = text.casefold()
    value = str(term or "").strip().casefold()
    if not value:
        return False
    if value in folded:
        return True
    if re.fullmatch(r"[\u4e00-\u9fff]{2,}", value):
        chars = [char for char in value if char not in set("的一是有在我你他她它们个几多少总共请问帮把这那和或与及为")]
        return len(chars) >= 2 and sum(1 for char in chars if char in folded) >= min(2, len(chars))
    return False


def _parallel_read_collectors(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    queries: list[str],
    *,
    source_root: Path | None,
    limit: int,
) -> tuple[list[SearchHit], dict[str, Any], list[SearchHit], dict[str, Any], dict[str, Any]]:
    def source_grep_task() -> tuple[list[SearchHit], dict[str, Any]]:
        started = time.perf_counter()
        hits, result = _source_grep_evidence(root, source_root, question, analysis, queries, limit=limit)
        result = {**result, "elapsed_ms": _elapsed_ms(started)}
        return _score_collected_hits("source_grep", question, analysis, hits), result

    def mentioned_files_task() -> tuple[list[SearchHit], dict[str, Any]]:
        started = time.perf_counter()
        hits = _read_mentioned_files(root, question, source_root=source_root, limit=limit)
        scored = _score_collected_hits("read_mentioned_files", question, analysis, hits)
        return scored, {"count": len(scored), "elapsed_ms": _elapsed_ms(started)}

    with ThreadPoolExecutor(max_workers=2) as executor:
        source_future = executor.submit(source_grep_task)
        mentioned_future = executor.submit(mentioned_files_task)
        try:
            source_hits, source_result = source_future.result()
        except Exception as exc:
            source_hits = []
            source_result = {"count": 0, "evidence": [], "elapsed_ms": 0, "error": str(exc)[:500]}
        try:
            mentioned_hits, mentioned_result = mentioned_future.result()
        except Exception as exc:
            mentioned_hits = []
            mentioned_result = {"count": 0, "elapsed_ms": 0, "error": str(exc)[:500]}
    return source_hits, source_result, mentioned_hits, mentioned_result, {
        "collector": "parallel_read_collectors",
        "parallel": True,
        "worker_count": 2,
        "hit_count": len(source_hits) + len(mentioned_hits),
    }


def _collector_batch_result(
    collector: str,
    started: float,
    **values: Any,
) -> dict[str, Any]:
    return {"collector": collector, "elapsed_ms": _elapsed_ms(started), **values}


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _merge_hits(target: dict[str, SearchHit], hits: list[SearchHit]) -> None:
    for hit in hits:
        current = target.get(hit.chunk_id)
        if current is None or hit.score > current.score:
            target[hit.chunk_id] = hit


def _split_answer_for_display(
    answer_text: str,
    citations: list[dict[str, Any]],
    hits: list[SearchHit],
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    steps = _evidence_chain_steps(tool_calls)
    evidence_items = [
        {
            "source_path": citation.get("source_path", ""),
            "span": citation.get("span", ""),
            "evidence_type": citation.get("evidence_type", ""),
            "summary": citation.get("summary", ""),
        }
        for citation in citations[:12]
    ]
    if not evidence_items:
        evidence_items = [
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "summary": hit.summary or hit.text[:240],
            }
            for hit in hits[:8]
        ]
    return {
        "evidence_chain": {
            "summary": _evidence_chain_summary(citations, hits, steps),
            "steps": steps,
            "citations": evidence_items,
        },
    }


def _evidence_chain_steps(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names = {
        "analyze_question": "分析问题意图",
        "project_map": "读取项目地图",
        "plan_queries": "规划检索词",
        "expand_queries": "扩展检索词",
        "retrieve": "召回证据",
        "source_grep": "扫描源文件",
        "read_mentioned_files": "读取指定文件",
        "list_candidate_files": "列出候选文件",
        "inspect_candidate_files": "检查候选文件结构",
        "read_adjacent_chunks": "读取相邻证据块",
        "read_file_mirrors": "读取文件镜像",
        "aggregate_evidence": "聚合证据",
        "rank_evidence": "精排证据",
        "verify_evidence": "验证证据",
        "read_evidence": "读取证据片段",
        "read_only_command": "只读验证",
        "web_search": "WebSearch 辅助",
        "compose_answer": "组织最终回答",
    }
    names.update(
        {
            "llm_tool_request": "Agent 判断是否继续调用工具",
            "llm_requested_tool": "执行 Agent 请求的工具",
            "compose_tool_request": "最终回答模型请求工具",
            "compose_requested_tool": "执行最终回答模型请求的工具",
            "agent_initial_tool_request": "Agent 首轮选择工具",
            "agent_initial_requested_tool": "执行 Agent 首轮工具",
            "agent_initial_tool_fallback": "默认首轮证据收集",
        }
    )
    steps: list[dict[str, Any]] = []
    for call in tool_calls:
        name = str(call.get("name") or "")
        if name not in names:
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
                "label": names[name],
                "count": count,
            }
        )
    return steps


def _evidence_chain_summary(citations: list[dict[str, Any]], hits: list[SearchHit], steps: list[dict[str, Any]]) -> str:
    citation_count = len(citations)
    hit_count = len(hits)
    step_count = len(steps)
    if citation_count or hit_count:
        return f"共执行 {step_count} 个检索/验证步骤，命中 {hit_count} 条证据，形成 {citation_count} 条引用。"
    return f"共执行 {step_count} 个步骤，但没有形成可引用证据。"


def _analyze_question(question: str, *, client: ChatClient | None) -> dict[str, Any]:
    if client is not None:
        try:
            response = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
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
                        ),
                    },
                    {"role": "user", "content": question},
                ],
                max_tokens=500,
                temperature=0,
            )
            parsed = _parse_json_object(response)
            return _normalize_analysis_payload(question, parsed)
        except Exception:
            pass
    if _looks_like_count_question(question):
        intent = "count"
    elif (_asks_file_inventory(question) or _asks_symbol_inventory(question)) and not _asks_specific_evidence_lookup(question):
        intent = "list"
    else:
        intent = "qa"
    return {
        "intent": intent,
        "subject": _guess_subject(question),
        "unit": _guess_unit(question),
        "needs_inventory": intent in {"count", "list"},
        "coverage_mode": _default_coverage_mode(question, intent),
        "evidence_goal": "",
        "stop_when": "",
    }


def _normalize_analysis_payload(question: str, parsed: dict[str, Any]) -> dict[str, Any]:
    intent = str(parsed.get("intent") or "qa")
    if intent not in {"qa", "count", "list", "summary"}:
        intent = "qa"
    if intent == "list" and _asks_specific_evidence_lookup(question):
        intent = "qa"
    coverage_mode = str(parsed.get("coverage_mode") or "").strip().casefold()
    if coverage_mode not in {"direct", "cross_file", "comparison", "inventory"}:
        coverage_mode = _default_coverage_mode(question, intent)
    return {
        "intent": intent,
        "subject": str(parsed.get("subject") or _guess_subject(question)).strip(),
        "unit": str(parsed.get("unit") or _guess_unit(question)).strip(),
        "needs_inventory": bool(parsed.get("needs_inventory", intent in {"count", "list"}))
        and intent in {"count", "list"},
        "coverage_mode": coverage_mode,
        "evidence_goal": str(parsed.get("evidence_goal") or "").strip()[:300],
        "stop_when": str(parsed.get("stop_when") or "").strip()[:300],
    }


def _llm_bootstrap_agent(
    client: ChatClient,
    question: str,
    *,
    conversation_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        _tool_scheduler_system_prompt("bootstrap")
                        + "\n\n"
                        +
                        "Agent bootstrap planner. Return strict JSON only. "
                        "You may provide analysis, planned query strings, and an optional initial tool decision. "
                        "Use the latest user instruction as primary; conversation context is only reference. "
                        "Schema: {\"analysis\":{...},\"queries\":[...],\"needs_tools\":true|false,\"reason\":\"...\",\"initial_tools\":[...]}. "
                        "The analysis object should include intent, subject, unit, needs_inventory, coverage_mode, evidence_goal, stop_when."
                    )
                    + _agent_tool_protocol_text(),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "conversation_context": conversation_context or {},
                            "available_tools": _agent_tool_specs(),
                            "tool_response_format": _agent_tool_response_format(),
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=1000,
            temperature=0,
        )
        parsed = _parse_json_object(response)
    except Exception:
        return {}

    result: dict[str, Any] = {}
    analysis_raw = parsed.get("analysis")
    if isinstance(analysis_raw, dict):
        result["analysis"] = _normalize_analysis_payload(question, analysis_raw)
    queries = _string_list(parsed.get("queries") or parsed.get("planned_queries"))
    if queries:
        subject = str((result.get("analysis") or {}).get("subject") or "")
        result["queries"] = _dedupe_queries([question, subject, *queries, *_ngram_queries(question)])
    tool_payload = {
        "needs_tools": parsed.get("needs_tools"),
        "reason": parsed.get("reason"),
        "tool_requests": parsed.get("tool_requests") or parsed.get("initial_tools") or parsed.get("tools"),
    }
    requests = _llm_tool_requests(tool_payload)
    if requests or parsed.get("needs_tools") is not None:
        result["tool_decision"] = {
            "needs_tools": bool(parsed.get("needs_tools") and requests),
            "reason": str(parsed.get("reason") or ""),
            "tool_requests": requests,
        }
    if not (result.get("analysis") or result.get("queries") or result.get("tool_decision")):
        return {}
    return result


def _default_coverage_mode(question: str, intent: str) -> str:
    if _asks_comparison_question(question):
        return "comparison"
    if intent in {"count", "list"}:
        return "inventory"
    if intent == "summary":
        return "cross_file"
    return "direct"


def _plan_queries(question: str, *, client: ChatClient | None, analysis: dict[str, Any] | None = None) -> list[str]:
    analysis = analysis or {}
    if client is not None:
        try:
            response = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "为文件知识库问答生成 3-6 个检索 query。只返回严格 JSON："
                            "{\"queries\":[\"...\"]}。第一个 query 应保持用户原问题。"
                            "后续 query 要覆盖：主题短语、可能的文件名/路径、同义词、属性 tags、标题词、时间或数量单位。"
                            "如果问题是具体属性/数值/标准/规范查询，query 必须同时包含对象词和属性词，"
                            "并扩展可能的值形态，例如 color/colour/#hex/RGB/token/spec/standard/brand/VI/manual。"
                            "如果用户暗示答案在 PDF、手册、规范、表格、图片或视频里，至少生成一个包含该文件类型或资料类型的 query。"
                            "不要只生成宽泛主题词；宽泛词只能辅助召回，不能替代精准属性词。"
                            "如果是 count/list 问题，至少给一个能召回候选文件清单的宽查询。"
                        ),
                    },
                    {"role": "user", "content": json.dumps({"question": question, "analysis": analysis}, ensure_ascii=False)},
                ],
                max_tokens=600,
                temperature=0,
            )
            parsed = _parse_json_object(response)
            queries = _string_list(parsed.get("queries"))
            if queries:
                return _dedupe_queries([question, str(analysis.get("subject") or ""), *queries, *_ngram_queries(question)])
        except Exception:
            pass
    return _dedupe_queries(
        [
            question,
            *_exact_token_queries(question),
            str(analysis.get("subject") or ""),
            *_uploaded_queries(question),
            *_keyword_queries(question),
            *_ngram_queries(question),
        ]
    )


def _expand_queries(
    root: Path,
    question: str,
    queries: list[str],
    project_map: dict[str, Any],
    analysis: dict[str, Any],
) -> list[str]:
    expanded: list[str] = [*queries]
    knowledge_terms = _knowledge_expansion_terms(root, " ".join([question, str(analysis.get("subject") or "")]))
    symbols = [
        str(item.get("symbol") or "")
        for item in project_map.get("relevant_symbols", [])
        if isinstance(item, dict) and str(item.get("symbol") or "") and item.get("matched") is not False
    ]
    paths = [
        str(item.get("source_path") or "")
        for item in project_map.get("relevant_paths", [])
        if isinstance(item, dict) and str(item.get("source_path") or "")
    ]
    if knowledge_terms:
        expanded.append(" ".join(knowledge_terms[:10]))
    if symbols:
        expanded.append(" ".join(symbols[:8]))
    if paths:
        expanded.extend(paths[:4])
    if knowledge_terms and symbols:
        expanded.append(" ".join([*knowledge_terms[:6], *symbols[:4]]))
    return _dedupe_queries(expanded, limit=8)


def _knowledge_expansion_terms(root: Path, text: str) -> list[str]:
    folded = text.casefold()
    terms: list[str] = []
    for rule in _load_query_expansion_rules(root):
        triggers = _string_list(rule.get("triggers") or rule.get("trigger") or rule.get("match"))
        values = _string_list(rule.get("terms") or rule.get("queries") or rule.get("expansions") or rule.get("synonyms"))
        if not triggers or not values:
            continue
        if any(trigger.casefold() in folded for trigger in triggers):
            terms.extend(values)
    return _dedupe_queries(terms, limit=24)


def _load_query_expansion_rules(root: Path) -> list[dict[str, Any]]:
    candidates = [
        root / "_agent_workspace" / "knowledge" / "query_expansions.json",
        root / "_agent_workspace" / "files" / "knowledge" / "query_expansions.json",
    ]
    rules: list[dict[str, Any]] = []
    for path in candidates:
        if not path.exists() or path.stat().st_size > 512_000:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rules.extend(_coerce_query_expansion_rules(data))
    return rules


def _coerce_query_expansion_rules(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        entries = data.get("query_expansions") or data.get("expansions") or data.get("rules")
        if isinstance(entries, list):
            return [entry for entry in entries if isinstance(entry, dict)]
        result: list[dict[str, Any]] = []
        for key, value in data.items():
            if isinstance(value, (str, list)):
                result.append({"triggers": [key], "terms": value})
        return result
    if isinstance(data, list):
        return [entry for entry in data if isinstance(entry, dict)]
    return []


def _web_search_for_expansion(
    client: WebSearchClient,
    question: str,
    queries: list[str],
) -> dict[str, Any]:
    if not _can_web_search_question(question):
        return {"queries": [], "results": [], "terms": [], "blocked_reason": "question_may_contain_private_or_local_data"}
    search_queries = _dedupe_queries([question, *queries[:2]], limit=2)
    results: list[WebSearchResult] = []
    errors: list[str] = []
    for query in search_queries:
        try:
            results.extend(client.search(query, limit=3))
        except Exception as exc:
            errors.append(str(exc)[:240])
    unique_results = _dedupe_web_results(results)
    terms = _web_expansion_terms(unique_results)
    return {"queries": search_queries, "results": unique_results, "terms": terms, "errors": errors}


def _can_web_search_question(question: str) -> bool:
    lowered = question.casefold()
    if looks_like_secret(question):
        return False
    private_markers = (
        "_agent_workspace/",
        "apikey",
        "api key",
        "token",
        "password",
        "secret",
        "密钥",
        "密码",
        "令牌",
        "记一下",
        "帮我记",
        "我喜欢",
        "我的",
    )
    return not any(marker in lowered for marker in private_markers)


def _web_expansion_terms(results: list[WebSearchResult]) -> list[str]:
    text = " ".join(f"{item.title} {item.snippet}" for item in results[:6])
    return _dedupe_queries(_keyword_terms(text), limit=24)


def _dedupe_web_results(results: list[WebSearchResult]) -> list[WebSearchResult]:
    deduped: list[WebSearchResult] = []
    seen: set[str] = set()
    for item in results:
        key = item.url.casefold()
        if item.url and key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped[:8]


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
    return _parse_line_range_request(question) is not None


def _parse_line_range_request(question: str) -> tuple[str, int, int] | None:
    path_pattern = r"([\w./\\-]+\.[A-Za-z0-9]{1,8})"
    range_patterns = [
        rf"(?:lines?|line)\s+(\d+)\s*(?:-|to|~|～)\s*(\d+)\s+(?:of|from)\s+{path_pattern}",
        rf"{path_pattern}\s+(?:L|line\s*)(\d+)\s*(?:-|to|~|～)\s*(?:L|line\s*)?(\d+)",
        rf"{path_pattern}:(\d+)\s*(?:-|to|~|～)\s*(\d+)",
        rf"(?:第)?\s*(\d+)\s*(?:-|到|至|~|～)\s*(\d+)\s*行.*?{path_pattern}",
    ]
    for index, pattern in enumerate(range_patterns):
        match = re.search(pattern, question, re.IGNORECASE)
        if not match:
            continue
        if index in {0, 3}:
            start_line = int(match.group(1))
            end_line = int(match.group(2))
            path = match.group(3)
        else:
            path = match.group(1)
            start_line = int(match.group(2))
            end_line = int(match.group(3))
        if start_line > end_line:
            start_line, end_line = end_line, start_line
        if end_line - start_line > 300:
            end_line = start_line + 300
        return path.replace("\\", "/"), start_line, end_line
    return None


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
    inventory_hits = _inventory_scan(root, terms, limit=limit)
    candidates = [*existing_hits, *inventory_hits]
    if _looks_like_week_count_question(question, analysis):
        week_hits, week_aggregation = _aggregate_week_count(question, candidates, analysis, limit=limit)
        if week_aggregation["count"] > 0:
            return week_hits, week_aggregation
    by_file: dict[str, SearchHit] = {}
    for hit in candidates:
        relevance = _fuzzy_relevance(terms, " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)]))
        if relevance <= 0:
            continue
        scored = SearchHit(
            chunk_id=hit.chunk_id,
            source_path=hit.source_path,
            normalized_path=hit.normalized_path,
            span=hit.span,
            text=hit.text,
            summary=hit.summary,
            tags=hit.tags,
            evidence_type=hit.evidence_type,
            score=max(hit.score, 80 + relevance),
            reason="aggregate_evidence",
        )
        current = by_file.get(scored.source_path)
        if current is None or scored.score > current.score:
            by_file[scored.source_path] = scored
    hits = sorted(by_file.values(), key=lambda item: item.score, reverse=True)[:limit]
    return hits, {
        "mode": "count_distinct_source_path",
        "subject": subject,
        "unit": analysis.get("unit") or "",
        "count": len(hits),
        "files": [
            {"source_path": hit.source_path, "span": hit.span, "summary": hit.summary, "score": hit.score}
            for hit in hits[:20]
        ],
    }


def _looks_like_week_count_question(question: str, analysis: dict[str, Any]) -> bool:
    text = " ".join([question, str(analysis.get("subject") or ""), str(analysis.get("unit") or "")]).casefold()
    return any(marker in text for marker in ("周", "week", "weekly", "w周"))


def _aggregate_week_count(
    question: str,
    candidates: list[SearchHit],
    analysis: dict[str, Any],
    *,
    limit: int,
) -> tuple[list[SearchHit], dict[str, Any]]:
    subject = str(analysis.get("subject") or _guess_subject(question))
    terms = _dedupe_queries([subject, *_keyword_terms(question), *_keyword_terms(subject)])
    by_marker: dict[str, dict[str, Any]] = {}
    by_file: dict[str, SearchHit] = {}
    for hit in candidates:
        relevance = _fuzzy_relevance(terms, " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)]))
        if relevance <= 0:
            continue
        markers = _week_markers(hit.text, source_path=hit.source_path, span=hit.span)
        if not markers:
            continue
        current = by_file.get(hit.source_path)
        if current is None or hit.score > current.score:
            by_file[hit.source_path] = SearchHit(
                chunk_id=hit.chunk_id,
                source_path=hit.source_path,
                normalized_path=hit.normalized_path,
                span=hit.span,
                text=hit.text,
                summary=hit.summary,
                tags=hit.tags,
                evidence_type=hit.evidence_type,
                score=max(hit.score, 92 + relevance),
                reason="aggregate_week_count",
            )
        for marker in markers:
            existing = by_marker.get(marker["key"])
            if existing is None or hit.score > float(existing.get("score") or 0):
                by_marker[marker["key"]] = {**marker, "score": max(hit.score, 92 + relevance)}
    hits = sorted(by_file.values(), key=lambda item: item.score, reverse=True)[:limit]
    items = sorted(by_marker.values(), key=lambda item: (str(item.get("source_path") or ""), int(item.get("line") or 0), str(item.get("label") or "")))
    return hits, {
        "mode": "count_distinct_week_marker",
        "method": "按周标记去重计数",
        "subject": subject,
        "unit": analysis.get("unit") or "周",
        "count": len(items),
        "items": [
            {
                "label": item.get("label"),
                "source_path": item.get("source_path"),
                "span": item.get("span"),
                "line": item.get("line"),
                "text": item.get("text"),
            }
            for item in items[:50]
        ],
        "files": [
            {"source_path": hit.source_path, "span": hit.span, "summary": hit.summary, "score": hit.score}
            for hit in hits[:20]
        ],
    }


def _week_markers(text: str, *, source_path: str, span: str) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    start_line = _span_start_line(span) or 1
    specific_patterns: list[tuple[str, str]] = [
        ("iso_week", r"\b(20\d{2})[-_/ ]?W(?:eek)?[-_ ]?([0-5]?\d)\b"),
        ("cn_year_week", r"(20\d{2})\s*年\s*第?\s*([0-5]?\d)\s*周"),
    ]
    generic_patterns: list[tuple[str, str]] = [
        ("cn_week", r"第\s*([0-5]?\d)\s*周"),
        ("en_week", r"\bweek\s*([0-5]?\d)\b"),
        ("compact_week", r"\bW([0-5]?\d)\b"),
    ]
    for offset, line in enumerate(text.splitlines(), start=0):
        stripped = line.strip()
        if not stripped:
            continue
        line_specific_weeks: set[int] = set()
        for _kind, pattern in specific_patterns:
            for match in re.finditer(pattern, stripped, flags=re.IGNORECASE):
                year = match.group(1)
                week = int(match.group(2))
                line_specific_weeks.add(week)
                key = f"{year}-W{week:02d}"
                label = key
                markers.append(
                    {
                        "key": key,
                        "label": label,
                        "source_path": source_path,
                        "span": span,
                        "line": start_line + offset,
                        "text": stripped[:220],
                    }
                )
        for _kind, pattern in generic_patterns:
            for match in re.finditer(pattern, stripped, flags=re.IGNORECASE):
                week = int(match.group(1))
                if week in line_specific_weeks:
                    continue
                key = f"{source_path}:W{week:02d}"
                label = f"第{week}周"
                markers.append(
                    {
                        "key": key,
                        "label": label,
                        "source_path": source_path,
                        "span": span,
                        "line": start_line + offset,
                        "text": stripped[:220],
                    }
                )
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for marker in markers:
        key = str(marker["key"])
        if key in seen:
            continue
        seen.add(key)
        result.append(marker)
    return result


def _aggregate_line_range(root: Path, question: str, *, source_root: Path | None = None, limit: int) -> tuple[list[SearchHit], dict[str, Any]]:
    request = _parse_line_range_request(question)
    if request is None:
        return [], {"mode": "line_range", "found": False, "error": "line range not parsed"}
    requested_path, start_line, end_line = request
    if source_root is not None:
        source_hit, source_result = _source_line_range_hit(root, source_root, requested_path, start_line, end_line)
        if source_hit is not None:
            return [source_hit], source_result
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        source_path = _resolve_source_path(conn, requested_path)
        if not source_path:
            return [], {
                "mode": "line_range",
                "found": False,
                "requested_path": requested_path,
                "start_line": start_line,
                "end_line": end_line,
                "error": "file not found",
            }
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            WHERE source_path = ?
            ORDER BY span
            LIMIT ?
            """,
            (source_path, max(limit * 4, 80)),
        ).fetchall()
    finally:
        conn.close()
    hits: list[SearchHit] = []
    for row in rows:
        chunk_start = _span_start_line(str(row["span"] or ""))
        chunk_end = _span_end_line(str(row["span"] or ""))
        if chunk_start is None or chunk_end is None or chunk_end < start_line or chunk_start > end_line:
            continue
        text_lines = str(row["text"] or "").splitlines()
        local_start = max(start_line, chunk_start)
        local_end = min(end_line, chunk_start + max(len(text_lines), 1) - 1, chunk_end)
        first_index = max(0, local_start - chunk_start)
        last_index = max(first_index, local_end - chunk_start)
        selected = text_lines[first_index : last_index + 1]
        if not selected:
            continue
        span = f"L{local_start}" if local_start == local_end else f"L{local_start}-L{local_end}"
        hits.append(
            SearchHit(
                chunk_id=f"{row['chunk_id']}:line_range:{local_start}-{local_end}",
                source_path=str(row["source_path"]),
                normalized_path=str(row["normalized_path"]),
                span=span,
                text="\n".join(selected),
                summary=f"Requested line range {span} from {row['source_path']}",
                tags=[item for item in str(row["tags"] or "").split() if item],
                evidence_type=str(row["evidence_type"] or ""),
                score=260,
                reason="line_range",
            )
        )
    return hits, {
        "mode": "line_range",
        "found": bool(hits),
        "requested_path": requested_path,
        "source_path": source_path,
        "start_line": start_line,
        "end_line": end_line,
        "ranges": [
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "text": hit.text,
            }
            for hit in hits[:10]
        ],
    }


def _source_line_range_hit(
    normalized_root: Path,
    source_root: Path,
    requested_path: str,
    start_line: int,
    end_line: int,
) -> tuple[SearchHit | None, dict[str, Any]]:
    source_file = _resolve_source_file(source_root, requested_path)
    if source_file is None:
        return None, {}
    if source_file.suffix.casefold() not in SOURCE_GREP_EXTENSIONS:
        return None, {}
    try:
        text_result = _read_source_text(source_file)
    except OSError:
        return None, {}
    lines = text_result.splitlines()
    if not lines:
        return None, {}
    local_start = max(1, start_line)
    local_end = min(len(lines), end_line)
    if local_start > local_end:
        return None, {}
    selected = lines[local_start - 1 : local_end]
    relative_path = source_file.relative_to(source_root).as_posix()
    span = f"L{local_start}" if local_start == local_end else f"L{local_start}-L{local_end}"
    text = "\n".join(selected)
    tags = ["line_range", "source_line_range", "live_source"]
    if _source_newer_than_index(normalized_root, source_file, relative_path):
        tags.append("source_newer_than_index")
    hit = SearchHit(
        chunk_id=_source_line_chunk_id(relative_path, local_start, local_end, text),
        source_path=relative_path,
        normalized_path=f"source://{relative_path}",
        span=span,
        text=text,
        summary=f"Live source line range {span} from {relative_path}",
        tags=tags,
        evidence_type=_source_path_evidence_type(relative_path),
        score=320,
        reason="line_range",
    )
    return hit, {
        "mode": "line_range",
        "found": True,
        "requested_path": requested_path,
        "source_path": relative_path,
        "start_line": start_line,
        "end_line": end_line,
        "source_current": True,
        "ranges": [
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "text": hit.text,
            }
        ],
    }


def _resolve_source_file(source_root: Path, requested_path: str) -> Path | None:
    normalized = requested_path.replace("\\", "/").strip().strip("/").casefold()
    if not normalized or ".." in Path(normalized).parts:
        return None
    direct = (source_root / normalized).resolve()
    try:
        direct.relative_to(source_root.resolve())
    except ValueError:
        return None
    if direct.is_file():
        return direct
    basename = Path(normalized).name
    matches = [
        path
        for path in sorted(source_root.rglob(basename))
        if path.is_file() and path.name.casefold() == basename
    ]
    return matches[0].resolve() if matches else None


def _read_source_text(path: Path) -> str:
    raw = path.read_bytes()
    sample = raw[:4096]
    if sample.startswith(b"\xff\xfe"):
        encoding = "utf-16le"
    elif sample.startswith(b"\xfe\xff"):
        encoding = "utf-16be"
    elif sample.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    elif sample[1:2] == b"\x00" or sample[3:4] == b"\x00":
        encoding = "utf-16le"
    else:
        encoding = "utf-8"
    return raw.decode(encoding, errors="replace").replace("\r\n", "\n")


def _source_line_chunk_id(source_path: str, start_line: int, end_line: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_path}:{start_line}:{end_line}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"src_line_{digest}"


def _resolve_source_path(conn: sqlite3.Connection, requested_path: str) -> str:
    normalized = requested_path.replace("\\", "/").casefold()
    rows = conn.execute(
        """
        SELECT source_path
        FROM files
        WHERE lower(replace(source_path, '\\', '/')) = ?
           OR lower(replace(normalized_path, '\\', '/')) = ?
           OR lower(source_path) LIKE ?
        ORDER BY length(source_path), source_path
        LIMIT 1
        """,
        (normalized, normalized, f"%{Path(requested_path).name.casefold()}"),
    ).fetchall()
    return str(rows[0]["source_path"]) if rows else ""


def _aggregate_file_inventory(root: Path, question: str, *, limit: int) -> tuple[list[SearchHit], dict[str, Any]]:
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    filter_name, where_sql, params = _file_inventory_filter(question)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT c.*
            FROM chunks c
            JOIN files f ON f.source_path = c.source_path
            WHERE {where_sql}
            ORDER BY
              CASE c.evidence_type
                WHEN 'runtime_code' THEN 0
                WHEN 'test' THEN 1
                WHEN 'config' THEN 2
                WHEN 'doc' THEN 3
                ELSE 4
              END,
              c.source_path,
              c.span
            LIMIT ?
            """,
            (*params, max(limit * 4, 80)),
        ).fetchall()
    finally:
        conn.close()
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for row in rows:
        source_path = str(row["source_path"])
        if source_path in seen or source_path.endswith((".manifest.json", ".attributes.json")):
            continue
        seen.add(source_path)
        hits.append(_row_to_search_hit(row, score=120, reason="file_inventory"))
        if len(hits) >= limit:
            break
    return hits, {
        "mode": "file_inventory",
        "filter": filter_name,
        "count": len(hits),
        "files": [
            {
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "summary": hit.summary,
            }
            for hit in hits[:50]
        ],
    }


def _aggregate_symbol_inventory(root: Path, question: str, *, limit: int) -> tuple[list[SearchHit], dict[str, Any]]:
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    source_patterns = _symbol_inventory_source_patterns(question)
    kind_filter = _symbol_inventory_kind_filter(question)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        sources = _symbol_inventory_sources(conn, source_patterns, limit=12)
        if sources:
            placeholders = ",".join("?" for _ in sources)
            kind_sql = ""
            params: list[Any] = [*sources]
            if kind_filter:
                kind_placeholders = ",".join("?" for _ in kind_filter)
                kind_sql = f" AND kind IN ({kind_placeholders})"
                params.extend(kind_filter)
            symbol_rows = conn.execute(
                f"""
                SELECT source_path, symbol, kind, line
                FROM symbols
                WHERE source_path IN ({placeholders}){kind_sql}
                ORDER BY source_path, line, kind, symbol
                LIMIT ?
                """,
                (*params, max(limit * 4, 80)),
            ).fetchall()
            chunk_rows = conn.execute(
                f"""
                SELECT *
                FROM chunks
                WHERE source_path IN ({placeholders})
                ORDER BY source_path, span
                LIMIT ?
                """,
                (*sources, max(len(sources) * 2, 12)),
            ).fetchall()
        else:
            symbol_rows = []
            chunk_rows = []
    finally:
        conn.close()
    hits: list[SearchHit] = []
    seen_sources: set[str] = set()
    for row in chunk_rows:
        source_path = str(row["source_path"])
        if source_path in seen_sources:
            continue
        seen_sources.add(source_path)
        hits.append(_row_to_search_hit(row, score=130, reason="symbol_inventory"))
    symbols = [
        {
            "source_path": str(row["source_path"]),
            "symbol": str(row["symbol"]),
            "kind": str(row["kind"] or "symbol"),
            "line": int(row["line"] or 0),
        }
        for row in symbol_rows
    ]
    return hits[:limit], {
        "mode": "symbol_inventory",
        "filter": ",".join(kind_filter) if kind_filter else "all_symbols",
        "sources": sources,
        "count": len(symbols),
        "symbols": symbols[:80],
    }


def _symbol_inventory_sources(conn: sqlite3.Connection, patterns: list[str], *, limit: int) -> list[str]:
    rows = []
    seen: set[str] = set()
    if patterns:
        for pattern in patterns:
            like = f"%{pattern}%"
            for row in conn.execute(
                """
                SELECT source_path
                FROM files
                WHERE source_path LIKE ? OR normalized_path LIKE ?
                ORDER BY length(source_path), source_path
                LIMIT ?
                """,
                (like, like, limit),
            ):
                source_path = str(row["source_path"])
                if source_path not in seen:
                    seen.add(source_path)
                    rows.append(source_path)
                if len(rows) >= limit:
                    return rows
    return rows


def _symbol_inventory_source_patterns(question: str) -> list[str]:
    patterns = re.findall(r"[\w./\\-]+\.[A-Za-z0-9]{1,8}", question)
    if patterns:
        return _dedupe_queries([item.replace("\\", "/") for item in patterns], limit=8)
    basenames = [
        token
        for token in re.findall(r"[A-Za-z0-9_-]+", question)
        if token.casefold() not in ENGLISH_QUERY_STOPWORDS
        and token.casefold() not in {"functions", "function", "classes", "class", "symbols", "symbol", "methods", "method", "list"}
    ]
    return _dedupe_queries(basenames, limit=4)


def _symbol_inventory_kind_filter(question: str) -> list[str]:
    lowered = question.casefold()
    kinds: list[str] = []
    if any(marker in lowered for marker in ("function", "functions", "method", "methods", "函数", "方法")):
        kinds.append("function")
    if any(marker in lowered for marker in ("class", "classes", "类")):
        kinds.append("class")
    if any(marker in lowered for marker in ("config", "key", "keys", "配置", "键")):
        kinds.append("config_key")
    if any(marker in lowered for marker in ("import", "imports", "导入")):
        kinds.append("import")
    return _dedupe_queries(kinds, limit=6)


def _file_inventory_filter(question: str) -> tuple[str, str, tuple[Any, ...]]:
    lowered = question.casefold()
    directory = _file_inventory_directory(question)
    if directory:
        return (
            f"directory:{directory}",
            "(f.source_path = ? OR f.source_path LIKE ?)",
            (directory, f"{directory}/%"),
        )
    if any(marker in lowered for marker in ("python", ".py", "py files", "py 文件", "python 文件")):
        return "python_files", "(f.file_type = ? OR f.source_path LIKE ?)", ("py", "%.py")
    if any(marker in lowered for marker in ("test file", "test files", "tests", "测试文件", "测试")):
        return "test_files", "(f.evidence_type = ? OR f.source_path LIKE ? OR f.source_path LIKE ?)", ("test", "%test%", "%tests/%")
    if any(marker in lowered for marker in ("config", "configuration", "配置")):
        return (
            "config_files",
            "(f.evidence_type = ? OR f.file_type IN ('yaml','yml','json','toml','ini','env'))",
            ("config",),
        )
    if any(marker in lowered for marker in ("doc", "docs", "document", "文档")):
        return (
            "doc_files",
            "(f.evidence_type = ? OR f.file_type IN ('md','pdf','docx','doc','rtf','pptx'))",
            ("doc",),
        )
    return "all_files", "1 = 1", ()


def _file_inventory_directory(question: str) -> str:
    patterns = [
        r"\b(?:under|inside|within|in)\s+([A-Za-z0-9_./\\-]+/?)(?=\s|$|[?.!,])",
        r"(?:目录|文件夹)\s*([A-Za-z0-9_./\\-]+/?)(?=\s|$|[?.!,])",
    ]
    candidates: list[str] = []
    for pattern in patterns:
        candidates.extend(match.group(1) for match in re.finditer(pattern, question, re.IGNORECASE))
    candidates.extend(
        token
        for token in re.findall(r"[A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)+/?", question)
        if "." not in Path(token.rstrip("/\\")).name
    )
    ignored = {"this", "project", "repo", "repository", "files", "file", "folder", "directory"}
    for candidate in candidates:
        cleaned = candidate.strip().strip("`'\".,;:?!()[]{}").replace("\\", "/").strip("/")
        if not cleaned or cleaned.casefold() in ignored:
            continue
        parts = [part for part in cleaned.split("/") if part and part.casefold() not in ignored]
        if parts:
            return "/".join(parts)
    return ""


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
    grouped: dict[str, SearchHit] = {}
    for hit in [*existing_hits, *inventory_hits]:
        relevance = _fuzzy_relevance(terms, " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)]))
        if relevance <= 0 and hit.reason not in {"fts", "metadata"}:
            continue
        scored = SearchHit(
            chunk_id=hit.chunk_id,
            source_path=hit.source_path,
            normalized_path=hit.normalized_path,
            span=hit.span,
            text=hit.text,
            summary=hit.summary,
            tags=hit.tags,
            evidence_type=hit.evidence_type,
            score=max(hit.score, 55 + relevance),
            reason="candidate_file",
        )
        current = grouped.get(scored.source_path)
        if current is None or scored.score > current.score:
            grouped[scored.source_path] = scored
    hits = sorted(grouped.values(), key=lambda item: item.score, reverse=True)[:limit]
    files = [
        {
            "source_path": hit.source_path,
            "normalized_path": hit.normalized_path,
            "evidence_type": hit.evidence_type,
            "summary": hit.summary,
            "score": hit.score,
            "tags": hit.tags,
        }
        for hit in hits
    ]
    return hits, files


def _merge_query_file_candidates(retrieve_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in retrieve_results:
        file_gate = item.get("file_gate") if isinstance(item.get("file_gate"), dict) else {}
        for record in file_gate.get("accepted_files") or []:
            if not isinstance(record, dict):
                continue
            source_path = str(record.get("source_path") or "")
            if not source_path:
                continue
            current = grouped.get(source_path)
            if current is None or float(record.get("confidence") or 0) > float(current.get("confidence") or 0):
                grouped[source_path] = {**record, "source": "query_file_gate"}
    return sorted(grouped.values(), key=lambda item: float(item.get("confidence") or 0), reverse=True)


def _merge_candidate_files(base: list[dict[str, Any]], additions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for item in [*additions, *base]:
        if not isinstance(item, dict):
            continue
        source_path = str(item.get("source_path") or "")
        if not source_path:
            continue
        current = grouped.get(source_path)
        if current is None or _candidate_sort_score(item) > _candidate_sort_score(current):
            grouped[source_path] = item
    return sorted(grouped.values(), key=_candidate_sort_score, reverse=True)


def _candidate_sort_score(item: dict[str, Any]) -> float:
    confidence = item.get("confidence")
    if confidence is not None:
        return float(confidence or 0)
    return float(item.get("score") or 0) * 0.5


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
        _with_candidate_confidence(question, analysis, item)
        for item in candidate_files
        if isinstance(item, dict)
    ]
    selected = [item for item in selected if float(item.get("confidence") or 0) >= threshold]
    selected.sort(key=lambda item: float(item.get("confidence") or 0), reverse=True)
    selected = selected[:limit]
    if not selected:
        return [], []
    if len(selected) <= 1:
        read_items = [_read_file_mirror(root, selected[0], threshold=threshold)]
    else:
        read_by_index: dict[int, tuple[SearchHit | None, dict[str, Any] | None]] = {}
        with ThreadPoolExecutor(max_workers=min(len(selected), 6)) as executor:
            futures = {
                executor.submit(_read_file_mirror, root, candidate, threshold=threshold): index
                for index, candidate in enumerate(selected)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    read_by_index[index] = future.result()
                except Exception as exc:
                    candidate = selected[index]
                    read_by_index[index] = (
                        None,
                        {
                            "source_path": str(candidate.get("source_path") or ""),
                            "normalized_path": str(candidate.get("normalized_path") or ""),
                            "confidence": float(candidate.get("confidence") or 0),
                            "threshold": threshold,
                            "status": "error",
                            "error": str(exc)[:300],
                        },
                    )
        read_items = [read_by_index[index] for index in sorted(read_by_index)]
    hits: list[SearchHit] = []
    files: list[dict[str, Any]] = []
    for hit, file_record in read_items:
        if hit is not None:
            hits.append(hit)
        if file_record is not None:
            files.append(file_record)
    return hits, files


def _with_candidate_confidence(question: str, analysis: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    if item.get("confidence") is not None:
        return item
    source_path = str(item.get("source_path") or "")
    haystack = " ".join(
        [
            source_path,
            str(item.get("normalized_path") or ""),
            str(item.get("summary") or ""),
            " ".join(_string_list(item.get("tags"))),
        ]
    )
    focus_terms = _focus_terms(question, analysis)
    focus_hits = [term for term in focus_terms if _term_in_text(term, haystack)]
    focus_ratio = len(focus_hits) / max(len(focus_terms), 1) if focus_terms else 1.0
    relevance = _fuzzy_relevance(focus_terms or _keyword_terms(question), haystack)
    confidence = min(100.0, max(0.0, 25 + min(relevance, 45) * 0.9 + focus_ratio * 28 + float(item.get("score") or 0) * 0.12))
    if _path_mentioned(question, source_path):
        confidence = min(100.0, confidence + 30)
    evidence_type = str(item.get("evidence_type") or "").casefold()
    if _asks_code_snippet(question) or _asks_reference_location(question):
        if evidence_type == "runtime_code":
            confidence = min(100.0, confidence + 34)
        elif evidence_type == "doc":
            confidence = max(0.0, confidence - 14)
    return {
        **item,
        "confidence": round(confidence, 1),
        "threshold": _file_candidate_threshold(question, analysis),
        "reason": str(item.get("reason") or f"candidate confidence; focus {len(focus_hits)}/{len(focus_terms)}"),
    }


def _read_file_mirror(root: Path, candidate: dict[str, Any], *, threshold: int) -> tuple[SearchHit | None, dict[str, Any] | None]:
    source_path = str(candidate.get("source_path") or "")
    normalized_path = str(candidate.get("normalized_path") or "")
    confidence = float(candidate.get("confidence") or 0)
    record = {
        "source_path": source_path,
        "normalized_path": normalized_path,
        "confidence": round(confidence, 1),
        "threshold": threshold,
        "status": "missing",
        "reason": str(candidate.get("reason") or ""),
    }
    if not source_path or not normalized_path or normalized_path.startswith("source://"):
        return None, record
    mirror_path = (root / normalized_path).resolve()
    try:
        mirror_path.relative_to(root.resolve())
    except ValueError:
        record["status"] = "path_escape_blocked"
        return None, record
    if not mirror_path.is_file():
        return None, record
    text = mirror_path.read_text(encoding="utf-8", errors="replace")
    record["status"] = "read"
    record["size"] = len(text)
    requested_by_llm = "llm requested" in record["reason"].casefold()
    hit = SearchHit(
        chunk_id=f"file_mirror:{stable_hash(source_path + ':' + normalized_path)}",
        source_path=source_path,
        normalized_path=normalized_path,
        span="file_mirror",
        text=text[:24000],
        summary=str(candidate.get("summary") or f"File mirror for {source_path}")[:260],
        tags=_dedupe_queries([*_string_list(candidate.get("tags")), "file_mirror", f"confidence:{int(confidence)}"], limit=24),
        evidence_type=str(candidate.get("evidence_type") or "generic"),
        score=(420 if requested_by_llm else 180) + confidence,
        reason="file_mirror",
        collector="read_file_mirrors",
        collector_score=confidence,
        collector_notes=f"file confidence {confidence:.0f}/{threshold}; {record['reason']}",
    )
    return hit, record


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
    hits: list[SearchHit] = []
    inspections: list[dict[str, Any]] = []
    selected_candidates = candidate_files[:limit]
    if len(selected_candidates) <= 1:
        inspected_items = [
            _inspect_candidate_file(root, question, selected_candidates[0], terms=terms, wants_structure=wants_structure)
        ] if selected_candidates else []
    else:
        inspected_items: dict[int, tuple[list[SearchHit], dict[str, Any] | None]] = {}
        with ThreadPoolExecutor(max_workers=min(len(selected_candidates), 6)) as executor:
            futures = {
                executor.submit(_inspect_candidate_file, root, question, candidate, terms=terms, wants_structure=wants_structure): index
                for index, candidate in enumerate(selected_candidates)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    inspected_items[index] = future.result()
                except Exception:
                    inspected_items[index] = ([], None)
        inspected_items = [inspected_items[index] for index in sorted(inspected_items)]
    for item_hits, inspection in inspected_items:
        hits.extend(item_hits)
        if inspection:
            inspections.append(inspection)
    return hits, inspections


def _inspect_candidate_file(
    root: Path,
    question: str,
    candidate: dict[str, Any],
    *,
    terms: list[str],
    wants_structure: bool,
) -> tuple[list[SearchHit], dict[str, Any] | None]:
    source_path = str(candidate.get("source_path") or "")
    if not source_path:
        return [], None
    try:
        inspected = inspect_path(root, source_path)
    except FileNotFoundError:
        return [], None
    manifest = inspected.get("manifest") or {}
    attrs = inspected.get("attributes") or {}
    if not manifest or not attrs:
        return [], None
    tags = _string_list(attrs.get("tags"))[:30]
    chunks = [item for item in attrs.get("chunks") or [] if isinstance(item, dict)]
    relevant_chunks = _relevant_file_chunks(chunks, terms, limit=4)
    symbols = _symbol_preview(attrs.get("symbol_details") or [], limit=16)
    config_keys = _string_list(attrs.get("config_keys"))[:16]
    imports = _string_list(attrs.get("imports"))[:12]
    segments = attrs.get("segments") or []
    chunk_preview = [
        {
            "span": str(chunk.get("span") or ""),
            "evidence_type": str(chunk.get("evidence_type") or ""),
            "summary": str(chunk.get("summary") or "")[:180],
        }
        for chunk in (relevant_chunks or chunks[:8])
    ]
    inspection = {
        "source_path": str(manifest.get("source_path") or source_path),
        "normalized_path": str(manifest.get("normalized_path") or candidate.get("normalized_path") or ""),
        "file_type": str(manifest.get("file_type") or ""),
        "status": str(manifest.get("status") or ""),
        "summary": str(manifest.get("summary") or attrs.get("summary") or "")[:300],
        "tags": tags[:16],
        "chunk_count": len(chunks),
        "symbols": symbols[:8],
        "config_keys": config_keys[:8],
        "imports": imports[:8],
        "segment_count": len(segments) if isinstance(segments, list) else 0,
        "chunks": chunk_preview[:5],
        "relevant_text": "\n\n".join(str(chunk.get("text") or "")[:1200] for chunk in relevant_chunks),
    }
    text = _render_inspection_evidence(inspection)
    relevance = _fuzzy_relevance(terms, text)
    path_mentioned = _path_mentioned(question, source_path)
    score = 90 + relevance + (120 if path_mentioned else 0) + (90 if wants_structure else 0)
    hits = [
        SearchHit(
            chunk_id=f"inspect:{stable_hash(source_path)}",
            source_path=source_path,
            normalized_path=str(inspection["normalized_path"]),
            span="inspect",
            text=text,
            summary=f"Structured inspection for {source_path}",
            tags=_dedupe_queries([*tags, "inspect", "attributes"], limit=20),
            evidence_type=str(candidate.get("evidence_type") or "generic"),
            score=score,
            reason="inspect_candidate_files",
        )
    ]
    for index, chunk in enumerate(relevant_chunks):
        chunk_text = str(chunk.get("text") or "")
        if not chunk_text.strip():
            continue
        chunk_span = str(chunk.get("span") or f"chunk:{index + 1}")
        chunk_relevance = _fuzzy_relevance(terms, " ".join([source_path, str(chunk.get("summary") or ""), chunk_text]))
        hits.append(
            SearchHit(
                chunk_id=f"inspect_chunk:{stable_hash(source_path + ':' + chunk_span + ':' + str(index))}",
                source_path=source_path,
                normalized_path=str(inspection["normalized_path"]),
                span=chunk_span,
                text=chunk_text,
                summary=str(chunk.get("summary") or f"Relevant chunk from {source_path}")[:220],
                tags=_dedupe_queries([*tags, "inspect", "candidate_chunk"], limit=20),
                evidence_type=str(chunk.get("evidence_type") or candidate.get("evidence_type") or "generic"),
                score=120 + chunk_relevance + (120 if path_mentioned else 0),
                reason="inspect_candidate_files",
            )
        )
    return hits, inspection


def _relevant_file_chunks(chunks: list[dict[str, Any]], terms: list[str], *, limit: int) -> list[dict[str, Any]]:
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for index, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "")
        summary = str(chunk.get("summary") or "")
        haystack = " ".join([summary, text])
        relevance = _fuzzy_relevance(terms, haystack)
        if relevance <= 0:
            continue
        scored.append((relevance, index, chunk))
    return [chunk for _score, _index, chunk in sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]]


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


def _symbol_preview(items: Any, *, limit: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        result.append(
            {
                "name": str(item.get("name") or "")[:120],
                "kind": str(item.get("kind") or "symbol"),
                "line": int(item.get("line") or 0),
            }
        )
        if len(result) >= limit:
            break
    return result


def _render_inspection_evidence(inspection: dict[str, Any]) -> str:
    lines = [
        f"Structured inspection for {inspection.get('source_path')}",
        f"File type: {inspection.get('file_type')}",
        f"Status: {inspection.get('status')}",
        f"Summary: {inspection.get('summary')}",
        "Tags: " + ", ".join(_string_list(inspection.get("tags"))),
        f"Chunk count: {inspection.get('chunk_count')}",
    ]
    if inspection.get("config_keys"):
        lines.append("Config keys: " + ", ".join(_string_list(inspection.get("config_keys"))))
    if inspection.get("imports"):
        lines.append("Imports: " + ", ".join(_string_list(inspection.get("imports"))))
    symbols = inspection.get("symbols") or []
    if isinstance(symbols, list) and symbols:
        lines.append(
            "Symbols: "
            + ", ".join(
                f"{item.get('kind')}:{item.get('name')}@{item.get('line')}"
                for item in symbols
                if isinstance(item, dict)
            )
        )
    if int(inspection.get("segment_count") or 0):
        lines.append(f"Media segments: {inspection.get('segment_count')}")
    chunks = inspection.get("chunks") or []
    if isinstance(chunks, list) and chunks:
        lines.append("Chunks:")
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            lines.append(f"- {chunk.get('span')} [{chunk.get('evidence_type')}]: {chunk.get('summary')}")
    if inspection.get("relevant_text"):
        lines.append("Relevant text:")
        lines.append(str(inspection.get("relevant_text"))[:2400])
    return "\n".join(line for line in lines if str(line).strip())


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
    normalized_question = question.replace("\\", "/").casefold()
    needs_cross_file_coverage = _needs_cross_file_coverage(question, analysis)
    live_newer_sources = {
        hit.source_path
        for hit in hits
        if "source_newer_than_index" in hit.tags and str(hit.normalized_path).startswith("source://")
    }
    priority = {
        "runtime_code": 60,
        "test": 55,
        "config": 50,
        "memory": 45,
        "doc": 30,
        "media": 25,
        "data": 25,
        "generic": 10,
        "": 0,
    }
    wants_code = _asks_code_snippet(question)
    wants_reference = _asks_reference_location(question)
    ranked: list[SearchHit] = []
    for hit in hits:
        if hit.source_path in live_newer_sources and not str(hit.normalized_path).startswith("source://"):
            continue
        haystack = " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)])
        relevance = _fuzzy_relevance(terms, haystack)
        covers_focus = _hit_covers_focus_terms(question, analysis, hit)
        focus_bonus = 0
        if analysis.get("intent") not in {"count", "list"} and not needs_cross_file_coverage:
            if covers_focus:
                focus_bonus = 35
            elif terms:
                focus_bonus = -70
        concrete_bonus = 0
        if _asks_concrete_value_question(question):
            if _hit_has_concrete_value(hit):
                concrete_bonus = 45
            elif not covers_focus:
                concrete_bonus = -90
        evidence_bonus = priority.get(hit.evidence_type, 0)
        code_bonus = 0
        if wants_code:
            if hit.evidence_type == "runtime_code":
                code_bonus = 90
            elif hit.evidence_type == "test":
                code_bonus = 25
            elif hit.evidence_type == "doc":
                code_bonus = -20
        reference_bonus = 0
        if wants_reference:
            if _hit_has_reference_line(question, hit):
                reference_bonus = 110 if hit.evidence_type in {"runtime_code", "test"} else 55
            elif hit.evidence_type == "runtime_code":
                reference_bonus = -35
        path_bonus = 8 if any(term and term.casefold() in hit.source_path.casefold() for term in terms) else 0
        source_folded = hit.source_path.replace("\\", "/").casefold()
        basename = Path(hit.source_path).name.casefold()
        path_mentioned = (source_folded and source_folded in normalized_question) or (basename and basename in normalized_question)
        mentioned_bonus = 120 if path_mentioned else 80 if "mentioned_file" in hit.reason or "mentioned_source_file" in hit.reason else 0
        inventory_bonus = 260 if analysis.get("intent") == "list" and hit.reason == "file_inventory" else 0
        if analysis.get("intent") == "list" and hit.reason == "symbol_inventory":
            inventory_bonus = max(inventory_bonus, 110)
        if analysis.get("intent") == "count" and "aggregate" in hit.reason:
            inventory_bonus = max(inventory_bonus, 180)
        if hit.reason == "line_range":
            inventory_bonus = max(inventory_bonus, 160)
        if hit.reason in {"context_citation", "context_text"} and len(terms) <= 3:
            inventory_bonus = max(inventory_bonus, 90)
        if "inspect_candidate_files" in hit.reason and _asks_structured_inspect(question):
            inventory_bonus = max(inventory_bonus, 140)
        if needs_cross_file_coverage and hit.reason in {"candidate_file", "inspect_candidate_files"}:
            inventory_bonus = max(inventory_bonus, 120 if hit.reason == "inspect_candidate_files" else 90)
        if "inspect_candidate_files" in hit.reason:
            inventory_bonus = max(inventory_bonus, 80)
        if analysis.get("intent") == "count" and "inspect_candidate_files" in hit.reason:
            inventory_bonus -= 120
        source_grep_bonus = 120 if "source_grep" in hit.reason and "source_newer_than_index" in hit.tags else 0
        if "source_grep" in hit.reason and not _hit_covers_focus_terms(question, analysis, hit):
            source_grep_bonus -= 90
        source_mentioned_bonus = 140 if "mentioned_source_file" in hit.reason and "source_newer_than_index" in hit.tags else 0
        collector_quality = float(getattr(hit, "collector_score", 0.0) or 0.0)
        ranked.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                source_path=hit.source_path,
                normalized_path=hit.normalized_path,
                span=hit.span,
                text=hit.text,
                summary=hit.summary,
                tags=hit.tags,
                evidence_type=hit.evidence_type,
                score=hit.score
                + evidence_bonus
                + code_bonus
                + reference_bonus
                + relevance
                + focus_bonus
                + concrete_bonus
                + path_bonus
                + mentioned_bonus
                + inventory_bonus
                + source_grep_bonus
                + source_mentioned_bonus
                + collector_quality,
                # collector_quality is a self-grade from the evidence gatherer.
                # It rewards deep, focused evidence and demotes rough weak matches.
                # Keep the original score components visible in the reason chain.
                reason=f"{hit.reason}+rank_evidence",
                collector=hit.collector,
                collector_score=hit.collector_score,
                collector_notes=hit.collector_notes,
            )
        )
    gated, filtered = _gate_ranked_evidence(question, analysis, ranked)
    ranked_all = sorted(gated, key=lambda item: item.score, reverse=True)
    selected_limit = _adaptive_evidence_limit(
        question,
        analysis,
        ranked_all,
        requested_limit=limit,
        candidate_sources=candidate_sources,
    )
    if needs_cross_file_coverage:
        ranked = _diverse_source_hits(ranked_all, limit=selected_limit, per_source_cap=2)
        policy_mode = "cross_file_coverage"
    elif _asks_comparison_question(question):
        ranked = _diverse_comparison_hits(ranked_all, limit=selected_limit)
        policy_mode = "comparison_diversity"
    else:
        ranked = _cap_low_value_duplicates(ranked_all, limit=selected_limit)
        policy_mode = "direct_relevance"
    available_sources = sorted({hit.source_path for hit in ranked_all if hit.source_path})
    selected_sources = sorted({hit.source_path for hit in ranked if hit.source_path})
    return ranked, {
        "policy": "自适应证据预算：简单问题优先直接相关证据，多文件/综合问题优先 source 覆盖，冲突/对比问题优先多方证据。",
        "policy_mode": policy_mode,
        "requested_limit": limit,
        "selected_limit": selected_limit,
        "available_source_count": len(available_sources),
        "selected_source_count": len(selected_sources),
        "selected_sources": selected_sources[:20],
        "filtered_count": len(filtered),
        "filtered": filtered[:20],
        "ranked": [
            {
                "chunk_id": hit.chunk_id,
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "score": hit.score,
                "reason": hit.reason,
                "collector": hit.collector,
                "collector_score": hit.collector_score,
                "collector_notes": hit.collector_notes,
            }
            for hit in ranked[: min(selected_limit, 20)]
        ],
    }


def _gate_ranked_evidence(question: str, analysis: dict[str, Any], hits: list[SearchHit]) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    gated: list[SearchHit] = []
    filtered: list[dict[str, Any]] = []
    for hit in hits:
        decision = _evidence_gate_decision(question, analysis, hit)
        if decision["keep"]:
            gated.append(
                SearchHit(
                    chunk_id=hit.chunk_id,
                    source_path=hit.source_path,
                    normalized_path=hit.normalized_path,
                    span=hit.span,
                    text=hit.text,
                    summary=hit.summary,
                    tags=[*hit.tags, f"gate:{int(decision['confidence'])}"],
                    evidence_type=hit.evidence_type,
                    score=hit.score + float(decision["confidence"]) * 0.25,
                    reason=f"{hit.reason}+evidence_gate",
                    collector=hit.collector,
                    collector_score=hit.collector_score,
                    collector_notes=_append_note(hit.collector_notes, f"gate {int(decision['confidence'])}: {decision['reason']}"),
                )
            )
        else:
            filtered.append(
                {
                    "chunk_id": hit.chunk_id,
                    "source_path": hit.source_path,
                    "span": hit.span,
                    "evidence_type": hit.evidence_type,
                    "confidence": round(float(decision["confidence"]), 1),
                    "threshold": decision["threshold"],
                    "reason": decision["reason"],
                    "collector": hit.collector,
                    "collector_score": hit.collector_score,
                    "collector_notes": hit.collector_notes,
                }
            )
    return gated, filtered


def _evidence_gate_decision(question: str, analysis: dict[str, Any], hit: SearchHit) -> dict[str, Any]:
    focus_terms = _focus_terms(question, analysis)
    haystack = " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text[:3000], " ".join(hit.tags)])
    focus_hits = [term for term in focus_terms if _term_in_hit(term, hit)]
    focus_ratio = len(focus_hits) / max(len(focus_terms), 1) if focus_terms else 1.0
    relevance = _fuzzy_relevance(focus_terms or _keyword_terms(question), haystack)
    collector_score = float(hit.collector_score or 0.0)
    confidence = collector_score * 0.55 + min(relevance, 50.0) * 0.75 + focus_ratio * 22.0
    reasons: list[str] = [f"focus {len(focus_hits)}/{len(focus_terms)}", f"collector {collector_score:.0f}"]

    strong_path = _path_mentioned(question, hit.source_path) or "mentioned_file" in hit.reason or "mentioned_source_file" in hit.reason
    if strong_path:
        confidence += 30
        reasons.append("explicit path/mentioned file")
    if hit.collector in {"inspect_candidate_files", "read_mentioned_files", "aggregate_evidence"}:
        confidence += 10
        reasons.append("deep collector")
    if hit.reason in {"line_range"} or "line_range" in hit.reason or "aggregate" in hit.reason:
        confidence += 18
        reasons.append("structured aggregate")
    if hit.evidence_type in {"runtime_code", "test", "config", "memory"}:
        confidence += 8
        reasons.append("authoritative type")

    concrete_required = _asks_concrete_value_question(question)
    if concrete_required:
        if _hit_has_concrete_value(hit):
            confidence += 18
            reasons.append("contains concrete value")
        else:
            confidence -= 34
            reasons.append("missing concrete value")

    threshold = _evidence_gate_threshold(question, analysis, focus_terms)
    keep = confidence >= threshold
    if strong_path and collector_score >= 35:
        keep = True
    if hit.collector == "aggregate_evidence" and collector_score >= 35:
        keep = True
    if hit.collector == "agent_collect_evidence" and collector_score >= 60:
        keep = True
    if hit.collector == "read_source_files" and collector_score >= 60:
        keep = True
    if not keep:
        reasons.append("below gate threshold")
    return {
        "keep": keep,
        "confidence": max(0.0, min(100.0, confidence)),
        "threshold": threshold,
        "reason": "; ".join(reasons[:8]),
    }


def _evidence_gate_threshold(question: str, analysis: dict[str, Any], focus_terms: list[str]) -> int:
    if not focus_terms:
        return 30
    if _asks_concrete_value_question(question):
        return 58
    if _needs_cross_file_coverage(question, analysis):
        return 42
    if _asks_comparison_question(question):
        return 44
    if str(analysis.get("intent") or "").casefold() in {"summary", "count", "list"}:
        return 42
    return 48


def _append_note(notes: str, extra: str) -> str:
    if not notes:
        return extra
    return f"{notes}; {extra}"


def _verify_evidence(question: str, hits: list[SearchHit], analysis: dict[str, Any]) -> dict[str, Any]:
    authoritative_types = {"runtime_code", "test", "config", "memory"}
    authoritative = [hit for hit in hits if hit.evidence_type in authoritative_types]
    secondary = [hit for hit in hits if hit.evidence_type not in authoritative_types]
    evidence_types = sorted({hit.evidence_type for hit in hits})
    conflict_signals: list[str] = []
    numeric_values = _numeric_values_by_source(hits[:8])
    distinct_numbers = sorted({value["value"] for value in numeric_values})
    asks_choice = any(marker in question.casefold() for marker in ("还是", "或者", "or", "which", "真实", "actual", "correct"))
    if len(distinct_numbers) >= 2 and asks_choice:
        conflict_signals.append("numeric_disagreement")
    if _asks_comparison_question(question) and len({hit.source_path for hit in hits}) >= 2:
        conflict_signals.append("comparison_requested")
    if authoritative and secondary and any(hit.evidence_type == "doc" for hit in secondary):
        conflict_signals.append("authoritative_evidence_preferred_over_docs")
    if not hits:
        sufficiency = "none"
    elif authoritative or len(hits) >= 2:
        sufficiency = "supported"
    else:
        sufficiency = "weak"
    return {
        "sufficiency": sufficiency,
        "evidence_types": evidence_types,
        "authoritative_sources": [_evidence_ref(hit) for hit in authoritative[:6]],
        "secondary_sources": [_evidence_ref(hit) for hit in secondary[:6]],
        "conflict_signals": conflict_signals,
        "numeric_values": numeric_values[:12],
        "policy": "Treat runtime code, tests, config, and memory as stronger evidence than stale or generic docs; report conflicts instead of hiding them.",
    }


def _candidate_source_paths(candidate_files: list[dict[str, Any]]) -> list[str]:
    return _dedupe_queries(
        [str(item.get("source_path") or "") for item in candidate_files if isinstance(item, dict)],
        limit=80,
    )


def _high_value_candidate_sources(candidate_files: list[dict[str, Any]]) -> list[str]:
    sources: list[str] = []
    for item in candidate_files:
        if not isinstance(item, dict):
            continue
        source_path = str(item.get("source_path") or "")
        if not source_path:
            continue
        folded = source_path.replace("\\", "/").casefold()
        tags = {tag.casefold() for tag in _string_list(item.get("tags"))}
        evidence_type = str(item.get("evidence_type") or "").casefold()
        if (
            evidence_type in {"doc", "data", "config", "media"}
            or folded.endswith((".pdf", ".docx", ".xlsx", ".pptx", ".md", ".txt"))
            or tags.intersection({"pdf", "docx", "xlsx", "manual", "spec", "metadata"})
        ):
            sources.append(source_path)
    return _dedupe_queries(sources, limit=40)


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
    base = max(1, requested_limit)
    source_count = len(set(candidate_sources or [])) or len({hit.source_path for hit in ranked_all if hit.source_path})
    if _needs_cross_file_coverage(question, analysis):
        if source_count <= 0:
            return max(base, 8)
        return min(40, max(base, 12, min(source_count * 2, 28)))
    if _asks_comparison_question(question):
        return min(24, max(base, min(max(source_count, 2) * 2, 16)))
    if analysis.get("intent") in {"count", "list"}:
        return min(32, max(base, 12))
    return min(16, base)


def _diverse_source_hits(hits: list[SearchHit], *, limit: int, per_source_cap: int = 2) -> list[SearchHit]:
    if limit <= 0:
        return []
    selected: list[SearchHit] = []
    selected_ids: set[str] = set()
    source_counts: dict[str, int] = {}
    for hit in hits:
        if not hit.source_path or hit.source_path in source_counts:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        source_counts[hit.source_path] = 1
        if len(selected) >= limit:
            return selected
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        count = source_counts.get(hit.source_path, 0)
        if count >= per_source_cap:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        source_counts[hit.source_path] = count + 1
        if len(selected) >= limit:
            return selected
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        if len(selected) >= limit:
            return selected
    return selected


def _cap_low_value_duplicates(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    selected: list[SearchHit] = []
    selected_ids: set[str] = set()
    source_counts: dict[str, int] = {}
    for hit in hits:
        count = source_counts.get(hit.source_path, 0)
        is_strong = (
            hit.evidence_type in {"runtime_code", "test", "config", "memory"}
            or "mentioned_file" in hit.reason
            or ("source_grep" in hit.reason and float(getattr(hit, "collector_score", 0.0) or 0.0) >= 70)
            or _span_start_line(hit.span) is not None
        )
        if count >= 4 and not is_strong:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        source_counts[hit.source_path] = count + 1
        if len(selected) >= limit:
            return selected
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        selected.append(hit)
        if len(selected) >= limit:
            return selected
    return selected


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


def _focus_terms(question: str, analysis: dict[str, Any]) -> list[str]:
    broad = {
        "robo",
        "robot",
        "roboparty",
        "party",
        "pdf",
        "文件",
        "文档",
        "里面",
        "查找",
        "搜索",
        "找到",
        "设计",
    }
    terms: list[str] = []
    for term in _keyword_terms(question):
        folded = term.casefold()
        if folded in broad:
            continue
        if len(term) < 2:
            continue
        terms.append(term)
    return _dedupe_queries(terms, limit=8)


def _term_in_hit(term: str, hit: SearchHit) -> bool:
    text = str(term).strip().casefold()
    if not text:
        return False
    haystack = " ".join([hit.source_path, hit.normalized_path, hit.summary, hit.text, " ".join(hit.tags)]).casefold()
    if text in haystack:
        return True
    if re.fullmatch(r"[\u4e00-\u9fff]{2,}", text):
        chars = [char for char in text if char not in set("的一是有在我你他她它们个几多少总共请问帮把这那和或与及为")]
        if len(chars) >= 2 and sum(1 for char in chars if char in haystack) >= min(2, len(chars)):
            return True
    return False


def _score_collected_hits(
    collector: str,
    question: str,
    analysis: dict[str, Any],
    hits: list[SearchHit],
    *,
    query: str | None = None,
) -> list[SearchHit]:
    return [_with_collector_score(hit, collector, _collector_score_hit(collector, question, analysis, hit, query=query)) for hit in hits]


def _collector_score_hit(
    collector: str,
    question: str,
    analysis: dict[str, Any],
    hit: SearchHit,
    *,
    query: str | None = None,
) -> tuple[float, str]:
    focus_terms = _focus_terms(question, analysis)
    covered_focus = [term for term in focus_terms if _term_in_hit(term, hit)]
    score = 35.0
    notes: list[str] = []
    if focus_terms:
        focus_ratio = len(covered_focus) / max(len(focus_terms), 1)
        score += min(30.0, 30.0 * focus_ratio)
        notes.append(f"focus {len(covered_focus)}/{len(focus_terms)}")
    else:
        notes.append("no focus gate")
    if query:
        query_terms = _keyword_terms(query)
        covered_query = sum(1 for term in query_terms[:8] if _term_in_hit(term, hit))
        if query_terms:
            score += min(12.0, 12.0 * covered_query / max(min(len(query_terms), 8), 1))
            notes.append(f"query {covered_query}/{min(len(query_terms), 8)}")
    if _asks_concrete_value_question(question):
        if _hit_has_concrete_value(hit):
            score += 24.0
            notes.append("contains concrete value")
        else:
            score -= 18.0
            notes.append("missing concrete value")
    if hit.evidence_type in {"runtime_code", "test", "config", "memory"}:
        score += 10.0
        notes.append("authoritative type")
    elif hit.evidence_type in {"doc", "data", "media"}:
        score += 6.0
    if collector in {"inspect_candidate_files", "read_mentioned_files", "aggregate_evidence"}:
        score += 12.0
        notes.append("deep read")
    if collector == "agent_search_queries":
        score += 18.0
        notes.append("agent requested search")
    if collector == "agent_collect_evidence":
        score += 28.0
        notes.append("agent requested full collection")
    if collector == "read_source_files":
        score += 32.0
        notes.append("agent requested source read")
    if collector == "aggregate_evidence" and analysis.get("intent") in {"count", "list", "summary"}:
        score += 22.0
        notes.append("aggregate gate")
    if collector == "source_grep":
        if covered_focus:
            score += 4.0
        else:
            score -= 24.0
            notes.append("rough grep without focus")
    if collector == "list_candidate_files" and len(hit.text.strip()) < 80:
        score -= 12.0
        notes.append("candidate only")
    if "source_newer_than_index" in hit.tags:
        score += 10.0
        notes.append("live newer source")
    return max(0.0, min(100.0, score)), "; ".join(notes[:6])


def _with_collector_score(hit: SearchHit, collector: str, scored: tuple[float, str]) -> SearchHit:
    score, notes = scored
    return SearchHit(
        chunk_id=hit.chunk_id,
        source_path=hit.source_path,
        normalized_path=hit.normalized_path,
        span=hit.span,
        text=hit.text,
        summary=hit.summary,
        tags=hit.tags,
        evidence_type=hit.evidence_type,
        score=hit.score,
        reason=hit.reason,
        collector=collector,
        collector_score=score,
        collector_notes=notes,
    )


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
    if not hits:
        if concrete_required and (available_sources or high_value_sources):
            missing_sources = high_value_sources or available_sources
            return {
                "sufficient": False,
                "should_continue": False,
                "reason": "missing_concrete_value",
                "stopped_reason": "supplement_request_repeated",
                "evidence_goal": evidence_goal,
                "stop_when": stop_when,
                "needs_cross_file_coverage": needs_cross_file,
                "available_source_count": len(available_sources),
                "selected_source_count": 0,
                "selected_sources": [],
                "missing_sources": missing_sources[:30],
                "supplement_limit": min(24, max(requested_limit, len(missing_sources) * 2, 8)),
                "concrete_value_required": True,
                "concrete_value_sources": [],
                "stop_policy": "候选证据被相关度门控过滤后仍未找到具体值；回答阶段必须说明缺少可引用的具体值证据。",
            }
        return {
            "sufficient": False,
            "should_continue": False,
            "reason": "no_evidence",
            "evidence_goal": evidence_goal,
            "stop_when": stop_when,
            "needs_cross_file_coverage": needs_cross_file,
            "available_source_count": len(available_sources),
            "selected_source_count": 0,
            "selected_sources": [],
            "missing_sources": available_sources[:20],
            "concrete_value_required": concrete_required,
            "concrete_value_sources": concrete_sources[:30],
            "stop_policy": "没有候选证据可补读，回答阶段必须说明证据不足。",
        }
    focus_quality = _focus_evidence_quality(question, analysis, hits)
    missing_high_value_sources = [
        source for source in high_value_sources if source not in set(selected_sources)
    ]
    missing_concrete_sources = [
        source for source in high_value_sources if source not in set(concrete_sources)
    ]
    if concrete_required and not concrete_sources:
        return {
            "sufficient": False,
            "should_continue": bool(missing_concrete_sources),
            "reason": "missing_concrete_value",
            "evidence_goal": evidence_goal,
            "stop_when": stop_when,
            "needs_cross_file_coverage": needs_cross_file,
            "available_source_count": len(available_sources),
            "selected_source_count": len(selected_sources),
            "selected_sources": selected_sources[:30],
            "missing_sources": missing_concrete_sources[:30],
            "supplement_limit": min(24, max(requested_limit, len(missing_concrete_sources) * 2, 8)),
            "focus_terms": focus_quality["focus_terms"],
            "covered_focus_terms": focus_quality["covered_focus_terms"],
            "concrete_value_required": True,
            "concrete_value_sources": [],
            "stop_policy": "Concrete-value questions require evidence containing an actual value, not only matching filenames, headings, or rough summaries.",
        }
    if not focus_quality["sufficient"] and missing_high_value_sources:
        return {
            "sufficient": False,
            "should_continue": True,
            "reason": focus_quality["reason"],
            "evidence_goal": evidence_goal,
            "stop_when": stop_when,
            "needs_cross_file_coverage": needs_cross_file,
            "available_source_count": len(available_sources),
            "selected_source_count": len(selected_sources),
            "selected_sources": selected_sources[:30],
            "missing_sources": missing_high_value_sources[:30],
            "supplement_limit": min(24, max(requested_limit, len(missing_high_value_sources) * 2, 8)),
            "focus_terms": focus_quality["focus_terms"],
            "covered_focus_terms": focus_quality["covered_focus_terms"],
            "concrete_value_required": concrete_required,
            "concrete_value_sources": concrete_sources[:30],
            "stop_policy": "直接问答也必须覆盖问题焦点；已有证据只含弱关键词时继续补读候选文件。",
        }
    if needs_cross_file:
        desired_sources = _desired_coverage_source_count(available_sources)
        missing_sources = [source for source in available_sources if source not in set(selected_sources)]
        sufficient = len(selected_sources) >= min(desired_sources, len(available_sources))
        return {
            "sufficient": sufficient,
            "should_continue": not sufficient and bool(missing_sources),
            "reason": "cross_file_source_coverage",
            "evidence_goal": evidence_goal,
            "stop_when": stop_when,
            "needs_cross_file_coverage": True,
            "available_source_count": len(available_sources),
            "desired_source_count": desired_sources,
            "selected_source_count": len(selected_sources),
            "selected_sources": selected_sources[:30],
            "missing_sources": missing_sources[:30],
            "supplement_limit": min(24, max(requested_limit, len(missing_sources) * 2, 8)),
            "concrete_value_required": concrete_required,
            "concrete_value_sources": concrete_sources[:30],
            "stop_policy": "综合/多文件问题必须优先覆盖候选 source，而不是凑满固定证据数。",
        }
    if _asks_comparison_question(question):
        sufficient = len(selected_sources) >= min(2, len(available_sources) or 2)
        return {
            "sufficient": sufficient,
            "should_continue": not sufficient and len(available_sources) > len(selected_sources),
            "reason": "comparison_requires_multiple_sides",
            "evidence_goal": evidence_goal,
            "stop_when": stop_when,
            "needs_cross_file_coverage": False,
            "available_source_count": len(available_sources),
            "selected_source_count": len(selected_sources),
            "selected_sources": selected_sources[:30],
            "missing_sources": [source for source in available_sources if source not in set(selected_sources)][:30],
            "supplement_limit": max(requested_limit, 8),
            "concrete_value_required": concrete_required,
            "concrete_value_sources": concrete_sources[:30],
        }
    return {
        "sufficient": True,
        "should_continue": False,
        "reason": "direct_answer_has_ranked_evidence",
        "evidence_goal": evidence_goal,
        "stop_when": stop_when,
        "needs_cross_file_coverage": False,
        "available_source_count": len(available_sources),
        "selected_source_count": len(selected_sources),
        "selected_sources": selected_sources[:30],
        "missing_sources": [],
        "focus_terms": focus_quality["focus_terms"],
        "covered_focus_terms": focus_quality["covered_focus_terms"],
        "concrete_value_required": concrete_required,
        "concrete_value_sources": concrete_sources[:30],
        "stop_policy": "简单问题只需要足够直接的证据，不按固定数量凑证据。",
    }


def _desired_coverage_source_count(available_sources: list[str]) -> int:
    count = len(available_sources)
    if count <= 12:
        return count
    return min(24, max(12, int(count * 0.75)))


def _supplement_round_limit(coverage: dict[str, Any], analysis: dict[str, Any]) -> int:
    missing_count = len(_string_list(coverage.get("missing_sources")))
    mode = str(analysis.get("coverage_mode") or "").casefold()
    intent = str(analysis.get("intent") or "").casefold()
    if missing_count >= 12 or mode == "cross_file":
        return 6
    if missing_count >= 6 or intent in {"summary", "count", "list"}:
        return 5
    if missing_count >= 2 or mode == "comparison":
        return 4
    return 3


def _agent_tool_round_limit(*, agent_tool_stage: str, coverage: dict[str, Any], analysis: dict[str, Any]) -> int:
    mode = str(analysis.get("coverage_mode") or "").casefold()
    intent = str(analysis.get("intent") or "").casefold()
    missing_count = len(_string_list(coverage.get("missing_sources")))
    if mode == "cross_file" or missing_count >= 12:
        return 6
    if intent in {"summary", "count", "list"} or missing_count >= 6:
        return 5
    if agent_tool_stage == "compose":
        return 4
    return 4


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
    if not hits:
        return 0
    if _needs_cross_file_coverage(question, analysis):
        return min(len(hits), max(12, requested_limit, len({hit.source_path for hit in hits}) * 2))
    if _asks_comparison_question(question):
        return min(len(hits), max(8, requested_limit))
    return min(len(hits), max(4, min(requested_limit, 8)))


def _run_read_only_validation(
    root: Path,
    question: str,
    analysis: dict[str, Any],
    hits: list[SearchHit],
    project_map: dict[str, Any],
    *,
    source_root: Path | None = None,
) -> dict[str, Any]:
    terms = _dedupe_queries(
        [
            str(analysis.get("subject") or ""),
            *_keyword_terms(question),
            *[Path(hit.source_path).stem for hit in hits[:3]],
        ],
        limit=8,
    )
    evidence_types = {hit.evidence_type for hit in hits}
    project_types = {
        str(item.get("evidence_type") or "")
        for item in project_map.get("evidence_types", [])
        if isinstance(item, dict)
    }
    should_run = bool(
        hits
        and (
            evidence_types.intersection({"runtime_code", "test", "config", "doc", "data"})
            or project_types.intersection({"runtime_code", "test", "config"})
            or analysis.get("intent") in {"count", "list", "summary"}
        )
    )
    if not should_run:
        return {"commands": [], "policy": "skipped: no read-only validation needed"}

    commands: list[dict[str, Any]] = []
    rg_path = shutil.which("rg")
    roots = _validation_roots(root, source_root)
    for kind, validation_root in roots:
        if rg_path:
            commands.append(_run_read_only_command(validation_root, [rg_path, "--files"], label="rg --files", root_kind=kind))
            for term in _validation_terms(terms)[:3]:
                commands.append(
                    _run_read_only_command(
                        validation_root,
                        [
                            rg_path,
                            "-n",
                            "--hidden",
                            "--glob",
                            "*.py",
                            "--glob",
                            "*.js",
                            "--glob",
                            "*.ts",
                            "--glob",
                            "*.tsx",
                            "--glob",
                            "*.md",
                            "--glob",
                            "*.json",
                            "--glob",
                            "*.txt",
                            "--glob",
                            "*.yaml",
                            "--glob",
                            "*.yml",
                            "--glob",
                            "*.toml",
                            "--glob",
                            "*.csv",
                            "--glob",
                            "*.tsv",
                            "-i",
                            "-e",
                            term,
                            ".",
                        ],
                        label=f"rg -n -e {term}",
                        root_kind=kind,
                    )
                )
        else:
            commands.append(_python_file_inventory(validation_root, root_kind=kind))
            for term in _validation_terms(terms)[:3]:
                commands.append(_python_text_search(validation_root, term, root_kind=kind))
    return {
        "commands": commands,
        "roots": [{"kind": kind, "path": str(path)} for kind, path in roots],
        "policy": "Only fixed whitelisted read-only inventory/search commands are allowed across source and normalized roots; no shell interpolation and no writes.",
    }


def _asks_comparison_question(question: str) -> bool:
    lowered = question.casefold()
    if re.search(r"\b(compare|comparison|difference|differences|diff|conflict|conflicts|disagree|disagreement|versus|vs)\b", lowered):
        return True
    return any(marker in lowered for marker in ("对比", "比较", "差异", "区别", "冲突", "矛盾", "不一致", "哪里不同", "有什么不同"))


def _diverse_comparison_hits(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    if limit <= 1:
        return hits[:limit]
    selected: list[SearchHit] = []
    seen_sources: set[str] = set()
    for hit in hits:
        if hit.source_path in seen_sources:
            continue
        selected.append(hit)
        seen_sources.add(hit.source_path)
        if len(selected) >= min(limit, 4):
            break
    selected_ids = {hit.chunk_id for hit in selected}
    for hit in hits:
        if hit.chunk_id in selected_ids:
            continue
        selected.append(hit)
        selected_ids.add(hit.chunk_id)
        if len(selected) >= limit:
            break
    return selected[:limit]


SOURCE_GREP_EXTENSIONS = {
    ".c",
    ".cc",
    ".cfg",
    ".conf",
    ".cpp",
    ".css",
    ".csv",
    ".env",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".jsx",
    ".log",
    ".lua",
    ".md",
    ".py",
    ".rs",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}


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
    if not terms:
        return [], {"count": 0, "terms": [], "policy": "skipped: no searchable terms"}
    path_filters = _source_grep_path_filters(question)
    if not _should_scan_source_grep(normalized_root, source_root, question, analysis, path_filters):
        return [], {
            "count": 0,
            "terms": terms,
            "path_filters": path_filters,
            "policy": "skipped: source is synced and question does not require live source scan",
        }
    hits: list[SearchHit] = []
    scanned_files = 0
    for path in sorted(source_root.rglob("*")):
        if len(hits) >= limit:
            break
        if not _source_grep_file_allowed(source_root, path):
            continue
        relative_path = path.relative_to(source_root).as_posix()
        if path_filters and not _source_grep_path_matches(relative_path, path_filters):
            continue
        scanned_files += 1
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        folded_lines = [line.casefold() for line in text.splitlines()]
        for line_index, folded_line in enumerate(folded_lines, start=1):
            matched_terms = [term for term in terms if term.casefold() in folded_line]
            if not matched_terms:
                continue
            lines = text.splitlines()
            start_line = max(1, line_index - 1)
            end_line = min(len(lines), line_index + 1)
            snippet = "\n".join(lines[start_line - 1 : end_line]).strip()
            evidence_type = _source_path_evidence_type(relative_path)
            live_tags = ["source_grep", "live_source", *matched_terms[:6]]
            if _source_newer_than_index(normalized_root, path, relative_path):
                live_tags.append("source_newer_than_index")
            hits.append(
                SearchHit(
                    chunk_id=_source_grep_chunk_id(relative_path, start_line, end_line, snippet),
                    source_path=relative_path,
                    normalized_path=f"source://{relative_path}",
                    span=f"L{start_line}" if start_line == end_line else f"L{start_line}-L{end_line}",
                    text=snippet,
                    summary=f"Live source match for {', '.join(matched_terms[:3])}",
                    tags=live_tags,
                    evidence_type=evidence_type,
                    score=175 + len(matched_terms) * 12,
                    reason="source_grep",
                )
            )
            if len(hits) >= limit:
                break
    return hits, {
        "count": len(hits),
        "terms": terms,
        "path_filters": path_filters,
        "scanned_files": scanned_files,
        "evidence": [_evidence_preview(hit, max_text=300) for hit in hits[:10]],
        "policy": "Read-only scan of current source_root text files; results are transient and are not written to normalized/index.sqlite.",
    }


def _source_grep_path_filters(question: str) -> list[str]:
    return _dedupe_queries(
        [item.replace("\\", "/") for item in re.findall(r"[\w./\\-]+\.[A-Za-z0-9]{1,8}", question)],
        limit=8,
    )


def _source_grep_path_matches(relative_path: str, filters: list[str]) -> bool:
    folded = relative_path.casefold()
    basename = Path(relative_path).name.casefold()
    for item in filters:
        clean = item.strip("/").casefold()
        if not clean:
            continue
        if clean == folded or clean == basename or folded.endswith("/" + clean):
            return True
    return False


def _source_grep_terms(question: str, analysis: dict[str, Any], queries: list[str]) -> list[str]:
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
    if path_filters:
        return True
    if _asks_code_snippet(question) or _asks_reference_location(question) or _asks_concrete_value_question(question):
        return True
    if str(analysis.get("coverage_mode") or "").casefold() in {"comparison"}:
        return True
    if _source_root_has_unindexed_or_newer_files(normalized_root, source_root):
        return True
    return False


def _source_root_has_unindexed_or_newer_files(normalized_root: Path, source_root: Path) -> bool:
    for path in sorted(source_root.rglob("*")):
        if not _source_grep_file_allowed(source_root, path):
            continue
        relative_path = path.relative_to(source_root).as_posix()
        if _source_newer_than_index(normalized_root, path, relative_path):
            return True
    return False


def _source_grep_file_allowed(root: Path, path: Path) -> bool:
    if not path.is_file() or _is_private_runtime_file(path):
        return False
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    if any(part.startswith(".") and part not in {".env"} for part in relative.parts):
        return False
    if path.suffix.casefold() not in SOURCE_GREP_EXTENSIONS:
        return False
    try:
        return path.stat().st_size <= 2_000_000
    except OSError:
        return False


def _source_newer_than_index(normalized_root: Path, source_path: Path, relative_path: str) -> bool:
    manifest_path = normalized_root / f"{relative_path}.manifest.json"
    if not manifest_path.exists():
        return True
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        indexed_mtime = int(manifest.get("mtime_ns") or 0)
        return source_path.stat().st_mtime_ns > indexed_mtime
    except Exception:
        return False


def _source_path_evidence_type(source_path: str) -> str:
    folded = source_path.replace("\\", "/").casefold()
    suffix = Path(folded).suffix
    if suffix in {".py", ".js", ".jsx", ".ts", ".tsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".lua"}:
        if "/test" in folded or "test_" in Path(folded).name or Path(folded).name.endswith("_test.py"):
            return "test"
        return "runtime_code"
    if suffix in {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf", ".env", ".xml"}:
        return "config"
    if suffix in {".csv", ".tsv"}:
        return "data"
    if suffix in {".md", ".txt", ".html", ".log"}:
        return "doc"
    return "generic"


def _source_grep_chunk_id(source_path: str, start_line: int, end_line: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_path}:{start_line}:{end_line}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"src_{digest}"


def _validation_roots(normalized_root: Path, source_root: Path | None) -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = []
    if source_root is not None and source_root.exists():
        roots.append(("source", source_root))
    roots.append(("normalized", normalized_root))
    deduped: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for kind, root in roots:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            deduped.append((kind, resolved))
    return deduped


def _validation_terms(terms: list[str]) -> list[str]:
    result: list[str] = []
    for term in terms:
        clean = str(term).strip()
        if len(clean) < 2:
            continue
        if looks_like_secret(clean):
            continue
        if clean not in result:
            result.append(clean)
    return result or ["."]


def _run_read_only_command(root: Path, command: list[str], *, label: str, root_kind: str) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            check=False,
        )
        stdout_lines = completed.stdout.splitlines()
        stderr_lines = completed.stderr.splitlines()
        return {
            "root_kind": root_kind,
            "label": label,
            "command": _display_command(command),
            "exit_code": completed.returncode,
            "stdout_preview": stdout_lines[:60],
            "stdout_line_count": len(stdout_lines),
            "stderr_preview": stderr_lines[:20],
            "truncated": len(stdout_lines) > 60 or len(stderr_lines) > 20,
        }
    except Exception as exc:
        return {
            "root_kind": root_kind,
            "label": label,
            "command": _display_command(command),
            "exit_code": None,
            "stdout_preview": [],
            "stdout_line_count": 0,
            "stderr_preview": [str(exc)[:300]],
            "truncated": False,
        }


def _display_command(command: list[str]) -> list[str]:
    return [Path(command[0]).name, *command[1:]]


def _python_file_inventory(root: Path, *, root_kind: str) -> dict[str, Any]:
    files = [
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not _is_private_runtime_file(path)
    ]
    return {
        "root_kind": root_kind,
        "label": "python file inventory fallback",
        "command": ["python", "list files"],
        "exit_code": 0,
        "stdout_preview": files[:60],
        "stdout_line_count": len(files),
        "stderr_preview": [],
        "truncated": len(files) > 60,
    }


def _python_text_search(root: Path, term: str, *, root_kind: str) -> dict[str, Any]:
    matches: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _is_private_runtime_file(path) or path.suffix.lower() not in {".md", ".json", ".txt"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        folded_term = term.casefold()
        for line_number, line in enumerate(text.splitlines(), start=1):
            if folded_term in line.casefold():
                matches.append(f"{path.relative_to(root).as_posix()}:{line_number}:{line[:240]}")
                if len(matches) >= 60:
                    break
        if len(matches) >= 60:
            break
    return {
        "root_kind": root_kind,
        "label": f"python text search {term}",
        "command": ["python", "search", term],
        "exit_code": 0 if matches else 1,
        "stdout_preview": matches,
        "stdout_line_count": len(matches),
        "stderr_preview": [],
        "truncated": len(matches) >= 60,
    }


def _is_private_runtime_file(path: Path) -> bool:
    parts = set(path.parts)
    return "__pycache__" in parts or path.name == INDEX_FILENAME or path.suffix.lower() in {".pyc", ".sqlite"}


def _evidence_ref(hit: SearchHit) -> dict[str, Any]:
    return {
        "source_path": hit.source_path,
        "span": hit.span,
        "evidence_type": hit.evidence_type,
        "score": hit.score,
        "summary": hit.summary,
    }


def _numeric_values_by_source(hits: list[SearchHit]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for hit in hits:
        text = " ".join([hit.summary, hit.text[:1200]])
        for match in re.finditer(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?:\s*(Nm|nm|%|ms|s|MB|GB|个|周|份|条))?", text):
            value = match.group(1)
            unit = match.group(2) or ""
            key = (hit.source_path, f"{value}{unit}")
            if key in seen:
                continue
            seen.add(key)
            result.append(
                {
                    "value": value,
                    "unit": unit,
                    "source_path": hit.source_path,
                    "evidence_type": hit.evidence_type,
                }
            )
    return result


def _inventory_scan(root: Path, terms: list[str], *, limit: int) -> list[SearchHit]:
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            ORDER BY source_path, span
            LIMIT ?
            """,
            (max(limit * 20, 200),),
        ).fetchall()
    finally:
        conn.close()
    hits: list[SearchHit] = []
    for row in rows:
        haystack = " ".join(
            [
                str(row["source_path"] or ""),
                str(row["normalized_path"] or ""),
                str(row["summary"] or ""),
                str(row["tags"] or ""),
                str(row["text"] or "")[:4000],
            ]
        )
        relevance = _fuzzy_relevance(terms, haystack)
        if relevance <= 0:
            continue
        hits.append(_row_to_search_hit(row, score=50 + relevance, reason="inventory_scan"))
    return sorted(hits, key=lambda item: item.score, reverse=True)[:limit]


def _row_to_search_hit(row: sqlite3.Row, *, score: float, reason: str) -> SearchHit:
    return SearchHit(
        chunk_id=str(row["chunk_id"]),
        source_path=str(row["source_path"]),
        normalized_path=str(row["normalized_path"]),
        span=str(row["span"] or ""),
        text=str(row["text"] or ""),
        summary=str(row["summary"] or ""),
        tags=[item for item in str(row["tags"] or "").split() if item],
        evidence_type=str(row["evidence_type"] or ""),
        score=score,
        reason=reason,
    )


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
                hit = _chunk_row_to_hit(row, score=70)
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
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    normalized_question = question.replace("\\", "/").casefold()
    explicit_paths = _source_grep_path_filters(question)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        file_rows = conn.execute(
            """
            SELECT source_path, normalized_path
            FROM files
            ORDER BY source_path
            """
        ).fetchall()
        basename_counts: dict[str, int] = {}
        for row in file_rows:
            basename = Path(str(row["source_path"] or "")).name.casefold()
            if basename:
                basename_counts[basename] = basename_counts.get(basename, 0) + 1
        mentioned_sources: list[str] = []
        for row in file_rows:
            source_path = str(row["source_path"] or "")
            normalized_path = str(row["normalized_path"] or "")
            source_folded = source_path.casefold()
            normalized_folded = normalized_path.casefold()
            basename = Path(source_path).name.casefold()
            if source_folded and source_folded in normalized_question:
                mentioned_sources.append(source_path)
            elif normalized_folded and normalized_folded in normalized_question:
                mentioned_sources.append(source_path)
            elif basename and basename_counts.get(basename, 0) == 1 and basename in normalized_question:
                mentioned_sources.append(source_path)
        mentioned_sources = _dedupe_queries([*mentioned_sources, *explicit_paths], limit=8)
        rows: list[sqlite3.Row] = []
        for source_path in mentioned_sources:
            rows.extend(
                conn.execute(
                    """
                    SELECT *
                    FROM chunks
                    WHERE source_path = ?
                    ORDER BY span
                    LIMIT ?
                    """,
                    (source_path, max(1, limit // max(len(mentioned_sources), 1))),
                ).fetchall()
            )
    finally:
        conn.close()
    source_hits = _read_mentioned_source_files(root, source_root, mentioned_sources, limit=limit) if source_root is not None else []
    hits = [_chunk_row_to_hit(row, score=145) for row in rows[:limit]]
    normalized_hits = [
        SearchHit(
            chunk_id=hit.chunk_id,
            source_path=hit.source_path,
            normalized_path=hit.normalized_path,
            span=hit.span,
            text=hit.text,
            summary=hit.summary,
            tags=hit.tags,
            evidence_type=hit.evidence_type,
            score=hit.score,
            reason="mentioned_file",
        )
        for hit in hits
    ]
    merged: dict[str, SearchHit] = {}
    for hit in [*source_hits, *normalized_hits]:
        current = merged.get(hit.chunk_id)
        if current is None or hit.score > current.score:
            merged[hit.chunk_id] = hit
    return sorted(merged.values(), key=lambda item: item.score, reverse=True)[:limit]


def _read_mentioned_source_files(
    normalized_root: Path,
    source_root: Path | None,
    mentioned_sources: list[str],
    *,
    limit: int,
) -> list[SearchHit]:
    if source_root is None or not source_root.exists() or not mentioned_sources:
        return []
    hits: list[SearchHit] = []
    for requested_path in mentioned_sources[:8]:
        source_file = _resolve_source_file(source_root, requested_path)
        if source_file is None or not _source_grep_file_allowed(source_root, source_file):
            continue
        relative_path = source_file.relative_to(source_root).as_posix()
        if not _source_newer_than_index(normalized_root, source_file, relative_path):
            continue
        try:
            text = _read_source_text(source_file)
        except OSError:
            continue
        tags = ["mentioned_file", "mentioned_source_file", "live_source", "source_newer_than_index"]
        evidence_type = _source_path_evidence_type(relative_path)
        hits.extend(
            _source_text_chunks(
                relative_path,
                text,
                evidence_type=evidence_type,
                tags=tags,
                limit=max(1, limit - len(hits)),
            )
        )
        if len(hits) >= limit:
            break
    return hits[:limit]


def _source_text_chunks(
    source_path: str,
    text: str,
    *,
    evidence_type: str,
    tags: list[str],
    limit: int,
    max_chars: int = 2400,
) -> list[SearchHit]:
    lines = text.splitlines()
    chunks: list[SearchHit] = []
    buffer: list[str] = []
    start_line = 1
    for index, line in enumerate(lines, start=1):
        if not buffer:
            start_line = index
        buffer.append(line)
        if sum(len(item) + 1 for item in buffer) >= max_chars:
            chunk_text = "\n".join(buffer).strip()
            if chunk_text:
                chunks.append(_source_text_chunk(source_path, start_line, index, chunk_text, evidence_type, tags))
            buffer = []
            if len(chunks) >= limit:
                return chunks
    if buffer and len(chunks) < limit:
        chunk_text = "\n".join(buffer).strip()
        if chunk_text:
            chunks.append(_source_text_chunk(source_path, start_line, len(lines), chunk_text, evidence_type, tags))
    return chunks


def _source_text_chunk(source_path: str, start_line: int, end_line: int, text: str, evidence_type: str, tags: list[str]) -> SearchHit:
    span = f"L{start_line}" if start_line == end_line else f"L{start_line}-L{end_line}"
    return SearchHit(
        chunk_id=_source_line_chunk_id(source_path, start_line, end_line, text),
        source_path=source_path,
        normalized_path=f"source://{source_path}",
        span=span,
        text=text,
        summary=f"Current source file content {span} from {source_path}",
        tags=tags,
        evidence_type=evidence_type,
        score=240,
        reason="mentioned_source_file",
    )


def _read_adjacent_chunks(root: Path, hits: list[SearchHit], *, limit: int, terms: list[str] | None = None) -> list[SearchHit]:
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        build_index(root)
    relevance_terms = terms or []
    seeds = sorted(
        hits,
        key=lambda item: (
            _fuzzy_relevance(relevance_terms, " ".join([item.source_path, item.summary, item.text[:1200]])),
            item.score,
        ),
        reverse=True,
    )[: max(16, min(len(hits), limit * 4))]
    by_source: dict[str, list[SearchHit]] = {}
    for hit in seeds:
        if _span_start_line(hit.span) is not None:
            by_source.setdefault(hit.source_path, []).append(hit)
    if not by_source:
        return []
    rows_by_source = _parallel_adjacent_rows(db_path, list(by_source))
    result: list[SearchHit] = []
    seen: set[str] = set()
    source_best_scores: dict[str, float] = {}
    for hit in hits:
        source_best_scores[hit.source_path] = max(source_best_scores.get(hit.source_path, 0), hit.score)
    for source_path, source_hits in by_source.items():
        rows = rows_by_source.get(source_path, [])
        if not rows:
            continue
        row_by_chunk = {str(row["chunk_id"]): index for index, row in enumerate(rows)}
        for seed in source_hits:
            row_index = row_by_chunk.get(seed.chunk_id)
            if row_index is None:
                continue
            for adjacent_index in range(row_index - 3, row_index + 5):
                if adjacent_index == row_index:
                    continue
                if adjacent_index < 0 or adjacent_index >= len(rows):
                    continue
                row = rows[adjacent_index]
                chunk_id = str(row["chunk_id"])
                if chunk_id == seed.chunk_id or chunk_id in seen:
                    continue
                seen.add(chunk_id)
                inherited_score = max(seed.score, source_best_scores.get(source_path, seed.score))
                result.append(_chunk_row_to_hit(row, score=max(inherited_score - 1, 45)))
                if len(result) >= limit:
                    return result
    return result


def _parallel_adjacent_rows(db_path: Path, source_paths: list[str]) -> dict[str, list[sqlite3.Row]]:
    if len(source_paths) <= 1:
        return {source_path: _adjacent_rows_for_source(db_path, source_path) for source_path in source_paths}
    rows_by_source: dict[str, list[sqlite3.Row]] = {}
    with ThreadPoolExecutor(max_workers=min(len(source_paths), 6)) as executor:
        futures = {executor.submit(_adjacent_rows_for_source, db_path, source_path): source_path for source_path in source_paths}
        for future in as_completed(futures):
            source_path = futures[future]
            try:
                rows_by_source[source_path] = future.result()
            except Exception:
                rows_by_source[source_path] = []
    return {source_path: rows_by_source.get(source_path, []) for source_path in source_paths}


def _adjacent_rows_for_source(db_path: Path, source_path: str) -> list[sqlite3.Row]:
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT *
            FROM chunks
            WHERE source_path = ?
            ORDER BY span
            """,
            (source_path,),
        ).fetchall()
        return sorted(rows, key=lambda row: _span_start_line(str(row["span"] or "")) or 0)
    finally:
        conn.close()


def _chunk_row_to_hit(row: sqlite3.Row, *, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=str(row["chunk_id"]),
        source_path=str(row["source_path"]),
        normalized_path=str(row["normalized_path"]),
        span=str(row["span"] or ""),
        text=str(row["text"] or ""),
        summary=str(row["summary"] or ""),
        tags=[item for item in str(row["tags"] or "").split() if item],
        evidence_type=str(row["evidence_type"] or ""),
        score=score,
        reason="adjacent_context",
    )


def _span_start_line(span: str) -> int | None:
    match = re.match(r"L(\d+)(?:-L\d+)?$", str(span or ""))
    return int(match.group(1)) if match else None


def _span_end_line(span: str) -> int | None:
    match = re.match(r"L(\d+)(?:-L(\d+))?$", str(span or ""))
    if not match:
        return None
    return int(match.group(2) or match.group(1))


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
            stop_chars = set("的一是有在我你他她它们个几多少总共请问帮把这那和或与及为")
            chars = {char for char in text if "\u4e00" <= char <= "\u9fff" and char not in stop_chars}
            if not chars:
                continue
            overlap = sum(1 for char in chars if char in folded)
            ratio = overlap / max(len(chars), 1)
            if overlap >= 2 or ratio >= 0.5:
                score += 2 * overlap + ratio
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
    tokens = [
        token
        for token in re.findall(r"[A-Za-z0-9_./:-]{2,}", question)
        if token.casefold() not in ENGLISH_QUERY_STOPWORDS
        if any(char.isalpha() for char in token) or any(char.isdigit() for char in token)
    ]
    return _dedupe_queries(tokens, limit=4)


def _keyword_queries(question: str) -> list[str]:
    useful = [term for term in _keyword_terms(question) if not term.startswith("_agent_workspace")]
    if not useful:
        return []
    compact = " ".join(useful[:8])
    return [compact] if compact and compact != question else []


def _llm_request_additional_tools(
    client: ChatClient,
    question: str,
    hits: list[SearchHit],
    *,
    analysis: dict[str, Any],
    coverage: dict[str, Any],
    read_only_checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evidence = [_evidence_preview(hit, max_text=1400) for hit in hits[:10]]
    system_prefix = _tool_scheduler_system_prompt("evidence_followup") + "\n\nLegacy notes:\n"
    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (system_prefix +
                        "你是带只读工具的文件检索 Agent。你的任务不是回答用户，而是判断当前证据是否足够。"
                        "如果证据里只出现了某个关键文件路径、符号、配置项或下一跳线索，但没有读到那个关键文件的内容，"
                        "必须请求工具继续读取。只返回严格 JSON，不要 Markdown。"
                        "可用工具以 available_tools/tool_response_format 为准，可以继续搜索、读取镜像、读取源文件或请求 web_search。"
                        "read_file_mirrors 用于按 source path 或路径后缀读取归一化 Markdown 文件镜像。"
                        "返回格式："
                        "{\"needs_tools\":true|false,\"reason\":\"...\","
                        "\"tool_requests\":[{\"tool\":\"read_file_mirrors\",\"paths\":[\"...\"],\"reason\":\"...\"}]}"
                        "The example above is not a tool limit; available_tools/tool_response_format is authoritative. "
                        "如果证据已经足够回答，返回 needs_tools=false 和空 tool_requests。"
                    )
                    + _agent_tool_protocol_text(),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "analysis": analysis,
                            "coverage": coverage,
                            "available_tools": _agent_tool_specs(),
                            "tool_response_format": _agent_tool_response_format(),
                            "local_evidence": evidence,
                            "read_only_checks": read_only_checks or {},
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=900,
            temperature=0,
        )
        parsed = _parse_json_object(response)
    except Exception as exc:
        return {
            "needs_tools": False,
            "tool_requests": [],
            "reason": "llm_tool_request_parse_failed",
            "error": str(exc)[:500],
        }
    requests = _llm_tool_requests(parsed)
    return {
        "needs_tools": bool(parsed.get("needs_tools") and requests),
        "reason": str(parsed.get("reason") or ""),
        "tool_requests": requests,
    }


def _llm_select_initial_tools(
    client: ChatClient,
    question: str,
    *,
    analysis: dict[str, Any],
    queries: list[str],
    project_map: dict[str, Any],
    conversation_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    system_prefix = _tool_scheduler_system_prompt("initial_tool_selection") + "\n\nLegacy notes:\n"
    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (system_prefix +
                        "你是文件问答 Agent 的首轮工具调度器。"
                        "任务是根据问题、分析、项目地图和候选 query，决定第一步是否需要调用工具。"
                        "如果问题需要本地知识库证据，通常调用 collect_evidence。"
                        "如果只需要追加少量检索词，调用 search_queries。"
                        "如果已经知道明确 source path 或 normalized path，调用 read_file_mirrors。"
                        "如果不需要工具，返回 needs_tools=false。"
                    )
                    + _agent_tool_protocol_text(),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "analysis": analysis,
                            "planned_queries": queries,
                            "project_map": project_map,
                            "conversation_context": conversation_context or {},
                            "available_tools": _agent_tool_specs(),
                            "tool_response_format": _agent_tool_response_format(),
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=900,
            temperature=0,
        )
        parsed = _parse_json_object(response)
    except Exception as exc:
        return {
            "needs_tools": False,
            "tool_requests": [],
            "reason": "initial_tool_selection_failed",
            "error": str(exc)[:500],
        }
    requests = _llm_tool_requests(parsed)
    return {
        "needs_tools": bool(parsed.get("needs_tools") and requests),
        "reason": str(parsed.get("reason") or ""),
        "tool_requests": requests,
    }


def _legacy_agent_tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "collect_evidence",
            "description": "Run one full local evidence collection pass: parallel FTS retrieval, read-only source scan, candidate files, inspect, and mirror reads.",
            "args_schema": {"queries": ["optional search terms for this pass"], "reason": "why a full collection pass is needed"},
            "read_only": True,
        },
        {
            "name": "search_queries",
            "description": "Run additional local SQLite/FTS searches for specific keywords, filenames, symbols, tags, or short phrases.",
            "args_schema": {"queries": ["keywords, filenames, symbols, terms, or phrases"], "reason": "why extra search is needed"},
            "read_only": True,
        },
        {
            "name": "read_file_mirrors",
            "description": "Read normalized Markdown mirrors by source path, normalized path, or path suffix.",
            "args_schema": {"paths": ["source path, normalized path, or path suffix"], "reason": "why the full mirror is needed"},
            "read_only": True,
        },
        {
            "name": "read_source_files",
            "description": "Read source_root text files by source path or filename suffix. Use when mirrors are missing/stale or the model already knows the exact source/config file to open.",
            "args_schema": {"paths": ["source path or filename suffix"], "reason": "why direct source reading is needed"},
            "read_only": True,
        },
        {
            "name": "web_search",
            "description": "Search the public web for external background, terminology, or current public information. Do not use it for private local memories, secrets, tokens, or source-only facts.",
            "args_schema": {"queries": ["public web search queries"], "reason": "why external public context is needed"},
            "read_only": True,
        },
    ]
    return [
        {
            "name": "collect_evidence",
            "description": "运行一轮完整本地证据收集：并行检索、只读源扫描、候选文件、inspect 和文件镜像读取。用于当前证据窗口太薄、需要重新组织一轮检索拓扑时。",
            "args_schema": {"queries": ["可选；用于本轮收集的检索词"], "reason": "为什么需要完整收集"},
            "read_only": True,
        },
        {
            "name": "search_queries",
            "description": "追加本地 SQLite/FTS 检索词，用于当前证据只有粗线索、缺少目标文件或缺少关键术语时继续召回。",
            "args_schema": {"queries": ["关键词、文件名、符号名、术语或短语"], "reason": "为什么需要追加检索"},
            "read_only": True,
        },
        {
            "name": "read_file_mirrors",
            "description": "按 source path、normalized path 或路径后缀读取归一化 Markdown 文件镜像。",
            "args_schema": {"paths": ["source path 或路径后缀"], "reason": "为什么需要读取完整文件镜像"},
            "read_only": True,
        },
    ]


def _legacy_agent_tool_response_format() -> dict[str, Any]:
    return {
        "needs_tools": "boolean; true when more tool calls are needed",
        "reason": "brief reason",
        "tool_requests": [
            {"tool": "collect_evidence", "queries": ["..."], "reason": "..."},
            {"tool": "search_queries", "queries": ["..."], "reason": "..."},
            {"tool": "read_file_mirrors", "paths": ["..."], "reason": "..."},
            {"tool": "read_source_files", "paths": ["..."], "reason": "..."},
            {"tool": "web_search", "queries": ["..."], "reason": "..."},
        ],
    }
    return {
        "needs_tools": "boolean；证据不足且需要继续调用工具时为 true",
        "reason": "简短说明为什么需要或不需要工具",
        "tool_requests": [
            {"tool": "collect_evidence", "queries": ["..."], "reason": "..."},
            {"tool": "search_queries", "queries": ["..."], "reason": "..."},
            {"tool": "read_file_mirrors", "paths": ["..."], "reason": "..."},
        ],
    }


def _legacy_agent_tool_protocol_text() -> str:
    return (
        "Tool protocol has highest priority: if more evidence is needed, return strict JSON only. "
        "Available tools: collect_evidence, search_queries, read_file_mirrors, read_source_files, web_search. "
        "collect_evidence uses queries; search_queries uses queries; web_search uses queries; read_file_mirrors uses paths; read_source_files uses paths. "
        "If you know a local file needs to be opened, call read_file_mirrors or read_source_files instead of saying the user should open it. "
        "If external public context is needed, call web_search instead of guessing. "
        "If older prompt text conflicts with available_tools/tool_response_format, follow available_tools/tool_response_format."
    )
    return (
        "工具协议优先级最高：如果需要继续收集证据，只返回严格 JSON，不要输出自然语言。"
        "可用工具是 collect_evidence、search_queries、read_file_mirrors、read_source_files 和 web_search。"
        "collect_evidence 参数为 queries，用于运行一轮完整本地证据收集。"
        "search_queries 参数为 queries，用于追加本地检索。"
        "read_file_mirrors 参数为 paths，用于读取完整归一化文件镜像。"
        "如果旧提示词与 available_tools/tool_response_format 冲突，以 available_tools/tool_response_format 为准。"
    )


def _execute_llm_tool_requests(
    root: Path,
    question: str,
    requests: list[dict[str, Any]],
    *,
    analysis: dict[str, Any],
    limit: int,
    source_root: Path | None = None,
    web_search_client: WebSearchClient | None = None,
) -> tuple[list[SearchHit], list[dict[str, Any]], list[WebSearchResult], dict[str, Any]]:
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
    return result.hits, result.files, result.web_results, result.summary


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
        resolve_file_mirrors=lambda paths, reason: _candidate_files_for_requested_paths(root, paths, reason=reason),
        read_source_files=lambda paths, reason: _read_source_files_tool(root, source_root, paths, reason=reason),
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
    started = time.perf_counter()
    clean_queries = _dedupe_queries([query.strip() for query in queries if query.strip()], limit=5)
    if client is None:
        return [], {
            "status": "skipped",
            "reason": "web_search_client_not_configured",
            "queries": clean_queries,
            "elapsed_ms": _elapsed_ms(started),
        }
    if not _can_web_search_question(question):
        return [], {
            "status": "blocked",
            "blocked_reason": "question_may_contain_private_or_local_data",
            "queries": clean_queries,
            "elapsed_ms": _elapsed_ms(started),
        }
    results: list[WebSearchResult] = []
    searches: list[dict[str, Any]] = []
    for query in clean_queries:
        if not _can_web_search_question(query):
            searches.append({"query": query, "status": "blocked", "blocked_reason": "query_may_contain_private_or_local_data"})
            continue
        query_started = time.perf_counter()
        try:
            query_results = client.search(query, limit=5)
        except Exception as exc:
            searches.append({"query": query, "status": "error", "error": str(exc)[:300], "elapsed_ms": _elapsed_ms(query_started)})
            continue
        results.extend(query_results)
        searches.append(
            {
                "query": query,
                "status": "ok",
                "count": len(query_results),
                "elapsed_ms": _elapsed_ms(query_started),
                "results": [_web_result_preview(item, max_text=220) for item in query_results[:3]],
            }
        )
    unique_results = _dedupe_web_results(results)
    return unique_results, {
        "status": "ok" if unique_results else "empty",
        "queries": clean_queries,
        "elapsed_ms": _elapsed_ms(started),
        "searches": searches,
        "count": len(unique_results),
        "results": [_web_result_preview(item) for item in unique_results[:5]],
    }


def _read_source_files_tool(
    normalized_root: Path,
    source_root: Path | None,
    paths: list[str],
    *,
    reason: str,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    if source_root is None or not source_root.exists():
        return [], [{"status": "skipped", "reason": "no source_root", "requested_paths": paths[:20]}]
    hits: list[SearchHit] = []
    records: list[dict[str, Any]] = []
    for requested in paths[:8]:
        clean = _clean_tool_requested_path(requested)
        if not clean:
            continue
        source_file = _resolve_source_file(source_root, clean)
        if source_file is None:
            records.append({"requested_path": clean, "status": "missing"})
            continue
        if not _source_grep_file_allowed(source_root, source_file):
            records.append({"requested_path": clean, "status": "not_allowed"})
            continue
        try:
            text = _read_source_text(source_file)
        except OSError as exc:
            records.append({"requested_path": clean, "status": "error", "error": str(exc)[:300]})
            continue
        relative_path = source_file.relative_to(source_root).as_posix()
        truncated = len(text) > 80_000
        evidence_text = text[:80_000]
        tags = ["live_source", "direct_source_read"]
        if truncated:
            tags.append("truncated")
        if _source_newer_than_index(normalized_root, source_file, relative_path):
            tags.append("source_newer_than_index")
        hit = SearchHit(
            chunk_id=f"source_file:{stable_hash(relative_path + ':' + evidence_text[:2000])}",
            source_path=relative_path,
            normalized_path=f"source://{relative_path}",
            span="source_file",
            text=evidence_text,
            summary=f"Direct source file read: {relative_path}",
            tags=tags,
            evidence_type=_source_path_evidence_type(relative_path),
            score=460,
            reason=f"llm_requested_source_file:{reason}".strip(":"),
            collector="read_source_files",
            collector_score=100,
            collector_notes="agent requested direct source file read",
        )
        hits.append(hit)
        records.append(
            {
                "requested_path": clean,
                "source_path": relative_path,
                "status": "read",
                "size": len(text),
                "truncated": truncated,
                "evidence_type": hit.evidence_type,
            }
        )
    return hits, records


def _candidate_files_for_requested_paths(root: Path, paths: list[str], *, reason: str = "") -> tuple[list[dict[str, Any]], list[str]]:
    db_path = root / INDEX_FILENAME
    if not db_path.exists():
        return [], paths
    candidates: list[dict[str, Any]] = []
    unresolved: list[str] = []
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        for requested in paths:
            clean = _clean_tool_requested_path(requested)
            if not clean:
                continue
            rows = _lookup_requested_file_rows(conn, clean)
            if not rows:
                unresolved.append(clean)
                continue
            for row in rows:
                candidates.append(
                    {
                        "source_path": row["source_path"],
                        "normalized_path": row["normalized_path"],
                        "evidence_type": row["evidence_type"] or "generic",
                        "summary": row["summary"] or "",
                        "score": 260,
                        "confidence": 100,
                        "threshold": 0,
                        "reason": f"llm requested file mirror: {reason}".strip(),
                    }
                )
    finally:
        conn.close()
    return candidates, unresolved


def _lookup_requested_file_rows(conn: sqlite3.Connection, clean_path: str) -> list[sqlite3.Row]:
    normalized = clean_path.removesuffix(".md")
    patterns = [normalized, clean_path]
    rows: list[sqlite3.Row] = []
    seen: set[str] = set()
    for value in patterns:
        query_rows = conn.execute(
            """
            SELECT source_path, normalized_path, evidence_type, summary, file_type, status
            FROM files
            WHERE source_path = ?
               OR normalized_path = ?
               OR source_path LIKE ?
               OR normalized_path LIKE ?
            LIMIT 8
            """,
            (value, value, f"%/{value}", f"%/{value}.md"),
        ).fetchall()
        for row in query_rows:
            key = str(row["source_path"])
            if key not in seen:
                seen.add(key)
                rows.append(row)
    if rows:
        return rows
    basename = Path(normalized).name
    if not basename:
        return []
    query_rows = conn.execute(
        """
        SELECT source_path, normalized_path, evidence_type, summary, file_type, status
        FROM files
        WHERE source_path LIKE ? OR normalized_path LIKE ?
        LIMIT 8
        """,
        (f"%/{basename}", f"%/{basename}.md"),
    ).fetchall()
    return list(query_rows)


def _tool_request_from_answer_text(text: str) -> dict[str, Any]:
    stripped = str(text or "").strip()
    if not (stripped.startswith("{") or stripped.startswith("```")):
        return {}
    try:
        parsed = _parse_json_object(stripped)
    except Exception:
        return {}
    requests = _llm_tool_requests(parsed)
    if not requests:
        return {}
    return {
        "needs_tools": True,
        "reason": str(parsed.get("reason") or parsed.get("message") or "compose_answer_requested_tools"),
        "tool_requests": requests,
    }


def _llm_guard_final_answer_tool_request(
    client: ChatClient,
    question: str,
    candidate_answer: str,
    hits: list[SearchHit],
    *,
    analysis: dict[str, Any] | None = None,
    coverage: dict[str, Any] | None = None,
    read_only_checks: dict[str, Any] | None = None,
    web_results: list[WebSearchResult] | None = None,
) -> dict[str, Any]:
    if not candidate_answer.strip():
        return {}
    evidence = [_evidence_preview(hit, max_text=900) for hit in hits[:8]]
    web_evidence = [_web_result_preview(item, max_text=500) for item in (web_results or [])[:5]]
    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are the final-answer protocol guard for a tool-using file QA agent. "
                        "Return strict JSON only. Your job is not to answer the user. "
                        "Inspect candidate_final_answer. If it is already a real final answer, return needs_tools=false. "
                        "If it says or implies that the agent still needs to search, open/read a local file, inspect source, or search the web before answering, "
                        "convert that missing action into tool_requests using the available tools. "
                        "Do not use regex-style keyword rules; compare the user's question, candidate answer, and evidence semantically. "
                        "Never ask the user to open a file when read_file_mirrors or read_source_files can do it. "
                        "Never guess external public facts when web_search is available. "
                    )
                    + _agent_tool_protocol_text(),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "candidate_final_answer": candidate_answer,
                            "analysis": analysis or {},
                            "coverage": coverage or {},
                            "available_tools": _agent_tool_specs(),
                            "tool_response_format": _agent_tool_response_format(),
                            "local_evidence": evidence,
                            "web_evidence": web_evidence,
                            "read_only_checks": read_only_checks or {},
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=900,
            temperature=0,
        )
        parsed = _parse_json_object(response)
    except Exception:
        return {}
    requests = _llm_tool_requests(parsed)
    if not (parsed.get("needs_tools") and requests):
        return {}
    return {
        "needs_tools": True,
        "reason": str(parsed.get("reason") or "final_answer_guard_requested_tools")[:500],
        "tool_requests": requests,
    }


def _compose_llm_answer(
    client: ChatClient,
    question: str,
    hits: list[SearchHit],
    *,
    analysis: dict[str, Any] | None = None,
    aggregation: dict[str, Any] | None = None,
    read_only_checks: dict[str, Any] | None = None,
    web_results: list[WebSearchResult] | None = None,
) -> str:
    evidence = _compose_local_evidence_payload(question, analysis or {}, hits)
    web_evidence = [_web_result_preview(item, max_text=900) for item in (web_results or [])[:5]]
    system_prefix = _compose_answer_system_prompt() + "\n\nLegacy notes:\n"
    response = client.chat(
        [
            {
                "role": "system",
                "content": (system_prefix +
                    "你是一个基于工具检索证据回答的中文 agent。优先根据 local_evidence 回答。"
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
                )
                + _agent_tool_protocol_text(),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question,
                        "analysis": analysis or {},
                        "evidence_window": {"provided": len(evidence), "available_ranked_hits": len(hits)},
                        "available_tools": _agent_tool_specs(),
                        "tool_response_format": _agent_tool_response_format(),
                        "aggregation": aggregation or {},
                        "local_evidence": evidence,
                        "read_only_checks": read_only_checks or {},
                        "web_evidence": web_evidence,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        max_tokens=2600,
        temperature=0.1,
    )
    return response.strip()


def _compose_local_evidence_payload(question: str, analysis: dict[str, Any], hits: list[SearchHit]) -> list[dict[str, Any]]:
    evidence_limit = _compose_evidence_limit(question, analysis, hits)
    selected = _prioritize_file_mirrors_for_compose(hits, limit=evidence_limit)
    payload: list[dict[str, Any]] = []
    remaining_budget = _compose_text_budget(question, analysis, selected)
    for hit in selected:
        if hit.span == "file_mirror" or hit.collector == "read_file_mirrors" or "file_mirror" in hit.tags:
            max_text = min(20000, max(8000, remaining_budget // max(1, len(selected) - len(payload))))
        else:
            max_text = min(3200, max(1400, remaining_budget // max(2, len(selected) - len(payload) + 2)))
        item = _evidence_preview(hit, max_text=max_text)
        if hit.span == "file_mirror" or hit.collector == "read_file_mirrors" or "file_mirror" in hit.tags:
            item["evidence_granularity"] = "file_mirror"
            item["instruction"] = "This is the normalized Markdown mirror of the file. Use the full text below as file-level evidence, not as a short chunk preview."
        else:
            item["evidence_granularity"] = "chunk_or_inspect"
        payload.append(item)
        remaining_budget = max(0, remaining_budget - len(str(item.get("text") or "")))
    return payload


def _prioritize_file_mirrors_for_compose(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    if limit <= 0:
        return []
    file_mirrors = [hit for hit in hits if hit.span == "file_mirror" or hit.collector == "read_file_mirrors" or "file_mirror" in hit.tags]
    others = [hit for hit in hits if hit not in file_mirrors]
    ordered: list[SearchHit] = []
    seen_sources: set[str] = set()
    for hit in file_mirrors:
        if hit.source_path in seen_sources:
            continue
        seen_sources.add(hit.source_path)
        ordered.append(hit)
        if len(ordered) >= limit:
            return ordered
    for hit in others:
        if len(ordered) >= limit:
            break
        if hit.source_path in seen_sources and len(ordered) >= max(3, limit // 2):
            continue
        ordered.append(hit)
    return ordered[:limit]


def _compose_text_budget(question: str, analysis: dict[str, Any], selected: list[SearchHit]) -> int:
    mirror_count = sum(1 for hit in selected if hit.span == "file_mirror" or hit.collector == "read_file_mirrors" or "file_mirror" in hit.tags)
    if _needs_cross_file_coverage(question, analysis) or str(analysis.get("intent") or "").casefold() in {"summary", "count", "list"}:
        return min(120000, max(50000, mirror_count * 14000))
    if _asks_comparison_question(question):
        return min(90000, max(42000, mirror_count * 16000))
    if _asks_concrete_value_question(question):
        return min(70000, max(30000, mirror_count * 12000))
    return min(65000, max(28000, mirror_count * 12000))


def _compose_evidence_limit(question: str, analysis: dict[str, Any], hits: list[SearchHit]) -> int:
    if not hits:
        return 0
    source_count = len({hit.source_path for hit in hits if hit.source_path})
    if _needs_cross_file_coverage(question, analysis):
        return min(len(hits), max(16, source_count * 2))
    if _asks_comparison_question(question):
        return min(len(hits), max(12, source_count * 3))
    if str(analysis.get("intent") or "").casefold() in {"summary", "count", "list"}:
        return min(len(hits), max(14, source_count * 2))
    if _asks_concrete_value_question(question):
        return min(len(hits), 12)
    return min(len(hits), 10)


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
    reasoning_question = question
    if display_question:
        question = display_question
    if aggregation and analysis and analysis.get("intent") == "count":
        table_answer = _fallback_direct_answer(reasoning_question, hits)
        if table_answer and _looks_like_table_aggregate_question(reasoning_question):
            return _compose_direct_table_fallback(
                question,
                table_answer,
                hits,
                queries,
                read_only_checks=read_only_checks,
                llm_error=llm_error,
            )
        return _compose_count_fallback(
            reasoning_question,
            hits,
            queries,
            analysis,
            aggregation,
            read_only_checks=read_only_checks,
            llm_error=llm_error,
        )
    if aggregation and aggregation.get("mode") == "line_range":
        return _compose_line_range_fallback(question, hits, aggregation, llm_error=llm_error)
    if aggregation and analysis and analysis.get("intent") == "list" and aggregation.get("mode") == "file_inventory":
        return _compose_file_inventory_fallback(question, hits, aggregation, llm_error=llm_error)
    if aggregation and analysis and analysis.get("intent") == "list" and aggregation.get("mode") == "symbol_inventory":
        return _compose_symbol_inventory_fallback(question, hits, aggregation, llm_error=llm_error)
    lines = [
        f"我按多轮工具调用检索了这个问题：{question}",
        "",
        f"检索轮次：{len(queries)}；命中证据：{len(hits)} 条。",
        "",
        "回答 LLM 当前不可用，所以我先给出可引用的证据摘要："
        if llm_error
        else "当前未启用回答 LLM，所以我先给出可引用的证据摘要：",
        "",
    ]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if hits:
        top_snippet = (
            _fallback_reference_location(reasoning_question, hits)
            or _fallback_symbol_location(reasoning_question, project_map or {}, hits)
            or _fallback_code_snippet(reasoning_question, hits)
            or _fallback_config_answer(reasoning_question, hits)
            or _fallback_direct_answer(reasoning_question, hits)
            or _fallback_comparison_answer(reasoning_question, hits)
            or _fallback_hit_location(reasoning_question, hits)
            or " ".join(hits[0].text.split())[:420]
        )
        lines.extend(
            [
                f"根据最相关证据，{top_snippet}",
                "",
                "可引用证据：",
            ]
        )
    for index, hit in enumerate(hits[:6], start=1):
        snippet = " ".join(hit.text.split())[:360]
        lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    if web_results:
        lines.extend(["", "WebSearch 补充资料（未写入本地镜像库）："])
        for index, item in enumerate(web_results[:3], start=1):
            lines.append(f"{index}. {item.title} - {item.url}")
    if read_only_checks and read_only_checks.get("commands"):
        commands = read_only_checks.get("commands") or []
        successful = sum(1 for item in commands if item.get("exit_code") == 0)
        lines.extend(["", f"只读验证：执行 {len(commands)} 个安全只读检查，{successful} 个返回命中或目录结果。"])
    lines.append("")
    lines.append("启用 LLM 后，最后一轮 `compose_answer` 会把这些证据组织成自然语言答案。")
    return "\n".join(lines)


def _fallback_direct_answer(question: str, hits: list[SearchHit]) -> str:
    ordered_hits = [
        hit
        for _index, hit in sorted(
            enumerate(hits[:12]),
            key=lambda item: (0 if _path_mentioned(question, item[1].source_path) else 1, item[0]),
        )
    ]
    for hit in ordered_hits:
        table_answer = _extract_markdown_table_answer(question, hit.text)
        if table_answer:
            return f"{table_answer}（证据：{hit.source_path} {hit.span}）"
    return ""


def _fallback_comparison_answer(question: str, hits: list[SearchHit]) -> str:
    if not _asks_comparison_question(question):
        return ""
    by_source: dict[str, SearchHit] = {}
    for hit in hits[:10]:
        if hit.source_path not in by_source:
            by_source[hit.source_path] = hit
        if len(by_source) >= 4:
            break
    if len(by_source) < 2:
        return ""
    lines = ["Comparison evidence:"]
    for source_path, hit in by_source.items():
        snippet = " ".join(hit.text.split())[:260]
        lines.append(f"- `{source_path}` {hit.span}: {snippet}")
    return "\n".join(lines)


def _compose_direct_table_fallback(
    question: str,
    table_answer: str,
    hits: list[SearchHit],
    queries: list[str],
    *,
    read_only_checks: dict[str, Any] | None = None,
    llm_error: str | None = None,
) -> str:
    lines = [
        f"我按多轮工具调用检索了这个问题：{question}",
        "",
        str(table_answer),
        "",
        f"检索轮次：{len(queries)}；命中证据：{len(hits)} 条。",
        "",
        "可引用证据：",
    ]
    for index, hit in enumerate(hits[:6], start=1):
        snippet = " ".join(hit.text.split())[:360]
        lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    if llm_error:
        lines.extend(["", f"LLM 错误：{llm_error[:300]}"])
    if read_only_checks and read_only_checks.get("commands"):
        commands = read_only_checks.get("commands") or []
        successful = sum(1 for item in commands if item.get("exit_code") == 0)
        lines.extend(["", f"只读验证：执行 {len(commands)} 个安全只读检查，{successful} 个返回命中或目录结果。"])
    return "\n".join(lines)


def _fallback_code_snippet(question: str, hits: list[SearchHit]) -> str:
    if not _asks_code_snippet(question):
        return ""
    for hit in hits[:8]:
        if hit.evidence_type not in {"runtime_code", "test", "config"}:
            continue
        text = hit.text.strip()
        if not text:
            continue
        language = _code_fence_language(hit.source_path)
        return f"代码片段（证据：{hit.source_path} {hit.span}）：\n```{language}\n{_trim_code_snippet(text)}\n```"
    return ""


def _asks_code_snippet(question: str) -> bool:
    lowered = question.casefold()
    if re.search(r"\b(implementation|implement|source|snippet|code|function|class|method)\b", lowered):
        return True
    return any(marker in lowered for marker in ("实现", "源码", "代码", "函数", "方法", "类", "片段", "给我看"))


def _code_fence_language(source_path: str) -> str:
    suffix = Path(source_path).suffix.casefold().lstrip(".")
    return {
        "py": "python",
        "js": "javascript",
        "jsx": "jsx",
        "ts": "typescript",
        "tsx": "tsx",
        "json": "json",
        "yaml": "yaml",
        "yml": "yaml",
        "toml": "toml",
        "md": "markdown",
        "html": "html",
        "css": "css",
    }.get(suffix, suffix or "text")


def _trim_code_snippet(text: str, *, max_lines: int = 24, max_chars: int = 2200) -> str:
    lines = text.splitlines()
    if len(lines) > max_lines:
        text = "\n".join(lines[:max_lines]) + "\n..."
    if len(text) > max_chars:
        text = text[: max_chars - 4].rstrip() + "\n..."
    return text


def _fallback_reference_location(question: str, hits: list[SearchHit]) -> str:
    if not _asks_reference_location(question):
        return ""
    references: list[str] = []
    for hit in hits[:8]:
        for line_number, line in _reference_lines(question, hit):
            references.append(f"`{hit.source_path}` L{line_number}: `{line.strip()}`")
            if len(references) >= 4:
                break
        if len(references) >= 4:
            break
    if not references:
        return ""
    return "调用/引用位置：\n" + "\n".join(f"- {item}" for item in references)


def _fallback_symbol_location(question: str, project_map: dict[str, Any], hits: list[SearchHit]) -> str:
    if not _asks_definition_location(question):
        return ""
    terms = {term.casefold() for term in _keyword_terms(question)}
    hit_sources = {hit.source_path for hit in hits[:8]}
    for item in project_map.get("relevant_symbols", []):
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol") or "")
        source_path = str(item.get("source_path") or "")
        line = int(item.get("line") or 0)
        if not symbol or not source_path or line <= 0:
            continue
        if symbol.casefold() not in terms and not any(term and term in symbol.casefold() for term in terms):
            continue
        if hit_sources and source_path not in hit_sources:
            continue
        return f"`{symbol}` 定义在 `{source_path}` L{line}（证据：symbol index + cited chunk）"
    return ""


def _fallback_config_answer(question: str, hits: list[SearchHit]) -> str:
    terms = {term.casefold() for term in _keyword_terms(question)}
    for hit in hits[:4]:
        if hit.evidence_type != "config":
            continue
        for key, value in _config_key_values(hit.text):
            key_folded = key.casefold()
            if _is_manifest_like_hit(hit) and key_folded in {"source_path", "normalized_path", "attributes_path", "manifest_path"}:
                continue
            if key_folded in terms or any(term and term in key_folded for term in terms):
                return f"`{key}` = `{value}`（证据：{hit.source_path} {hit.span}）"
    return ""


def _asks_definition_location(question: str) -> bool:
    lowered = question.casefold()
    if _asks_reference_location(question):
        return False
    return any(marker in lowered for marker in ("defined", "definition", "定义", "在哪里定义", "在哪定义"))


def _asks_reference_location(question: str) -> bool:
    lowered = question.casefold()
    return any(
        marker in lowered
        for marker in (
            "called",
            "call site",
            "callsite",
            "referenced",
            "reference",
            "references",
            "used",
            "usage",
            "调用",
            "被调",
            "引用",
            "使用",
            "用到",
        )
    )


def _hit_has_reference_line(question: str, hit: SearchHit) -> bool:
    return bool(_reference_lines(question, hit))


def _reference_lines(question: str, hit: SearchHit) -> list[tuple[int, str]]:
    names = _reference_terms(question)
    if not names:
        return []
    start_line = _span_start_line(hit.span) or 1
    wants_call = any(marker in question.casefold() for marker in ("called", "call site", "callsite", "调用", "被调"))
    matches: list[tuple[int, str]] = []
    for offset, line in enumerate(hit.text.splitlines()):
        folded = line.casefold()
        if not any(re.search(rf"\b{re.escape(name.casefold())}\b", folded) for name in names):
            continue
        if _is_definition_line(line, names):
            continue
        if wants_call and _is_import_only_line(line):
            continue
        if wants_call and not any(f"{name}(" in line for name in names):
            continue
        matches.append((start_line + offset, line))
    return matches


def _reference_terms(question: str) -> list[str]:
    terms = []
    for term in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", question):
        lowered = term.casefold()
        if lowered in ENGLISH_QUERY_STOPWORDS or lowered in {
            "called",
            "call",
            "site",
            "referenced",
            "reference",
            "references",
            "used",
            "usage",
            "where",
            "exactly",
        }:
            continue
        terms.append(term)
    return _dedupe_queries(terms, limit=6)


def _is_definition_line(line: str, names: list[str]) -> bool:
    stripped = line.strip()
    return any(
        re.match(rf"(async\s+def|def|class|function|const|let|var)\s+{re.escape(name)}\b", stripped)
        for name in names
    )


def _is_import_only_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(("import ", "from ")) and "(" not in stripped


def _fallback_hit_location(question: str, hits: list[SearchHit]) -> str:
    if not _asks_location(question):
        return ""
    for hit in hits[:8]:
        if _is_manifest_like_hit(hit):
            continue
        return f"最相关证据在 `{hit.source_path}` {hit.span} [{hit.evidence_type}]"
    return ""


def _asks_location(question: str) -> bool:
    lowered = question.casefold()
    if re.search(r"\b(file|line|path|location)\b", lowered):
        return True
    return any(
        marker in lowered
        for marker in (
            "where",
            "defined",
            "definition",
            "exactly",
            "在哪",
            "哪里",
            "定义",
            "第几行",
            "位置",
            "路径",
            "哪个文件",
        )
    )


def _is_manifest_like_hit(hit: SearchHit) -> bool:
    source = hit.source_path.replace("\\", "/").casefold()
    normalized = hit.normalized_path.replace("\\", "/").casefold()
    return (
        source.endswith(".manifest.json")
        or normalized.endswith(".manifest.json")
        or "/attributes/" in normalized
        or source.endswith(".attributes.json")
    )


def _config_key_values(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    stripped_text = text.strip()
    pairs.extend(_flatten_config_values(_parse_config_value_object(stripped_text)))
    for line in text.splitlines():
        stripped = line.strip().strip(",")
        match = re.match(r'^"?([A-Za-z0-9_.-]+)"?\s*[:=]\s*"?([^"#,]+?)"?\s*$', stripped)
        if match:
            pairs.append((match.group(1), match.group(2).strip()))
    deduped: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for key, value in pairs:
        marker = (key, value)
        if marker not in seen:
            seen.add(marker)
            deduped.append(marker)
    return deduped


def _parse_config_value_object(text: str) -> Any:
    if not text:
        return None
    parsers = []
    if text.startswith("{") and text.endswith("}"):
        parsers.append(lambda value: json.loads(value))
    if re.search(r"^\s*\[[A-Za-z0-9_.-]+\]\s*$", text, re.MULTILINE):
        parsers.append(lambda value: tomllib.loads(value))
    if re.search(r"^\s*[A-Za-z0-9_.-]+\s*:", text, re.MULTILINE):
        def parse_yaml(value: str) -> Any:
            import yaml

            return yaml.safe_load(value)

        parsers.append(parse_yaml)
    if re.search(r"^\s*\[[A-Za-z0-9_.-]+\]\s*$", text, re.MULTILINE):
        def parse_ini(value: str) -> Any:
            parser = configparser.ConfigParser()
            parser.read_string(value)
            return {section: dict(parser.items(section)) for section in parser.sections()}

        parsers.append(parse_ini)
    for parser in parsers:
        try:
            data = parser(text)
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def _flatten_config_values(value: Any, prefix: str = "") -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            path = f"{prefix}.{key_text}" if prefix else key_text
            if isinstance(child, (dict, list)):
                pairs.extend(_flatten_config_values(child, path))
            else:
                pairs.append((path, "" if child is None else str(child)))
    elif isinstance(value, list):
        for index, child in enumerate(value[:20]):
            path = f"{prefix}[{index}]" if prefix else f"[{index}]"
            if isinstance(child, (dict, list)):
                pairs.extend(_flatten_config_values(child, path))
            else:
                pairs.append((path, "" if child is None else str(child)))
    return pairs


def _extract_markdown_table_answer(question: str, text: str) -> str:
    query_terms = [
        term
        for term in _keyword_terms(question)
        if "." not in term
        and "/" not in term
        and term not in {"metric", "name", "item", "frequency", "value", "count"}
    ]
    if not query_terms:
        return ""
    question_folded = question.casefold()
    for headers, rows in _markdown_tables(text):
        aggregate_answer = _extract_markdown_table_aggregate_answer(question, headers, rows)
        if aggregate_answer:
            return aggregate_answer
        target_indexes = [
            index
            for index, header in enumerate(headers)
            if header and header.casefold() in question_folded and header.casefold() not in {"name", "item", "metric", "value"}
        ]
        row_terms = [term for term in query_terms if term.casefold() not in {header.casefold() for header in headers}]
        best_row: tuple[int, list[str]] | None = None
        for row in rows:
            row_text = " ".join(row).casefold()
            score = sum(1 for term in row_terms if term.casefold() in row_text)
            if score > 0 and (best_row is None or score > best_row[0]):
                best_row = (score, row)
        if best_row and target_indexes:
            row = best_row[1]
            for index in target_indexes:
                if index < len(row) and row[index]:
                    return f"{headers[index]} = {row[index]}"
    best: tuple[int, list[str]] | None = None
    for row in _markdown_table_rows(text):
        row_text = " ".join(row).casefold()
        score = sum(1 for term in query_terms if term.casefold() in row_text)
        if score > 0 and (best is None or score > best[0]):
            best = (score, row)
    if best is None:
        return ""
    row = [cell for cell in best[1] if cell]
    if len(row) < 2:
        return ""
    return f"{row[0]} = {row[-1]}"


def _looks_like_table_aggregate_question(question: str) -> bool:
    lowered = question.casefold()
    return _table_aggregate_mode(lowered) != ""


def _table_aggregate_mode(question: str) -> str:
    lowered = question.casefold()
    if any(marker in lowered for marker in ("highest", "largest", "maximum", "max", "最多", "最大", "最高")):
        return "max"
    if any(marker in lowered for marker in ("lowest", "smallest", "minimum", "min", "最少", "最小", "最低")):
        return "min"
    if any(marker in lowered for marker in ("average", "mean", "avg", "平均", "均值")):
        return "average"
    if any(marker in lowered for marker in ("sum", "total", "combined", "总和", "合计", "总计", "加起来")):
        return "sum"
    if any(marker in lowered for marker in ("how many", "count", "多少", "几个", "几条")):
        return "row_count"
    return ""


def _extract_markdown_table_aggregate_answer(question: str, headers: list[str], rows: list[list[str]]) -> str:
    mode = _table_aggregate_mode(question)
    if not mode:
        return ""
    if mode == "row_count":
        return _extract_markdown_table_row_count_answer(question, headers, rows)
    question_folded = question.casefold()
    target_indexes = [
        index
        for index, header in enumerate(headers)
        if header and header.casefold() in question_folded and _column_has_numeric_values(rows, index)
    ]
    if not target_indexes:
        target_indexes = [
            index
            for index, _header in enumerate(headers)
            if _column_has_numeric_values(rows, index)
        ][:1]
        if not target_indexes:
            return ""
    row_terms = _table_row_filter_terms(question, headers)
    for index in target_indexes:
        values: list[tuple[float, list[str]]] = []
        for row in rows:
            row_text = " ".join(row).casefold()
            if row_terms and not all(term.casefold() in row_text for term in row_terms):
                continue
            if index < len(row):
                number = _parse_table_number(row[index])
                if number is not None:
                    values.append((number, row))
        if not values:
            continue
        if mode == "sum":
            total = sum(value for value, _row in values)
            return f"{headers[index]} total = {_format_table_number(total)}"
        if mode == "average":
            average = sum(value for value, _row in values) / len(values)
            return f"{headers[index]} average = {_format_table_number(average)}"
        selected_value, selected_row = (max if mode == "max" else min)(values, key=lambda item: item[0])
        label = "highest" if mode == "max" else "lowest"
        label_parts = _table_row_label_parts(question, headers, selected_row, numeric_index=index)
        prefix = "; ".join(label_parts)
        value_part = f"{headers[index]} = {_format_table_number(selected_value)}"
        return f"{prefix}; {value_part}" if prefix else f"{headers[index]} {label} = {_format_table_number(selected_value)}"
    return ""


def _extract_markdown_table_row_count_answer(question: str, headers: list[str], rows: list[list[str]]) -> str:
    row_terms = _table_row_filter_terms(question, headers)
    matched_rows = []
    for row in rows:
        row_text = " ".join(row).casefold()
        if row_terms and not all(term.casefold() in row_text for term in row_terms):
            continue
        matched_rows.append(row)
    if row_terms and not matched_rows:
        return ""
    label = "matching rows" if row_terms else "rows"
    return f"{label} = {len(matched_rows)}"


def _table_row_filter_terms(question: str, headers: list[str]) -> list[str]:
    header_terms = {header.casefold() for header in headers}
    ignored = {
        "count",
        "how",
        "many",
        "row",
        "rows",
        "record",
        "records",
        "entry",
        "entries",
        "sum",
        "total",
        "combined",
        "highest",
        "largest",
        "maximum",
        "max",
        "lowest",
        "smallest",
        "minimum",
        "min",
        "average",
        "mean",
        "avg",
        "column",
        "table",
        "list",
        "has",
        "have",
        "had",
        "does",
        "with",
        "where",
        "which",
        "what",
        "this",
        "that",
        "these",
        "those",
    }
    terms: list[str] = []
    for term in _keyword_terms(question):
        folded = term.casefold()
        if "." in folded or "/" in folded or folded in ignored:
            continue
        if _matches_table_header_term(folded, header_terms):
            continue
        terms.append(term)
    return _dedupe_queries(terms, limit=6)


def _matches_table_header_term(term: str, header_terms: set[str]) -> bool:
    if term in header_terms:
        return True
    candidates = {term}
    if term.endswith("ies") and len(term) > 3:
        candidates.add(term[:-3] + "y")
    if term.endswith("es") and len(term) > 2:
        candidates.add(term[:-2])
    if term.endswith("s") and len(term) > 1:
        candidates.add(term[:-1])
    return bool(candidates.intersection(header_terms))


def _table_row_label_parts(question: str, headers: list[str], row: list[str], *, numeric_index: int) -> list[str]:
    question_folded = question.casefold()
    explicit_indexes = [
        index
        for index, header in enumerate(headers)
        if index != numeric_index and header and header.casefold() in question_folded
    ]
    if not explicit_indexes:
        explicit_indexes = [
            index
            for index, _header in enumerate(headers)
            if index != numeric_index and index < len(row) and _parse_table_number(row[index]) is None
        ][:1]
    parts: list[str] = []
    for index in explicit_indexes:
        if index < len(row) and row[index]:
            parts.append(f"{headers[index]} = {row[index]}")
    return parts


def _column_has_numeric_values(rows: list[list[str]], index: int) -> bool:
    return any(index < len(row) and _parse_table_number(row[index]) is not None for row in rows)


def _parse_table_number(value: str) -> float | None:
    text = str(value or "").strip().replace(",", "")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _format_table_number(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = text.splitlines()
    index = 0
    while index + 1 < len(lines):
        header_line = lines[index].strip()
        separator_line = lines[index + 1].strip()
        if not (
            header_line.startswith("|")
            and header_line.endswith("|")
            and separator_line.startswith("|")
            and re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", separator_line)
        ):
            index += 1
            continue
        headers = [cell.strip() for cell in header_line.strip("|").split("|")]
        rows: list[list[str]] = []
        index += 2
        while index < len(lines):
            line = lines[index].strip()
            if not (line.startswith("|") and line.endswith("|")):
                break
            row = [cell.strip() for cell in line.strip("|").split("|")]
            if row and any(cell for cell in row):
                rows.append(row)
            index += 1
        if headers and rows:
            tables.append((headers, rows))
    return tables


def _markdown_table_rows(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not cells or all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
            continue
        next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if next_line.startswith("|") and re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", next_line):
            continue
        rows.append(cells)
    return rows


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
    count = int(aggregation.get("count") or 0)
    subject = str(aggregation.get("subject") or analysis.get("subject") or "相关对象")
    unit = str(aggregation.get("unit") or analysis.get("unit") or "")
    unit_text = unit if unit and len(unit) <= 3 else "个"
    method = str(aggregation.get("method") or "按 `source_path` 去重计数")
    lines = [
        f"我按多轮工具调用检索了这个问题：{question}",
        "",
        f"结论：当前索引里能确认 {count} {unit_text}{subject}相关证据。",
        "",
        f"检索轮次：{len(queries)}；聚合方式：{method}；命中证据：{len(hits)} 条。",
        "",
    ]
    items = aggregation.get("items") or []
    if items:
        lines.append("计数明细：")
        for index, item in enumerate(items[:12], start=1):
            label = item.get("label") or f"#{index}"
            source_path = item.get("source_path") or ""
            line = item.get("line") or ""
            text = str(item.get("text") or "").strip()
            location = f"`{source_path}`"
            if line:
                location += f" L{line}"
            lines.append(f"{index}. {label} - {location}：{text[:180]}")
        lines.append("")
    if llm_error:
        lines.extend([f"回答 LLM 当前不可用或调用失败：{llm_error[:300]}", ""])
    if hits:
        lines.append("可引用证据：")
        for index, hit in enumerate(hits[:8], start=1):
            snippet = " ".join(hit.text.split())[:260]
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    else:
        lines.append("我没有找到足够证据，不能把推断当作事实。请确认文件已上传、同步并完成索引。")
    if read_only_checks and read_only_checks.get("commands"):
        commands = read_only_checks.get("commands") or []
        successful = sum(1 for item in commands if item.get("exit_code") == 0)
        lines.extend(["", f"只读验证：执行 {len(commands)} 个安全只读检查，{successful} 个返回命中或目录结果。"])
    return "\n".join(lines)


def _compose_line_range_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    ranges = aggregation.get("ranges") or []
    source_path = aggregation.get("source_path") or aggregation.get("requested_path") or ""
    lines = [f"我按行号读取了这个问题：{question}", ""]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if not ranges:
        lines.append(f"没有找到 `{source_path}` 的指定行段。")
        return "\n".join(lines)
    for item in ranges[:6]:
        language = _code_fence_language(str(item.get("source_path") or source_path))
        lines.extend(
            [
                f"`{item.get('source_path')}` {item.get('span')} [{item.get('evidence_type')}]：",
                f"```{language}",
                str(item.get("text") or ""),
                "```",
                "",
            ]
        )
    if hits:
        lines.append("可引用证据：")
        for index, hit in enumerate(hits[:6], start=1):
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]")
    return "\n".join(lines).rstrip()


def _compose_file_inventory_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    files = aggregation.get("files") or []
    lines = [
        f"我按文件清单工具检索了这个问题：{question}",
        "",
        f"匹配范围：`{aggregation.get('filter') or 'all_files'}`；共找到 {aggregation.get('count', len(files))} 个文件。",
        "",
    ]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if files:
        lines.append("文件清单：")
        for index, item in enumerate(files[:20], start=1):
            lines.append(f"{index}. `{item.get('source_path')}` {item.get('span') or ''} [{item.get('evidence_type') or ''}]")
    else:
        lines.append("没有找到匹配的文件。")
    if hits:
        lines.extend(["", "可引用证据："])
        allowed_sources = {str(item.get("source_path") or "") for item in files if isinstance(item, dict)}
        relevant_hits = [hit for hit in hits if not allowed_sources or hit.source_path in allowed_sources]
        for index, hit in enumerate(relevant_hits[:6], start=1):
            snippet = " ".join(hit.text.split())[:240]
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    return "\n".join(lines)


def _compose_symbol_inventory_fallback(
    question: str,
    hits: list[SearchHit],
    aggregation: dict[str, Any],
    *,
    llm_error: str | None = None,
) -> str:
    symbols = aggregation.get("symbols") or []
    lines = [
        f"我按符号清单工具检索了这个问题：{question}",
        "",
        f"匹配范围：`{aggregation.get('filter') or 'all_symbols'}`；共找到 {aggregation.get('count', len(symbols))} 个符号。",
        "",
    ]
    if llm_error:
        lines.extend([f"LLM 错误：{llm_error[:300]}", ""])
    if symbols:
        lines.append("符号清单：")
        for index, item in enumerate(symbols[:30], start=1):
            line = int(item.get("line") or 0)
            location = f"L{line}" if line > 0 else "L?"
            lines.append(f"{index}. `{item.get('symbol')}` ({item.get('kind')}) - `{item.get('source_path')}` {location}")
    else:
        lines.append("没有找到匹配的符号。")
    if hits:
        lines.extend(["", "可引用证据："])
        allowed_sources = {str(item.get("source_path") or "") for item in symbols if isinstance(item, dict)}
        relevant_hits = [hit for hit in hits if not allowed_sources or hit.source_path in allowed_sources]
        for index, hit in enumerate(relevant_hits[:6], start=1):
            snippet = " ".join(hit.text.split())[:240]
            lines.append(f"{index}. `{hit.source_path}` {hit.span} [{hit.evidence_type}]：{snippet}")
    return "\n".join(lines)


def _citations(hits: list[SearchHit]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for hit in hits:
        key = (hit.source_path, hit.span)
        if key in seen:
            continue
        seen.add(key)
        result.append(asdict(hit.citation()))
    return result


def _hits_result(hits: list[SearchHit]) -> dict[str, Any]:
    return {
        "count": len(hits),
        "hits": [
            {
                "chunk_id": hit.chunk_id,
                "source_path": hit.source_path,
                "span": hit.span,
                "evidence_type": hit.evidence_type,
                "score": hit.score,
                "summary": hit.summary,
            }
            for hit in hits[:5]
        ],
    }


def _evidence_preview(hit: SearchHit, *, max_text: int = 700) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "source_path": hit.source_path,
        "normalized_path": hit.normalized_path,
        "span": hit.span,
        "evidence_type": hit.evidence_type,
        "score": hit.score,
        "summary": hit.summary,
        "text": hit.text[:max_text],
        "tags": hit.tags,
        "collector": hit.collector,
        "collector_score": hit.collector_score,
        "collector_notes": hit.collector_notes,
    }


def _web_result_preview(item: WebSearchResult, *, max_text: int = 500) -> dict[str, Any]:
    return {
        "title": item.title,
        "url": item.url,
        "snippet": item.snippet[:max_text],
    }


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


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise TypeError("chat router must return a JSON object")
    return parsed

