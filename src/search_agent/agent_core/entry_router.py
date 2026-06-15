from __future__ import annotations

from typing import Any
import json

from ..agent_protocol import ENTRY_TOOL_NAMES, entry_plan_from_tool_response, entry_tool_specs, parse_json_object
from ..llm import ChatClient


def route_entry_with_llm(
    client: ChatClient | None,
    message: str,
    *,
    conversation_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if client is None:
        return {}
    try:
        response = client.chat(
            [
                {"role": "system", "content": entry_router_system_prompt()},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "current_message": message,
                            "context": planning_context(conversation_context),
                            "available_tools": entry_tool_specs(),
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=600,
            temperature=0,
        )
        parsed = parse_json_object(response)
    except Exception:
        return {}
    planned = entry_plan_from_tool_response(parsed, message=message)
    if planned:
        return planned
    if parsed.get("action") in set(ENTRY_TOOL_NAMES):
        return parsed
    return {}


def entry_router_system_prompt() -> str:
    return (
        "Route the user message to one high-level entry decision. Return strict JSON only. "
        "Preferred schema: {\"needs_tools\":false,\"reason\":\"direct chat\"} for direct natural-language chat, "
        "or {\"needs_tools\":true,\"tool_requests\":[{\"tool\":\"local_answer_request|store_request\",\"arguments\":{...},\"reason\":\"...\"}]}. "
        "Legacy schema is still accepted: {\"action\":\"conversation|answer|search|send_file|save_memory|save_file|save_secret|save_knowledge\", \"args\":{...}}. "
        "Use no tool for greetings, capability questions, casual chat, general knowledge questions, advice, reasoning, and non-knowledge-base discussion that does not need local files. "
        "Use local_answer_request when the user asks about local files, uploaded attachments, project/codebase contents, saved memories, evidence, citations, file lookup, file sending, or local search/summarize/analyze tasks. "
        "Use store_request when the user asks to persist durable preferences, facts, decisions, notes, files, API keys, tokens, passwords, sk-* values, credentials, retrieval synonyms, aliases, or query expansion rules. "
        "For store_request, include kind/type when obvious: secret, memory, file, or knowledge. "
        "For local_answer_request, include mode when obvious: answer, search, or send_file. "
        "The current message is the final instruction. Context is only reference for follow-ups, pronouns, and omitted subjects; "
        "never let context override or replace the current message."
    )


def planning_context(context: dict[str, Any] | None) -> dict[str, Any]:
    if not context:
        return {}
    return {
        "last_user": str(context.get("last_user") or "")[:500],
        "last_answer": str(context.get("last_answer") or "")[:1600],
        "messages": [
            {
                "role": str(item.get("role") or "")[:20],
                "content": str(item.get("content") or "")[:1200],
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
        "referenced_files": [
            {
                "source_path": str(item.get("source_path") or "")[:300],
                "span": str(item.get("span") or "")[:120],
                "summary": str(item.get("summary") or "")[:180],
            }
            for item in (context.get("referenced_files") or [])[:8]
            if isinstance(item, dict)
        ],
    }
