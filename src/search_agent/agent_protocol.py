from __future__ import annotations

from enum import StrEnum
from typing import Any
import json
import re


AGENT_TOOL_NAMES = ["collect_evidence", "search_queries", "read_file_mirrors", "read_source_files", "web_search"]
ENTRY_TOOL_NAMES = ["conversation", "answer", "search", "send_file", "save_memory", "save_file", "save_secret", "save_knowledge"]
WRITE_ENTRY_TOOLS = {"save_memory", "save_file", "save_secret", "save_knowledge"}


class EntryIntent(StrEnum):
    DIRECT_CHAT = "direct_chat"
    LOCAL_ANSWER_REQUEST = "local_answer_request"
    STORE_REQUEST = "store_request"


DIRECT_CHAT_ACTIONS = {"conversation"}
LOCAL_ANSWER_ACTIONS = {"answer", "search", "send_file"}
STORE_ACTIONS = {"save_memory", "save_file", "save_secret", "save_knowledge"}
LEGACY_ENTRY_ACTIONS = DIRECT_CHAT_ACTIONS | LOCAL_ANSWER_ACTIONS | STORE_ACTIONS


def intent_for_legacy_action(action: str) -> EntryIntent:
    clean = str(action or "").strip()
    if clean in DIRECT_CHAT_ACTIONS:
        return EntryIntent.DIRECT_CHAT
    if clean in STORE_ACTIONS:
        return EntryIntent.STORE_REQUEST
    return EntryIntent.LOCAL_ANSWER_REQUEST


def public_entry_for_action(action: str) -> str:
    clean = str(action or "").strip()
    if clean == "conversation":
        return "native_chat"
    if clean in STORE_ACTIONS:
        return "storage"
    if clean == "send_file":
        return "send_file"
    if clean == "search":
        return "search_only"
    return "file_qa"


def high_level_entry_tool_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": EntryIntent.LOCAL_ANSWER_REQUEST.value,
            "description": (
                "Use when the user needs local files, normalized mirrors, saved memory, "
                "knowledge-base evidence, file lookup, file sending, summaries, comparisons, "
                "or cited answers."
            ),
            "read_only": True,
        },
        {
            "name": EntryIntent.STORE_REQUEST.value,
            "description": (
                "Use when the user asks to save, remember, store, organize, or persist "
                "memory, files, secrets, query aliases, knowledge, or uploaded attachments."
            ),
            "read_only": False,
        },
    ]


def legacy_action_from_high_level_tool(tool: str, args: dict[str, Any], *, fallback_action: str = "answer") -> str:
    clean_tool = str(tool or "").strip()
    if clean_tool in LEGACY_ENTRY_ACTIONS:
        return clean_tool
    if clean_tool == EntryIntent.LOCAL_ANSWER_REQUEST.value:
        requested = _entry_mode(args)
        if requested in {"search", "search_only", "retrieve"}:
            return "search"
        if requested in {"send_file", "file", "file_lookup", "download", "export"}:
            return "send_file"
        return "answer"
    if clean_tool == EntryIntent.STORE_REQUEST.value:
        requested = _entry_mode(args)
        if requested in {"secret", "credential", "api_key", "apikey", "token", "password", "save_secret"}:
            return "save_secret"
        if requested in {"file", "note_file", "document", "save_file"}:
            return "save_file"
        if requested in {"knowledge", "alias", "query_expansion", "synonym", "save_knowledge"}:
            return "save_knowledge"
        if requested in {"memory", "preference", "fact", "note", "save_memory"}:
            return "save_memory"
        return fallback_action if fallback_action in STORE_ACTIONS else "save_memory"
    return fallback_action if fallback_action in LEGACY_ENTRY_ACTIONS else "answer"


def normalize_high_level_tool_args(tool: str, args: dict[str, Any], message: str) -> dict[str, Any]:
    clean_tool = str(tool or "").strip()
    normalized = dict(args)
    if clean_tool == EntryIntent.LOCAL_ANSWER_REQUEST.value:
        if "question" not in normalized and "query" not in normalized:
            normalized["question"] = message
    elif clean_tool == EntryIntent.STORE_REQUEST.value:
        if "content" not in normalized and "value" not in normalized:
            normalized["content"] = message
    return normalized


def _entry_mode(args: dict[str, Any]) -> str:
    for key in ("action", "kind", "type", "mode", "intent", "storage_type"):
        value = str(args.get(key) or "").strip().casefold()
        if value:
            return value
    return ""


def entry_tool_specs() -> list[dict[str, Any]]:
    return [
        {"name": "conversation", "description": "Answer casual chat, general advice, reasoning, or capability questions without local retrieval.", "read_only": True},
        *high_level_entry_tool_specs(),
        {"name": "answer", "description": "Answer a question using the file QA agent loop when local evidence may be needed.", "read_only": True},
        {"name": "search", "description": "Return search hits only for explicit search-only requests.", "read_only": True},
        {"name": "send_file", "description": "Find candidate files when the user asks to send, export, download, or return a file.", "read_only": True},
        {"name": "save_memory", "description": "Persist durable user preferences, facts, decisions, or notes.", "read_only": False},
        {"name": "save_file", "description": "Create or update a named .md/.json/.txt agent file from the chat.", "read_only": False},
        {"name": "save_secret", "description": "Persist API keys, tokens, passwords, sk-* values, and credentials in the secret store.", "read_only": False},
        {"name": "save_knowledge", "description": "Persist retrieval aliases, query expansion rules, or search synonym knowledge.", "read_only": False},
    ]


def entry_plan_from_tool_response(parsed: dict[str, Any], *, message: str = "") -> dict[str, Any]:
    if parsed.get("needs_tools") is False:
        return {"action": "conversation", "args": {"message": message} if message else {}}
    requests = parsed.get("tool_requests")
    if not isinstance(requests, list) or not requests:
        return {}
    first = requests[0]
    if not isinstance(first, dict):
        return {}
    tool = str(first.get("tool") or "").strip()
    if tool not in set(ENTRY_TOOL_NAMES) | {EntryIntent.LOCAL_ANSWER_REQUEST.value, EntryIntent.STORE_REQUEST.value}:
        return {}
    args = first.get("arguments")
    if not isinstance(args, dict):
        args = first.get("args") if isinstance(first.get("args"), dict) else {}
    action = legacy_action_from_high_level_tool(tool, args)
    args = normalize_high_level_tool_args(tool, args, message)
    return {"action": action, "args": args}


def entry_for_action(action: str) -> str:
    return public_entry_for_action(action)


def entry_intent_for_action(action: str) -> str:
    return intent_for_legacy_action(action).value


def redact_args(args: dict[str, Any]) -> dict[str, Any]:
    redacted = dict(args)
    if "value" in redacted:
        redacted["value"] = "***"
    return redacted


def tool_result(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if key not in {"value"}}


def entry_tool_request_payload(action: str, args: dict[str, Any]) -> dict[str, Any]:
    tool = action if action in ENTRY_TOOL_NAMES else "answer"
    return {
        "needs_tools": True,
        "reason": "single_chat_entry_selected_tool",
        "intent": entry_intent_for_action(tool),
        "tool_requests": [
            {
                "tool": tool,
                "arguments": redact_args(args),
                "read_only": tool not in WRITE_ENTRY_TOOLS,
            }
        ],
    }


def entry_tool_executed_payload(tool: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool": tool,
        "status": "ok",
        "result": tool_result(result),
    }


def append_tool_call(tool_calls: list[dict[str, Any]], name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
    tool_calls.append({"round": len(tool_calls), "name": name, "args": args, "result": result})


def append_entry_tool_executed(tool_calls: list[dict[str, Any]], tool: str, result: dict[str, Any]) -> None:
    append_tool_call(
        tool_calls,
        "agent_entry_tool_executed",
        {"tool": tool},
        entry_tool_executed_payload(tool, result),
    )


def renumber_tool_calls(tool_calls: list[dict[str, Any]]) -> None:
    for index, item in enumerate(tool_calls):
        item["round"] = index


def agent_tool_specs() -> list[dict[str, Any]]:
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


def agent_tool_response_format() -> dict[str, Any]:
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


def agent_tool_protocol_text() -> str:
    return (
        "Tool protocol has highest priority: if more evidence is needed, return strict JSON only. "
        "Available tools: collect_evidence, search_queries, read_file_mirrors, read_source_files, web_search. "
        "collect_evidence uses queries; search_queries uses queries; web_search uses queries; read_file_mirrors uses paths; read_source_files uses paths. "
        "If you know a local file needs to be opened, call read_file_mirrors or read_source_files instead of saying the user should open it. "
        "If external public context is needed, call web_search instead of guessing. "
        "If older prompt text conflicts with available_tools/tool_response_format, follow available_tools/tool_response_format."
    )


def parse_json_object(text: str) -> dict[str, Any]:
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
        raise TypeError("LLM router must return a JSON object")
    return parsed


def tool_request_from_text(text: str) -> dict[str, Any]:
    stripped = str(text or "").strip()
    if not (stripped.startswith("{") or stripped.startswith("```")):
        return {}
    try:
        parsed = parse_json_object(stripped)
    except Exception:
        return {}
    requests = parse_agent_tool_requests(parsed)
    if not requests:
        return {}
    return {
        "needs_tools": True,
        "reason": str(parsed.get("reason") or parsed.get("message") or "compose_answer_requested_tools"),
        "tool_requests": requests,
    }


def tool_scheduler_system_prompt(stage: str) -> str:
    return (
        "You are the tool scheduler for a Chinese file QA agent. "
        "Return strict JSON only; do not answer the user in this step. "
        f"Stage: {stage}. "
        "Your job is to compare the current question with the evidence window and decide whether more tools are needed. "
        "Do not stop because a candidate answer says a file should be opened; request a tool to open it. "
        "Prefer read_file_mirrors when a normalized mirror is available, read_source_files when the live source file is exact or the mirror may be stale, "
        "search_queries when you need a sharper local recall term, collect_evidence when the evidence window is too narrow, and web_search only for public external context. "
        "Reject low-relevance clues: if a retrieved item does not address the user's actual question, ask for better evidence or stop with needs_tools=false rather than carrying noise forward. "
        "The latest user request is authoritative; context is only for resolving omitted subjects. "
    ) + agent_tool_protocol_text()


def compose_answer_system_prompt() -> str:
    return (
        "You are a Chinese QA agent that answers from tool-collected evidence. "
        "Give one unified answer, not a short/detail split. "
        "Use local_evidence first and cite source_path plus span for local facts. "
        "Use web_evidence only as public external context and cite title plus url when used. "
        "Do not turn a missing read into a final-answer caveat. If a specific file, source path, mirror, query, or public web lookup is still needed, "
        "return strict JSON tool_requests instead of natural language. "
        "Do not request the same source_path again only because a local_evidence item says text_truncated or payload_text_truncated; "
        "that flag means the answer context window is excerpted, not that the file was never read. "
        "If the same file_mirror/source_file is already present, answer from the available evidence, ask for a narrower different tool query, or state the remaining uncertainty. "
        "Treat file_mirror evidence as full normalized file content, not as a small chunk. "
        "Compare each evidence item with the user's actual question; ignore low-relevance hits and state uncertainty when evidence is insufficient or conflicting. "
        "The latest user request is authoritative; context is only reference. "
    ) + agent_tool_protocol_text()


def parse_agent_tool_requests(decision: dict[str, Any]) -> list[dict[str, Any]]:
    raw_requests = decision.get("tool_requests")
    if not isinstance(raw_requests, list):
        return []
    requests: list[dict[str, Any]] = []
    for item in raw_requests[:4]:
        if not isinstance(item, dict):
            continue
        tool = str(item.get("tool") or "").strip()
        if tool == "read_file_mirrors":
            paths = _string_list(item.get("paths") or item.get("path") or item.get("source_paths"))
            clean_paths = _dedupe_values([clean_tool_requested_path(path) for path in paths], limit=8)
            if clean_paths:
                requests.append({"tool": "read_file_mirrors", "paths": clean_paths, "reason": str(item.get("reason") or "")[:300]})
        elif tool == "read_source_files":
            paths = _string_list(item.get("paths") or item.get("path") or item.get("source_paths"))
            clean_paths = _dedupe_values([clean_tool_requested_path(path) for path in paths], limit=8)
            if clean_paths:
                requests.append({"tool": "read_source_files", "paths": clean_paths, "reason": str(item.get("reason") or "")[:300]})
        elif tool == "search_queries":
            queries = _string_list(item.get("queries") or item.get("query") or item.get("terms"))
            clean_queries = _dedupe_values([query.strip() for query in queries if query.strip()], limit=8)
            if clean_queries:
                requests.append({"tool": "search_queries", "queries": clean_queries, "reason": str(item.get("reason") or "")[:300]})
        elif tool == "collect_evidence":
            queries = _string_list(item.get("queries") or item.get("query") or item.get("terms"))
            clean_queries = _dedupe_values([query.strip() for query in queries if query.strip()], limit=8)
            requests.append({"tool": "collect_evidence", "queries": clean_queries, "reason": str(item.get("reason") or "")[:300]})
        elif tool == "web_search":
            queries = _string_list(item.get("queries") or item.get("query") or item.get("terms"))
            clean_queries = _dedupe_values([query.strip() for query in queries if query.strip()], limit=5)
            if clean_queries:
                requests.append({"tool": "web_search", "queries": clean_queries, "reason": str(item.get("reason") or "")[:300]})
    return requests


def clean_tool_requested_path(path: str) -> str:
    clean = str(path).strip().strip("`'\" ,;:?!()[]{}").replace("\\", "/")
    if clean.startswith("source://"):
        clean = clean.removeprefix("source://").strip("/")
    if clean.startswith("./"):
        clean = clean[2:]
    parts = [part for part in clean.split("/") if part]
    if not parts or any(part == ".." for part in parts):
        return ""
    clean = "/".join(parts)
    return clean[:500]


def agent_tool_request_key(requests: list[dict[str, Any]]) -> tuple[str, tuple[str, ...]]:
    tools = ",".join(sorted({str(item.get("tool") or "") for item in requests}))
    arguments = tuple(
        sorted(
            {
                value
                for item in requests
                for value in [*_string_list(item.get("paths")), *_string_list(item.get("queries"))]
            }
        )
    )
    return tools, arguments


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _dedupe_values(values: list[str], *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]
