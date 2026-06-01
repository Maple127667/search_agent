from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import re

from .indexer import build_index
from .llm import ChatClient
from .memory import save_agent_file, save_memory
from .retrieval import ask, retrieve
from .secrets import looks_like_secret, save_secret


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
    router_client: ChatClient | None = None,
    answer_client: ChatClient | None = None,
    limit: int = 8,
) -> ChatResult:
    message = message.strip()
    if not message:
        raise ValueError("message cannot be empty")
    plan = _llm_plan(router_client, message) if router_client else _heuristic_plan(message)
    action = str(plan.get("action") or "answer")
    args = plan.get("args") if isinstance(plan.get("args"), dict) else {}
    tool_calls = [{"name": action, "args": args}]
    root = Path(normalized_root).resolve()

    if action == "save_secret":
        item = save_secret(
            root,
            name=str(args.get("name") or _secret_name(message)),
            value=str(args.get("value") or _extract_secret(message)),
            scope=str(args.get("scope") or "general"),
            tags=_string_list(args.get("tags")),
        )
        return ChatResult("已保存到敏感信息库。", action, item, tool_calls)

    if action == "save_file":
        item = save_agent_file(
            root,
            relative_path=str(args.get("path") or "notes/chat_note.md"),
            content=str(args.get("content") or message),
            tags=_string_list(args.get("tags")),
        )
        build_index(root)
        return ChatResult(f"已保存文件：{item['path']}", action, item, tool_calls)

    if action == "save_memory":
        item = save_memory(
            root,
            title=str(args.get("title") or _memory_title(message)),
            content=str(args.get("content") or message),
            kind=str(args.get("kind") or "note"),
            tags=_string_list(args.get("tags")),
        )
        build_index(root)
        return ChatResult("已保存为长期记忆。", action, item, tool_calls)

    if action in {"search", "send_file"}:
        hits = retrieve(root, str(args.get("query") or message), limit=int(args.get("limit") or limit))
        result: dict[str, Any] = {"hits": [asdict(hit) for hit in hits], "count": len(hits)}
        if action == "send_file":
            result["files"] = _file_candidates(hits)
        return ChatResult(
            f"找到 {len(hits)} 条相关证据。" if action == "search" else f"找到 {len(result['files'])} 个候选文件。",
            action,
            result,
            tool_calls,
        )

    answer = ask(root, str(args.get("question") or message), client=answer_client, limit=int(args.get("limit") or limit))
    return ChatResult(answer.answer, "answer", answer.to_dict(), tool_calls)


def _llm_plan(client: ChatClient | None, message: str) -> dict[str, Any]:
    if client is None:
        return _heuristic_plan(message)
    response = client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Route the user message to one tool. Return strict JSON only: "
                    "{\"action\":\"answer|search|send_file|save_memory|save_file|save_secret\", \"args\":{...}}. "
                    "Use save_secret for API keys, tokens, passwords, sk-* values, or credentials. "
                    "Use save_file only when the user asks to create/save a named .md/.json/.txt file. "
                    "Use save_memory for durable preferences, facts, decisions, and notes. "
                    "Use send_file when the user asks to send, export, download, or return a file. "
                    "Use search for explicit search/find/list requests. Otherwise use answer."
                ),
            },
            {"role": "user", "content": message},
        ],
        max_tokens=600,
        temperature=0,
    )
    try:
        parsed = _parse_json_object(response)
    except Exception:
        return _heuristic_plan(message)
    if parsed.get("action") not in {"answer", "search", "send_file", "save_memory", "save_file", "save_secret"}:
        return _heuristic_plan(message)
    return parsed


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
    if any(token in message for token in ("搜索", "检索", "查找", "找一下", "列出", "search", "find")):
        return {"action": "search", "args": {"query": _strip_command_words(message)}}
    if any(token in message for token in ("发送文件", "发文件", "发给我", "给我文件", "下载文件", "send file", "download")):
        return {"action": "send_file", "args": {"query": _strip_command_words(message)}}
    return {"action": "answer", "args": {"question": message}}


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
