from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from ..indexer import build_index
from ..memory import save_agent_file, save_memory, save_query_expansion
from ..secrets import save_secret
from .storage_plan import dedupe_strings


STORAGE_ACTIONS = {"save_secret", "save_knowledge", "save_file", "save_memory"}


@dataclass(frozen=True, slots=True)
class StorageExecution:
    action: str
    message: str
    item: dict[str, Any]
    primary_tool: str
    primary_args: dict[str, Any]
    rebuilt_index: bool


def execute_storage_action(
    normalized_root: str | Path,
    action: str,
    args: dict[str, Any],
    message: str,
    storage_plan: dict[str, Any],
) -> StorageExecution | None:
    root = Path(normalized_root).resolve()
    if action == "save_secret":
        item = save_secret(
            root,
            name=str(args.get("name") or secret_name(message)),
            value=str(args.get("value") or extract_secret(message)),
            scope=str(args.get("scope") or storage_plan.get("category") or "general"),
            tags=dedupe_strings([*_string_list(args.get("tags")), *_string_list(storage_plan.get("tags"))]),
        )
        return StorageExecution(
            action=action,
            message="已保存到敏感信息库。",
            item=item,
            primary_tool="save_secret",
            primary_args=args,
            rebuilt_index=False,
        )

    if action == "save_knowledge":
        item = save_query_expansion(
            root,
            triggers=_string_list(args.get("triggers") or args.get("trigger")),
            terms=_string_list(args.get("terms") or args.get("queries") or args.get("synonyms")),
            note=str(args.get("note") or message),
        )
        build_index(root)
        return StorageExecution(
            action=action,
            message="已保存为检索扩展知识。",
            item=item,
            primary_tool="save_query_expansion",
            primary_args=args,
            rebuilt_index=True,
        )

    if action == "save_file":
        item = save_agent_file(
            root,
            relative_path=str(args.get("path") or storage_plan.get("path") or "notes/chat_note.md"),
            content=str(args.get("content") or message),
            tags=dedupe_strings([*_string_list(args.get("tags")), *_string_list(storage_plan.get("tags"))]),
        )
        build_index(root)
        return StorageExecution(
            action=action,
            message=f"已保存文件：{item['path']}",
            item=item,
            primary_tool="save_file",
            primary_args=args,
            rebuilt_index=True,
        )

    if action == "save_memory":
        item = save_memory(
            root,
            title=str(args.get("title") or memory_title(message)),
            content=str(args.get("content") or message),
            kind=str(args.get("kind") or "note"),
            category=str(args.get("category") or storage_plan.get("category") or "notes"),
            tags=dedupe_strings([*_string_list(args.get("tags")), *_string_list(storage_plan.get("tags"))]),
        )
        build_index(root)
        return StorageExecution(
            action=action,
            message="已保存为长期记忆。",
            item=item,
            primary_tool="save_memory",
            primary_args=args,
            rebuilt_index=True,
        )

    return None


def extract_secret(message: str) -> str:
    match = re.search(r"\bsk-[A-Za-z0-9_-]{8,}\b", message)
    if match:
        return match.group(0)
    match = re.search(r"(?:api[_-]?key|token|secret)\s*(?:是|为|:|=)\s*([A-Za-z0-9_\-./]{8,})", message, re.IGNORECASE)
    if match:
        return match.group(1)
    return message.strip()


def secret_name(message: str) -> str:
    lowered = message.casefold()
    if "openai" in lowered:
        return "OpenAI API Key"
    if "deepseek" in lowered:
        return "DeepSeek API Key"
    return "聊天保存的敏感信息"


def secret_scope(message: str) -> str:
    lowered = message.casefold()
    if "openai" in lowered:
        return "openai"
    if "deepseek" in lowered:
        return "deepseek"
    return "general"


def memory_title(message: str) -> str:
    text = re.sub(r"^(帮我)?(记一下|记住|保存为记忆)[:：]?", "", message).strip()
    return (text[:24] or "聊天记忆").strip()


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


__all__ = [
    "STORAGE_ACTIONS",
    "StorageExecution",
    "execute_storage_action",
    "extract_secret",
    "memory_title",
    "secret_name",
    "secret_scope",
]
