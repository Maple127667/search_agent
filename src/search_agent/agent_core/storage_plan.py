from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from ..agent_protocol import parse_json_object


def plan_storage(
    action: str,
    args: dict[str, Any],
    message: str,
    *,
    client: Any | None = None,
    preferred_category: str | None = None,
) -> dict[str, Any]:
    fallback = fallback_storage_plan(action, args, message, preferred_category=preferred_category)
    if client is None or action == "save_secret":
        return fallback
    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": storage_planner_system_prompt(),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "action": action,
                            "message": message[:2000],
                            "preferred_category": safe_storage_category(preferred_category) if preferred_category else "",
                            "args": _redacted_storage_args(args),
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            max_tokens=500,
            temperature=0,
        )
        parsed = parse_json_object(response)
        plan = sanitize_storage_plan(action, parsed, fallback)
        return apply_preferred_category_to_plan(action, plan, preferred_category)
    except Exception:
        return fallback


def storage_planner_system_prompt() -> str:
    return (
        "为一个本地文件检索助手规划自动存储分类。只返回严格 JSON："
        "{\"category\":\"短目录名\","
        "\"path\":\"可选的相对路径\", \"tags\":[\"...\"], \"reason\":\"...\"}。"
        "目录名应根据内容动态生成，保持通用、简短、可复用，不要写入任何项目偏置知识。path 只能是相对路径，不能包含 ..，"
        "保存文件时 path 应该带 .md/.json/.txt；保存记忆时只需要 category。"
    )


def fallback_storage_plan(
    action: str,
    args: dict[str, Any],
    message: str,
    *,
    preferred_category: str | None = None,
) -> dict[str, Any]:
    text = "\n".join(str(value) for value in [message, args.get("content"), args.get("title"), args.get("path")] if value)
    category = safe_storage_category(preferred_category) if preferred_category else storage_category(text, action=action)
    tags = dedupe_strings([category, *_string_list(args.get("tags"))])
    plan: dict[str, Any] = {
        "category": category,
        "tags": tags,
        "reason": "通用本地规则分类",
    }
    if action == "save_file":
        explicit_path = str(args.get("path") or "").strip()
        path = explicit_path if explicit_path else f"{category}/{storage_slug(text or 'chat_note')}{agent_file_suffix(explicit_path, text)}"
        plan["path"] = safe_storage_relative_path(path, default=f"{category}/chat_note.md")
    return plan


def sanitize_storage_plan(action: str, parsed: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    category = safe_storage_category(str(parsed.get("category") or fallback.get("category") or "notes"))
    tags = dedupe_strings([category, *_string_list(parsed.get("tags")), *_string_list(fallback.get("tags"))])[:12]
    plan: dict[str, Any] = {
        "category": category,
        "tags": tags,
        "reason": str(parsed.get("reason") or fallback.get("reason") or "自动分类")[:240],
    }
    if action == "save_file":
        default_path = str(fallback.get("path") or f"{category}/chat_note.md")
        plan["path"] = safe_storage_relative_path(str(parsed.get("path") or default_path), default=default_path)
    return plan


def apply_preferred_category_to_plan(action: str, plan: dict[str, Any], preferred_category: str | None) -> dict[str, Any]:
    if not preferred_category:
        return plan
    category = safe_storage_category(preferred_category)
    updated = {**plan, "category": category}
    updated["tags"] = dedupe_strings([category, *_string_list(plan.get("tags"))])[:12]
    if action == "save_file":
        path = safe_storage_relative_path(str(plan.get("path") or f"{category}/chat_note.md"), default=f"{category}/chat_note.md")
        if not path.startswith(f"{category}/"):
            path = f"{category}/{Path(path).name}"
        updated["path"] = path
    return updated


def storage_category(text: str, *, action: str) -> str:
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


def safe_storage_category(value: str | None) -> str:
    clean = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", str(value or "")).strip("._-")
    return clean[:48] or "notes"


def safe_storage_relative_path(value: str, *, default: str) -> str:
    clean = str(value or default).strip().replace("\\", "/").lstrip("/")
    parts = [part for part in clean.split("/") if part]
    if not parts or any(part == ".." for part in parts):
        clean = default
    suffix = Path(clean).suffix.casefold()
    if suffix not in {".md", ".json", ".txt"}:
        clean = clean.rstrip("/") + ".md"
    return clean


def storage_slug(text: str, *, limit: int = 40) -> str:
    candidates = re.findall(r"[A-Za-z0-9_-]{2,}", text)
    if candidates:
        slug = "_".join(candidates[:4])
    else:
        slug = _stable_hash(text)[:12]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", slug).strip("_").casefold()
    return slug[:limit] or "chat_note"


def agent_file_suffix(explicit_path: str, text: str) -> str:
    suffix = Path(explicit_path).suffix.casefold()
    if suffix in {".md", ".json", ".txt"}:
        return suffix
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return ".json"
    return ".md"


def dedupe_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _redacted_storage_args(args: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in args.items() if key not in {"value", "api_key", "password"}}


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "agent_file_suffix",
    "apply_preferred_category_to_plan",
    "dedupe_strings",
    "fallback_storage_plan",
    "plan_storage",
    "safe_storage_category",
    "safe_storage_relative_path",
    "sanitize_storage_plan",
    "storage_category",
    "storage_planner_system_prompt",
    "storage_slug",
]
