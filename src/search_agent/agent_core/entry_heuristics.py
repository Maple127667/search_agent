from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import re


@dataclass(frozen=True, slots=True)
class EntryHeuristicHooks:
    looks_like_secret: Callable[[str], bool]
    secret_name: Callable[[str], str]
    extract_secret: Callable[[str], str]
    secret_scope: Callable[[str], str]
    extract_query_expansion: Callable[[str], dict[str, Any] | None]
    memory_title: Callable[[str], str]


def heuristic_plan(message: str, hooks: EntryHeuristicHooks) -> dict[str, Any]:
    if hooks.looks_like_secret(message):
        return {
            "action": "save_secret",
            "args": {
                "name": hooks.secret_name(message),
                "value": hooks.extract_secret(message),
                "scope": hooks.secret_scope(message),
                "tags": ["secret"],
            },
        }
    query_expansion = hooks.extract_query_expansion(message)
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
            "args": {"title": hooks.memory_title(message), "content": message, "kind": "note", "tags": ["chat_memory"]},
        }
    if is_conversation_request(message):
        return {"action": "conversation", "args": {"message": message}}
    if any(token in message for token in ("发送文件", "发文件", "发给我", "给我文件", "下载文件", "send file", "download")):
        return {"action": "send_file", "args": {"query": strip_command_words(message)}}
    if is_pure_search_request(message):
        return {"action": "search", "args": {"query": strip_command_words(message)}}
    return {"action": "answer", "args": {"question": message}}


def coerce_plan(
    plan: dict[str, Any],
    message: str,
    hooks: EntryHeuristicHooks,
    *,
    valid_actions: set[str],
) -> dict[str, Any]:
    action = str(plan.get("action") or "answer")
    if action not in valid_actions:
        return heuristic_plan(message, hooks)
    if action in {"answer", "search"} and is_conversation_request(message):
        return {"action": "conversation", "args": {"message": message}}
    if action == "search" and not is_pure_search_request(message):
        args = plan.get("args") if isinstance(plan.get("args"), dict) else {}
        return {"action": "answer", "args": {"question": str(args.get("query") or args.get("question") or message)}}
    return plan


def conversation_system_prompt() -> str:
    return (
        "你是一个偏文件检索和证据问答的中文助手，但普通对话不需要调用检索工具。"
        "自然、简洁地回应；可以说明你能上传/归一化文件、多轮检索、引用证据、保存记忆。"
    )


def fallback_conversation_response(message: str) -> str:
    if is_greeting(message):
        return "你好，我在。你可以直接和我聊天，也可以把文件拖进来，让我做多轮检索、读证据并回答。"
    if any(token in message for token in ("你能做什么", "你可以做什么", "你是谁", "介绍一下")):
        return "我是一个偏检索的文件助手：可以上传和归一化文件，围绕文件做多轮工具检索与证据问答，也能保存长期记忆和受控的敏感信息。普通聊天不需要检索时，我会直接回答。"
    return "我可以直接回答这个问题；如果你希望我基于文件证据回答，可以上传文件或明确说明要检索哪个资料库。"


def is_greeting(message: str) -> bool:
    text = " ".join(message.split()).strip().casefold()
    return text in {"你好", "您好", "hello", "hi", "hey", "在吗", "你在吗", "早上好", "晚上好"}


def is_conversation_request(message: str) -> bool:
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


def is_pure_search_request(message: str) -> bool:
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


def strip_command_words(message: str) -> str:
    return re.sub(r"^(帮我)?(搜索|检索|查找|找一下|列出|发送文件|发文件|发给我|给我文件|下载文件)\s*", "", message).strip() or message


__all__ = [
    "EntryHeuristicHooks",
    "coerce_plan",
    "conversation_system_prompt",
    "fallback_conversation_response",
    "heuristic_plan",
    "is_conversation_request",
    "is_greeting",
    "is_pure_search_request",
    "strip_command_words",
]
