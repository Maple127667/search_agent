from __future__ import annotations

from typing import Any
import re


MAX_CONTEXT_MESSAGES = 8
MAX_USER_CONTEXT_CHARS = 900
MAX_ASSISTANT_CONTEXT_CHARS = 2400
MAX_LAST_ANSWER_CHARS = 3200


def history_context(history: list[dict[str, Any]]) -> dict[str, Any]:
    if not history:
        return {}
    last_user = ""
    last_answer = ""
    messages: list[dict[str, str]] = []
    citations: list[dict[str, Any]] = []
    referenced_files: list[dict[str, str]] = []
    for item in history[-MAX_CONTEXT_MESSAGES:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").casefold()
        content = str(item.get("content") or item.get("message") or "").strip()
        if role in {"user", "assistant", "system"} and content:
            limit = MAX_ASSISTANT_CONTEXT_CHARS if role == "assistant" else MAX_USER_CONTEXT_CHARS
            messages.append({"role": role, "content": content[:limit]})
        if role == "user" and content:
            last_user = content
        if role == "assistant" and content:
            result = item.get("result")
            answer = ""
            if isinstance(result, dict):
                answer = str(result.get("answer") or "").strip()
            last_answer = answer or content
        result = item.get("result")
        if isinstance(result, dict):
            citations.extend(_citation_items(result.get("citations") or []))
            referenced_files.extend(_hit_items(result.get("hits") or []))
    return {
        "last_user": last_user[:500],
        "last_answer": last_answer[:MAX_LAST_ANSWER_CHARS],
        "messages": messages[-MAX_CONTEXT_MESSAGES:],
        "citations": _dedupe_recent_citations(citations, limit=6),
        "referenced_files": _dedupe_recent_files(referenced_files, limit=8),
    }


def context_has_citations(context: dict[str, Any] | None) -> bool:
    return bool(context and context.get("citations"))


def looks_like_question_or_file_request(message: str) -> bool:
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


def contextualize_question(question: str, context: dict[str, Any] | None) -> str:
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


def contextualized_retrieval_question(question: str, context: dict[str, Any] | None) -> str:
    if not context:
        return question
    lines = [question]
    last_user = str(context.get("last_user") or "").strip()
    if last_user and _looks_context_dependent(question):
        lines.append(last_user[:500])
    last_answer = str(context.get("last_answer") or "").strip()
    if last_answer:
        answer_terms = _important_context_terms(last_answer, limit=18)
        if answer_terms:
            lines.append(" ".join(answer_terms))
    citations = [item for item in (context.get("citations") or []) if isinstance(item, dict)]
    if citations:
        for item in citations[:6]:
            source = str(item.get("source_path") or "")
            span = str(item.get("span") or "")
            summary = str(item.get("summary") or "")[:180]
            lines.append(" ".join(part for part in (source, span, summary) if part))
    for item in (context.get("referenced_files") or [])[:8]:
        if isinstance(item, dict):
            source = str(item.get("source_path") or "")
            summary = str(item.get("summary") or "")[:180]
            if source:
                lines.append(" ".join(part for part in (source, summary) if part))
    return "\n".join(line for line in lines if line.strip())


def _citation_items(citations: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    if not isinstance(citations, list):
        return result
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        result.append(
            {
                "source_path": str(citation.get("source_path") or ""),
                "span": str(citation.get("span") or ""),
                "evidence_type": str(citation.get("evidence_type") or ""),
                "summary": str(citation.get("summary") or "")[:180],
            }
        )
    return result


def _hit_items(hits: Any) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    if not isinstance(hits, list):
        return result
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        source_path = str(hit.get("source_path") or "").strip()
        if not source_path:
            continue
        result.append(
            {
                "source_path": source_path,
                "span": str(hit.get("span") or "").strip(),
                "summary": str(hit.get("summary") or "").strip()[:180],
            }
        )
    return result


def _dedupe_recent_citations(citations: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for citation in reversed(citations):
        key = (citation["source_path"], citation["span"])
        if citation["source_path"] and key not in seen:
            seen.add(key)
            unique.append(citation)
        if len(unique) >= limit:
            break
    unique.reverse()
    return unique


def _dedupe_recent_files(files: list[dict[str, str]], *, limit: int) -> list[dict[str, str]]:
    unique: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in reversed(files):
        source_path = item.get("source_path", "")
        if source_path and source_path not in seen:
            seen.add(source_path)
            unique.append(item)
        if len(unique) >= limit:
            break
    unique.reverse()
    return unique


def _looks_context_dependent(question: str) -> bool:
    text = str(question or "").strip().casefold()
    if len(text) <= 24:
        return True
    markers = (
        "this",
        "that",
        "it",
        "them",
        "above",
        "previous",
        "same",
        "这个",
        "那个",
        "它",
        "上面",
        "刚才",
        "上一",
        "前面",
        "这里",
        "这个头文件",
    )
    return any(marker in text for marker in markers)


def _important_context_terms(text: str, *, limit: int) -> list[str]:
    terms: list[str] = []
    patterns = (
        r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+",
        r"[A-Za-z0-9_./-]+\.(?:hpp|h|hh|cpp|cc|cxx|py|yaml|yml|json|md|txt|docx|pdf)",
        r"[A-Za-z_][A-Za-z0-9_]{2,}",
        r"[\u4e00-\u9fff]{2,}",
    )
    for pattern in patterns:
        for value in re.findall(pattern, text):
            term = str(value).strip("`'\".,;:()[]{}")
            if _is_low_value_context_term(term):
                continue
            key = term.casefold()
            if key not in {item.casefold() for item in terms}:
                terms.append(term)
            if len(terms) >= limit:
                return terms
    return terms


def _is_low_value_context_term(term: str) -> bool:
    if not term:
        return True
    lowered = term.casefold()
    low_value = {
        "source",
        "path",
        "span",
        "line",
        "lines",
        "summary",
        "evidence",
        "answer",
        "local",
        "current",
        "previous",
        "question",
        "request",
        "use",
        "following",
        "context",
        "用户",
        "问题",
        "回答",
        "证据",
        "文件",
        "代码",
    }
    if lowered in low_value:
        return True
    if len(term) < 3 and not any(char.isdigit() for char in term):
        return True
    return False


__all__ = [
    "context_has_citations",
    "contextualize_question",
    "contextualized_retrieval_question",
    "history_context",
    "looks_like_question_or_file_request",
]
