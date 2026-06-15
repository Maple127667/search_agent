from __future__ import annotations

import re
from typing import Any

from ..secrets import looks_like_secret


def extract_query_expansion(message: str) -> dict[str, Any] | None:
    if not looks_like_query_expansion_instruction(message):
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
        triggers = split_query_terms(match.group(1))
        terms = split_query_terms(match.group(2))
        if triggers and terms:
            return {"triggers": triggers, "terms": terms, "note": message}
    return None


def looks_like_query_expansion_instruction(message: str) -> bool:
    lowered = message.casefold()
    if looks_like_secret(message):
        return False
    explicit = ("检索扩展", "搜索扩展", "query expansion", "同义词", "别名")
    relational = ("当作", "作为", "等同于", "等价于", "映射到", "关联到")
    search_context = ("搜索", "检索", "查找", "召回", "query", "search")
    return any(token in lowered for token in explicit) or (
        "把" in message and any(token in message for token in relational) and any(token in lowered for token in search_context)
    )


def split_query_terms(value: str) -> list[str]:
    text = re.sub(r"\s*(?:搜索|检索|查找|召回|来搜|来检索)\s*$", "", str(value).strip(), flags=re.IGNORECASE)
    parts = re.split(r"[,，、/|;；\n]+", text)
    cleaned: list[str] = []
    for part in parts:
        item = part.strip().strip("`'\"“”‘’")
        if item:
            cleaned.append(item)
    return _dedupe_values(cleaned, limit=12)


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


__all__ = ["extract_query_expansion", "looks_like_query_expansion_instruction", "split_query_terms"]
