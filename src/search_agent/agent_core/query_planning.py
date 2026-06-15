from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import re


MAX_RETRIEVAL_QUERY_CHARS = 180
MAX_RETRIEVAL_QUERY_TERMS = 14


def expand_queries(
    queries: list[str],
    *,
    project_map: dict[str, Any],
    dynamic_terms: list[str],
    knowledge_terms: list[str],
    limit: int = 8,
) -> list[str]:
    expanded: list[str] = [*queries]
    protected_queries: list[str] = []
    symbol_items = [
        item
        for item in project_map.get("relevant_symbols", [])
        if isinstance(item, dict) and str(item.get("symbol") or "") and item.get("matched") is not False
    ]
    path_items = [
        item
        for item in project_map.get("relevant_paths", [])
        if isinstance(item, dict) and str(item.get("source_path") or "")
    ]
    if dynamic_terms:
        symbol_items = [item for item in symbol_items if project_map_item_matches_terms(item, dynamic_terms)]
        path_items = [item for item in path_items if project_map_item_matches_terms(item, dynamic_terms)]
    symbols = [str(item.get("symbol") or "") for item in symbol_items]
    paths = [str(item.get("source_path") or "") for item in path_items]
    if dynamic_terms:
        expanded.extend(dynamic_terms[:8])
    if knowledge_terms:
        knowledge_query = " ".join(knowledge_terms[:10])
        expanded.append(knowledge_query)
        protected_queries.append(knowledge_query)
    if symbols:
        expanded.extend(symbols[:8])
    if paths:
        expanded.extend(path_query_terms(paths[:8]))
    if knowledge_terms and symbols:
        combined_query = " ".join([*knowledge_terms[:6], *symbols[:4]])
        expanded.append(combined_query)
        protected_queries.append(combined_query)
    if dynamic_terms:
        focused_expanded = [
            query
            for query in expanded
            if query in protected_queries or any(term_in_text(term, query) for term in dynamic_terms)
        ]
        if focused_expanded:
            expanded = focused_expanded
    return sanitize_retrieval_queries(expanded, limit=limit)


def knowledge_expansion_terms(root: Path, text: str) -> list[str]:
    folded = text.casefold()
    terms: list[str] = []
    for rule in load_query_expansion_rules(root):
        triggers = string_list(rule.get("triggers") or rule.get("trigger") or rule.get("match"))
        values = string_list(rule.get("terms") or rule.get("queries") or rule.get("expansions") or rule.get("synonyms"))
        if not triggers or not values:
            continue
        if any(trigger.casefold() in folded for trigger in triggers):
            terms.extend(values)
    return dedupe_queries(terms, limit=24)


def load_query_expansion_rules(root: Path) -> list[dict[str, Any]]:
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
        rules.extend(coerce_query_expansion_rules(data))
    return rules


def coerce_query_expansion_rules(data: Any) -> list[dict[str, Any]]:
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


def project_map_item_matches_terms(item: dict[str, Any], terms: list[str]) -> bool:
    haystack = " ".join(
        [
            str(item.get("source_path") or ""),
            str(item.get("normalized_path") or ""),
            str(item.get("summary") or ""),
            str(item.get("symbol") or ""),
            str(item.get("kind") or ""),
            " ".join(string_list(item.get("tags"))),
        ]
    )
    return any(term_in_text(term, haystack) for term in terms)


def sanitize_retrieval_queries(values: list[str], *, limit: int) -> list[str]:
    sanitized: list[str] = []
    for value in values:
        query = sanitize_retrieval_query(value)
        if query:
            sanitized.append(query)
    return dedupe_queries(sanitized, limit=limit)


def sanitize_retrieval_query(value: str) -> str:
    query = " ".join(str(value or "").replace("\\", "/").split()).strip()
    if not query:
        return ""
    if looks_like_path_query(query):
        return path_query_label(query)
    raw_terms = re.findall(r"[A-Za-z0-9_./:-]{2,}|[\u4e00-\u9fff]{2,}", query.casefold())
    terms = retrieval_query_terms(query)
    if terms and len(terms) < len(raw_terms):
        query = " ".join(terms)
    if len(query) > MAX_RETRIEVAL_QUERY_CHARS or len(terms) > MAX_RETRIEVAL_QUERY_TERMS:
        if terms:
            query = " ".join(terms[:MAX_RETRIEVAL_QUERY_TERMS])
        else:
            query = query[:MAX_RETRIEVAL_QUERY_CHARS].strip()
    return query[:MAX_RETRIEVAL_QUERY_CHARS].strip()


def retrieval_query_terms(query: str) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9_./:-]{2,}|[\u4e00-\u9fff]{2,}", query.casefold())
    result: list[str] = []
    for term in terms:
        if len(term) > 80:
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]+", term):
            if len(term) < 4 or is_low_signal_cjk_query_term(term):
                continue
        if term not in result:
            result.append(term)
    return result


def is_low_signal_cjk_query_term(term: str) -> bool:
    text = str(term or "").strip()
    if not text:
        return True
    low_signal = {
        "我想知道",
        "想知道",
        "帮我看看",
        "帮我查查",
        "告诉我",
        "这个文件",
        "这些文件",
    }
    if text in low_signal:
        return True
    return all(char in "我想知道请帮看查找一下这个这些那个那些的是了和与或在有" for char in text)


def looks_like_path_query(query: str) -> bool:
    return "/" in query and not any(ch.isspace() for ch in query)


def path_query_terms(paths: list[str]) -> list[str]:
    terms: list[str] = []
    for path in paths:
        label = path_query_label(path)
        if label:
            terms.append(label)
    return dedupe_queries(terms, limit=6)


def path_query_label(path: str) -> str:
    clean = str(path or "").replace("\\", "/").strip()
    if not clean:
        return ""
    leaf = clean.rsplit("/", 1)[-1]
    stem = leaf.rsplit(".", 1)[0] if "." in leaf else leaf
    label = re.sub(r"[_\-]+", " ", stem).strip()
    if not label:
        parent = clean.rstrip("/").rsplit("/", 2)[-2:]
        label = " ".join(parent)
    return sanitize_retrieval_query(label) if label and label != clean else label[:MAX_RETRIEVAL_QUERY_CHARS]


def term_in_text(term: str, text: str) -> bool:
    folded = text.casefold()
    value = str(term or "").strip().casefold()
    if not value:
        return False
    if value in folded:
        return True
    if re.fullmatch(r"[\u4e00-\u9fff]{2,}", value):
        return cjk_overlap_ratio(value, folded) >= 0.72
    return False


def cjk_overlap_ratio(term: str, haystack: str) -> float:
    chars = {char for char in str(term or "") if "\u4e00" <= char <= "\u9fff"}
    if len(chars) < 4:
        return 0.0
    return sum(1 for char in chars if char in haystack) / max(len(chars), 1)


def dedupe_queries(values: list[str], *, limit: int = 6) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


def string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


__all__ = [
    "MAX_RETRIEVAL_QUERY_CHARS",
    "MAX_RETRIEVAL_QUERY_TERMS",
    "cjk_overlap_ratio",
    "coerce_query_expansion_rules",
    "dedupe_queries",
    "expand_queries",
    "is_low_signal_cjk_query_term",
    "knowledge_expansion_terms",
    "load_query_expansion_rules",
    "looks_like_path_query",
    "path_query_label",
    "path_query_terms",
    "project_map_item_matches_terms",
    "retrieval_query_terms",
    "sanitize_retrieval_queries",
    "sanitize_retrieval_query",
    "string_list",
    "term_in_text",
]
