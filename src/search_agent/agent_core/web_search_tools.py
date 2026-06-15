from __future__ import annotations

from typing import Any, Callable
import time

from ..web_search import WebSearchClient, WebSearchResult


def can_web_search_text(text: str, *, secret_predicate: Callable[[str], bool]) -> bool:
    lowered = text.casefold()
    if secret_predicate(text):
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


def dedupe_web_results(results: list[WebSearchResult], *, limit: int = 8) -> list[WebSearchResult]:
    deduped: list[WebSearchResult] = []
    seen: set[str] = set()
    for item in results:
        key = item.url.casefold()
        if item.url and key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped[:limit]


def web_expansion_terms(
    results: list[WebSearchResult],
    *,
    keyword_terms: Callable[[str], list[str]],
    dedupe_terms: Callable[[list[str], int], list[str]],
) -> list[str]:
    text = " ".join(f"{item.title} {item.snippet}" for item in results[:6])
    return dedupe_terms(keyword_terms(text), 24)


def web_search_for_expansion(
    client: WebSearchClient,
    question: str,
    queries: list[str],
    *,
    secret_predicate: Callable[[str], bool],
    dedupe_queries: Callable[[list[str], int], list[str]],
    keyword_terms: Callable[[str], list[str]],
) -> dict[str, Any]:
    if not can_web_search_text(question, secret_predicate=secret_predicate):
        return {"queries": [], "results": [], "terms": [], "blocked_reason": "question_may_contain_private_or_local_data"}
    search_queries = dedupe_queries([question, *queries[:2]], 2)
    results: list[WebSearchResult] = []
    errors: list[str] = []
    for query in search_queries:
        try:
            results.extend(client.search(query, limit=3))
        except Exception as exc:
            errors.append(str(exc)[:240])
    unique_results = dedupe_web_results(results)
    terms = web_expansion_terms(
        unique_results,
        keyword_terms=keyword_terms,
        dedupe_terms=dedupe_queries,
    )
    return {"queries": search_queries, "results": unique_results, "terms": terms, "errors": errors}


def run_agent_web_search_tool(
    client: WebSearchClient | None,
    question: str,
    queries: list[str],
    *,
    secret_predicate: Callable[[str], bool],
    dedupe_queries: Callable[[list[str], int], list[str]],
    web_result_preview: Callable[[WebSearchResult, int], dict[str, Any]],
) -> tuple[list[WebSearchResult], dict[str, Any]]:
    started = time.perf_counter()
    clean_queries = dedupe_queries([query.strip() for query in queries if query.strip()], 5)
    if client is None:
        return [], {
            "status": "skipped",
            "reason": "web_search_client_not_configured",
            "queries": clean_queries,
            "elapsed_ms": _elapsed_ms(started),
        }
    if not can_web_search_text(question, secret_predicate=secret_predicate):
        return [], {
            "status": "blocked",
            "blocked_reason": "question_may_contain_private_or_local_data",
            "queries": clean_queries,
            "elapsed_ms": _elapsed_ms(started),
        }
    results: list[WebSearchResult] = []
    searches: list[dict[str, Any]] = []
    for query in clean_queries:
        if not can_web_search_text(query, secret_predicate=secret_predicate):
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
                "results": [web_result_preview(item, 220) for item in query_results[:3]],
            }
        )
    unique_results = dedupe_web_results(results)
    return unique_results, {
        "status": "ok" if unique_results else "empty",
        "queries": clean_queries,
        "elapsed_ms": _elapsed_ms(started),
        "searches": searches,
        "count": len(unique_results),
        "results": [web_result_preview(item, 500) for item in unique_results[:5]],
    }


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


__all__ = [
    "can_web_search_text",
    "dedupe_web_results",
    "run_agent_web_search_tool",
    "web_expansion_terms",
    "web_search_for_expansion",
]
