from search_agent.agent_core.web_search_tools import (
    can_web_search_text,
    dedupe_web_results,
    run_agent_web_search_tool,
    web_expansion_terms,
    web_search_for_expansion,
)
from search_agent.web_search import WebSearchResult


class FakeWebClient:
    def __init__(self, *, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, *, limit: int = 5) -> list[WebSearchResult]:
        self.queries.append((query, limit))
        if self.fail_on and self.fail_on in query:
            raise RuntimeError("boom")
        return [
            WebSearchResult(title=f"{query} title", url=f"https://example.com/{query}", snippet=f"{query} snippet"),
            WebSearchResult(title="Duplicate", url="https://example.com/shared", snippet="shared snippet"),
        ][:limit]


def _not_secret(value: str) -> bool:
    return "sk-" in value


def _dedupe(values: list[str], limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


def _keyword_terms(value: str) -> list[str]:
    return [item for item in value.replace("/", " ").split() if len(item) >= 3]


def _preview(item: WebSearchResult, max_text: int) -> dict[str, str]:
    return {"title": item.title, "url": item.url, "snippet": item.snippet[:max_text]}


def test_can_web_search_text_blocks_private_and_secret_content() -> None:
    assert can_web_search_text("public robot term", secret_predicate=_not_secret) is True
    assert can_web_search_text("my api key sk-test", secret_predicate=_not_secret) is False
    assert can_web_search_text("帮我记一下我的 token", secret_predicate=_not_secret) is False


def test_dedupe_web_results_keeps_first_url_and_limit() -> None:
    results = [
        WebSearchResult("A", "https://example.com/a", "a"),
        WebSearchResult("A2", "https://example.com/a", "a2"),
        WebSearchResult("B", "https://example.com/b", "b"),
    ]

    deduped = dedupe_web_results(results, limit=1)

    assert deduped == [results[0]]


def test_web_search_for_expansion_blocks_private_question_and_extracts_terms() -> None:
    blocked = web_search_for_expansion(
        FakeWebClient(),
        "我的 token 是什么",
        ["token"],
        secret_predicate=_not_secret,
        dedupe_queries=_dedupe,
        keyword_terms=_keyword_terms,
    )
    assert blocked["blocked_reason"] == "question_may_contain_private_or_local_data"

    client = FakeWebClient(fail_on="bad")
    result = web_search_for_expansion(
        client,
        "public topic",
        ["bad query", "public topic"],
        secret_predicate=_not_secret,
        dedupe_queries=_dedupe,
        keyword_terms=_keyword_terms,
    )

    assert client.queries == [("public topic", 3), ("bad query", 3)]
    assert result["errors"] == ["boom"]
    assert result["results"]
    assert "public" in result["terms"]


def test_web_expansion_terms_uses_injected_keyword_extractor() -> None:
    terms = web_expansion_terms(
        [WebSearchResult("Alpha Beta", "https://example.com", "Gamma")],
        keyword_terms=_keyword_terms,
        dedupe_terms=_dedupe,
    )

    assert terms == ["Alpha", "Beta", "Gamma"]


def test_run_agent_web_search_tool_reports_skipped_blocked_errors_and_success() -> None:
    skipped_results, skipped = run_agent_web_search_tool(
        None,
        "public topic",
        ["alpha"],
        secret_predicate=_not_secret,
        dedupe_queries=_dedupe,
        web_result_preview=_preview,
    )
    assert skipped_results == []
    assert skipped["status"] == "skipped"

    blocked_results, blocked = run_agent_web_search_tool(
        FakeWebClient(),
        "我的密码",
        ["alpha"],
        secret_predicate=_not_secret,
        dedupe_queries=_dedupe,
        web_result_preview=_preview,
    )
    assert blocked_results == []
    assert blocked["status"] == "blocked"

    client = FakeWebClient(fail_on="bad")
    results, summary = run_agent_web_search_tool(
        client,
        "public topic",
        ["alpha", "bad query", "我的 token"],
        secret_predicate=_not_secret,
        dedupe_queries=_dedupe,
        web_result_preview=_preview,
    )

    assert [query for query, _limit in client.queries] == ["alpha", "bad query"]
    assert results
    assert summary["status"] == "ok"
    assert summary["searches"][1]["status"] == "error"
    assert summary["searches"][2]["status"] == "blocked"
