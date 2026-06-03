from __future__ import annotations

from dataclasses import asdict, dataclass
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol
import re
import urllib.error
import urllib.parse
import urllib.request

from .config import read_runtime_env


@dataclass(frozen=True, slots=True)
class WebSearchResult:
    title: str
    url: str
    snippet: str

    def to_dict(self) -> dict:
        return asdict(self)


class WebSearchClient(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[WebSearchResult]:
        ...


class DuckDuckGoSearchClient:
    def __init__(self, *, timeout_seconds: int = 12) -> None:
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, limit: int = 5) -> list[WebSearchResult]:
        clean_query = " ".join(str(query).split())
        if not clean_query:
            return []
        url = "https://duckduckgo.com/html/?" + urllib.parse.urlencode({"q": clean_query})
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 search-agent/0.1",
                "Accept": "text/html,application/xhtml+xml",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                html = response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"web search failed: {exc}") from exc
        results = _DuckDuckGoHTMLParser().parse(html)
        return results[:limit]


def web_search_client_from_env(env_file: str | Path | None = ".env", config_file: str | Path | None = None) -> WebSearchClient | None:
    env = read_runtime_env(env_file=env_file, config_file=config_file)
    enabled = str(env.get("WEB_SEARCH_ENABLED", "")).strip().casefold()
    if enabled not in {"1", "true", "yes", "on"}:
        return None
    provider = str(env.get("WEB_SEARCH_PROVIDER", "duckduckgo")).strip().casefold()
    if provider not in {"duckduckgo", "ddg"}:
        raise RuntimeError(f"unsupported WEB_SEARCH_PROVIDER: {provider}")
    timeout = _int_env(env.get("WEB_SEARCH_TIMEOUT_SECONDS"), default=12, minimum=3, maximum=60)
    return DuckDuckGoSearchClient(timeout_seconds=timeout)


class _DuckDuckGoHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._items: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None
        self._buffer: list[str] = []

    def parse(self, html: str) -> list[WebSearchResult]:
        self.feed(html)
        self.close()
        results = []
        for item in self._items:
            title = _clean_html_text(item.get("title", ""))
            snippet = _clean_html_text(item.get("snippet", ""))
            url = _clean_result_url(item.get("url", ""))
            if title and url:
                results.append(WebSearchResult(title=title, url=url, snippet=snippet))
        return results

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = {key: value or "" for key, value in attrs}
        classes = set(attrs_dict.get("class", "").split())
        if tag == "a" and "result__a" in classes:
            self._current = {"url": attrs_dict.get("href", "")}
            self._capture = "title"
            self._buffer = []
        elif self._current is not None and tag in {"a", "div"} and "result__snippet" in classes:
            self._capture = "snippet"
            self._buffer = []

    def handle_endtag(self, tag: str) -> None:
        if self._capture == "title" and tag == "a" and self._current is not None:
            self._current["title"] = "".join(self._buffer)
            self._capture = None
            self._buffer = []
        elif self._capture == "snippet" and tag in {"a", "div"} and self._current is not None:
            self._current["snippet"] = "".join(self._buffer)
            self._capture = None
            self._buffer = []
            self._items.append(self._current)
            self._current = None

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buffer.append(data)


def _clean_result_url(url: str) -> str:
    value = unescape(url).strip()
    parsed = urllib.parse.urlparse(value)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        query = urllib.parse.parse_qs(parsed.query)
        if query.get("uddg"):
            return query["uddg"][0]
    return value


def _clean_html_text(value: str) -> str:
    return re.sub(r"\s+", " ", unescape(value)).strip()


def _int_env(value: str | None, *, default: int, minimum: int, maximum: int) -> int:
    try:
        number = int(str(value or "").strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, number))
