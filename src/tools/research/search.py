"""Lazy Tavily search and extract adapter."""

from dataclasses import dataclass
from typing import Any

from langchain_tavily import TavilyExtract, TavilySearch


@dataclass(frozen=True)
class SearchResult:
    """Normalized Tavily search result."""

    url: str
    title: str
    content: str
    score: float = 0.0


def _normalize_search_results(raw: Any) -> list[SearchResult]:
    """Normalize dict/list/string responses returned by TavilySearch."""
    items: list[Any]
    if isinstance(raw, dict):
        items = raw.get("results") or []
    elif isinstance(raw, list):
        items = raw
    else:
        return []

    results: list[SearchResult] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        title = str(item.get("title") or url).strip()
        content = str(item.get("content") or item.get("snippet") or "").strip()
        raw_score = item.get("score")
        try:
            score = float(raw_score) if raw_score is not None else 0.0
        except (TypeError, ValueError):
            score = 0.0
        results.append(SearchResult(url=url, title=title, content=content, score=score))
    return results


def _normalize_extract_results(raw: Any) -> dict[str, str]:
    """Normalize dict/list responses returned by TavilyExtract into {url: raw_content}."""
    items: list[Any]
    if isinstance(raw, dict):
        items = raw.get("results") or []
    elif isinstance(raw, list):
        items = raw
    else:
        return {}

    extracted: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        content = str(item.get("raw_content") or item.get("content") or "").strip()
        if url and content:
            extracted[url] = content
    return extracted


class TavilyClient:
    """Thin wrapper that constructs Tavily tools lazily on first network call."""

    def __init__(
        self,
        max_results: int = 4,
        search_depth: str = "basic",
        extract_depth: str = "basic",
        search_tool: Any | None = None,
        extract_tool: Any | None = None,
    ) -> None:
        self._max_results = max_results
        self._search_depth = search_depth
        self._extract_depth = extract_depth
        self._search_tool = search_tool
        self._extract_tool = extract_tool

    def _get_search_tool(self) -> Any:
        if self._search_tool is None:
            self._search_tool = TavilySearch(
                max_results=self._max_results,
                search_depth=self._search_depth,
                include_answer=True,
            )
        return self._search_tool

    def _get_extract_tool(self) -> Any:
        if self._extract_tool is None:
            self._extract_tool = TavilyExtract(
                extract_depth=self._extract_depth,
            )
        return self._extract_tool

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        """Search Tavily for a query and return normalized results."""
        tool = self._get_search_tool()
        payload: dict[str, Any] = {"query": query}
        raw = tool.invoke(payload)
        results = _normalize_search_results(raw)
        limit = max_results if max_results is not None else self._max_results
        return results[: max(1, limit)]

    def extract(self, urls: list[str]) -> dict[str, str]:
        """Extract page content for up to a few URLs via TavilyExtract."""
        cleaned = [u.strip() for u in urls if u and u.strip()]
        if not cleaned:
            return {}
        tool = self._get_extract_tool()
        raw = tool.invoke({"urls": cleaned})
        return _normalize_extract_results(raw)
