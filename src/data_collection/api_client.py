"""NewsData.io API client wrapper."""

import logging
import re
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.parse import quote, urlencode

import httpx
from pydantic import BaseModel, Field

from .config import BRANDS, KEYWORDS, LANGUAGE, MAX_QUERY_LENGTH, settings
from .fetch_failures import (
    FetchFailure,
    FetchResult,
    failure_for_request_error,
    failure_for_status,
    items_result,
    log_failure,
)

logger = logging.getLogger(__name__)

# NewsData.io's latest-news endpoint, the one the newsdataapi SDK's news_api called
NEWSDATA_LATEST_URL = "https://newsdata.io/api/1/latest"

# NewsData's documented header for the API key, the method its docs recommend over the
# `apikey` query parameter (newsdata.io/documentation/api-authentication). The key is sent here
# and never in the URL, so httpx's request log, an exception's text and an error message that
# quotes the URL cannot carry it (#402).
NEWSDATA_KEY_HEADER = "X-ACCESS-KEY"

NEWSDATA_TIMEOUT_SECONDS = 30.0

# One retry, after this delay, for a fetch that failed in transport or with a 5xx; never for a
# 429 (D072). The SDK this replaces slept 1800 s between up to five tries.
NEWSDATA_RETRY_DELAY_SECONDS = 30.0


class ArticleData(BaseModel):
    """Validated article data from API response."""

    article_id: str
    title: str
    description: str | None = None
    content: str | None = None
    url: str
    image_url: str | None = None
    published_at: datetime | None = None
    source_name: str | None = None
    source_url: str | None = None
    language: str | None = None
    country: list[str] = Field(default_factory=list)
    category: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    brands_mentioned: list[str] = Field(default_factory=list)
    raw_response: dict[str, Any] = Field(default_factory=dict)


class NewsDataClient:
    """Wrapper around NewsData.io API client."""

    def __init__(
        self,
        api_key: str | None = None,
        http_client: httpx.Client | None = None,
        retry_delay: float = NEWSDATA_RETRY_DELAY_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ):
        """Tests pass an httpx client with a MockTransport, and a sleep that does not wait."""
        self.api_key = api_key or settings.newsdata_api_key
        if not self.api_key:
            raise ValueError("NewsData API key is required")
        self.client = http_client or httpx.Client(timeout=NEWSDATA_TIMEOUT_SECONDS)
        self.retry_delay = retry_delay
        self._sleep = sleep
        self.api_calls_made = 0

    def _extract_brands(self, text: str) -> list[str]:
        """Extract mentioned brands from article text using word boundary matching.

        This prevents false positives like:
        - 'Anta' matching 'Santa' or 'Himanta'
        - 'ASICS' matching 'basic'
        """
        if not text:
            return []
        text_lower = text.lower()
        found_brands = []
        for brand in BRANDS:
            pattern = r"\b" + re.escape(brand.lower()) + r"\b"
            if re.search(pattern, text_lower):
                found_brands.append(brand)
        return found_brands

    def _parse_article(self, raw: dict[str, Any]) -> ArticleData | None:
        """Parse raw API response into validated ArticleData; None for an item with no link or title."""
        if not raw.get("link") or not raw.get("title"):
            return None
        combined_text = f"{raw.get('title', '')} {raw.get('description', '')} {raw.get('content', '')}"
        brands = self._extract_brands(combined_text)

        pub_date = None
        if raw.get("pubDate"):
            try:
                pub_date = datetime.fromisoformat(raw["pubDate"].replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                pass

        return ArticleData(
            article_id=raw.get("article_id", ""),
            title=raw.get("title", ""),
            description=raw.get("description"),
            content=raw.get("content"),
            url=raw.get("link", ""),
            image_url=raw.get("image_url"),
            published_at=pub_date,
            source_name=raw.get("source_name"),
            source_url=raw.get("source_url"),
            language=raw.get("language"),
            country=raw.get("country") or [],
            category=raw.get("category") or [],
            keywords=raw.get("keywords") or [],
            brands_mentioned=brands,
            raw_response=raw,
        )

    def search_news(
        self,
        query: str,
        category: str | None = None,
        language: str = LANGUAGE,
        page: str | None = None,
    ) -> FetchResult:
        """
        Search for news articles: one fetch, retried once on a transport failure or a 5xx.

        A fetch counts once in api_calls_made (and so against --max-calls) whether or not it is
        retried, so it can make up to two HTTP requests (D072).

        Returns:
            The fetch's FetchResult: its articles and next_page token, or the failure's class.
            An httpx request error, an unreadable or wrongly shaped body, and an item that fails
            to parse are classified or counted; any other exception propagates.
        """
        params = {"q": query, "language": language}
        if category is not None:
            params["category"] = category
        if page is not None:
            params["page"] = page

        self.api_calls_made += 1
        result = self._fetch(params)
        if result.failure is not None and self._retryable(result):
            logger.warning(
                f"newsdata fetch failed: {result.failure} ({result.detail}); "
                f"retrying once in {self.retry_delay:g}s"
            )
            self._sleep(self.retry_delay)
            result = self._fetch(params)
            result.retried = True
        if result.failure is not None:
            log_failure("newsdata", result)
        return result

    @staticmethod
    def _retryable(result: FetchResult) -> bool:
        """A transport failure or a 5xx; never a 429 (D072)."""
        if result.failure is FetchFailure.TRANSPORT:
            return True
        return result.status_code is not None and 500 <= result.status_code < 600

    def _fetch(self, params: dict[str, str]) -> FetchResult:
        """One GET and its classification.

        The API key travels in the X-ACCESS-KEY header, not the URL (#402), so httpx's INFO
        request line, which logs the URL, does not carry it. httpx does not log request headers.
        Nothing here logs an httpx exception's text or calls raise_for_status (whose message holds
        the URL) all the same; _api_error still redacts a key NewsData echoes in an error body.

        The query is encoded as the newsdataapi SDK encoded it, a space as %20 (httpx's params=
        would write +).
        """
        url = f"{NEWSDATA_LATEST_URL}?{urlencode(params, quote_via=quote)}"
        try:
            response = self.client.get(url, headers={NEWSDATA_KEY_HEADER: self.api_key})
        except httpx.RequestError as e:
            return FetchResult(failure=failure_for_request_error(e), detail=type(e).__name__)

        if response.status_code != 200:
            return FetchResult(
                failure=failure_for_status(response.status_code),
                detail=f"HTTP {response.status_code}{self._api_error(response)}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError:
            return FetchResult(failure=FetchFailure.PARSE, detail="body is not JSON")

        if not isinstance(data, dict):
            return FetchResult(failure=FetchFailure.PARSE, detail=f"body is a {type(data).__name__}, not an object")

        if data.get("status") != "success":
            return FetchResult(failure=FetchFailure.HTTP_ERROR, detail=f"HTTP 200{self._api_error(response)}")

        raw_articles = data.get("results")
        if not isinstance(raw_articles, list):
            return FetchResult(
                failure=FetchFailure.PARSE,
                detail=f"results is a {type(raw_articles).__name__}, not a list",
            )

        result = items_result(raw_articles, self._parse_article, "newsdata")
        if result.failure is None:
            next_page = data.get("nextPage")
            result.next_page = next_page if isinstance(next_page, str) else None
        return result

    def _api_error(self, response: httpx.Response) -> str:
        """NewsData's own error code and message from an error body, the key redacted if echoed."""
        try:
            results = response.json().get("results")
        except (ValueError, AttributeError):
            return ""
        if not isinstance(results, dict):
            return ""
        code = results.get("code")
        message = results.get("message")
        parts = [str(p) for p in (code, message) if p]
        text = " ".join(parts).replace(self.api_key, "<apikey>")
        return f": {text}" if parts else ""

    def _group_brands_for_query(self, keyword: str | None = None) -> list[str]:
        """
        Group brands using OR to maximize coverage per query while staying under limit.

        Args:
            keyword: Optional keyword to append to brand groups. If None, returns brand-only queries.

        Returns:
            List of query strings like "(Nike OR Adidas OR Puma) keyword" or "Nike OR Adidas OR Puma"
        """
        queries = []
        current_brands: list[str] = []

        if keyword:
            # Reserve space for: "(" + ") " + keyword
            overhead = 3 + len(keyword)
        else:
            # No keyword, no overhead needed
            overhead = 0

        for brand in BRANDS:
            # Calculate what the query would look like with this brand added
            test_brands = current_brands + [brand]
            brand_part = " OR ".join(test_brands)
            query_len = len(brand_part) + overhead

            if query_len <= MAX_QUERY_LENGTH:
                current_brands.append(brand)
            else:
                # Save current group and start new one
                if current_brands:
                    brand_part = " OR ".join(current_brands)
                    if keyword:
                        queries.append(f"({brand_part}) {keyword}")
                    else:
                        queries.append(brand_part)
                current_brands = [brand]

        # Don't forget the last group
        if current_brands:
            brand_part = " OR ".join(current_brands)
            if keyword:
                queries.append(f"({brand_part}) {keyword}")
            else:
                queries.append(brand_part)

        return queries

    def generate_search_queries(self, brand_only: bool = True) -> list[tuple[str, str | None]]:
        """
        Generate optimized queries combining multiple brands per API call.

        Args:
            brand_only: If True, generate queries with only brand names (no keywords).
                       If False, generate queries combining brands with keywords.

        Strategy:
        1. Group brands using OR operators to maximize coverage per query
        2. All queries stay under MAX_QUERY_LENGTH (100 chars for free tier)
        3. No category filtering to maximize results

        Returns list of tuples: (search_query, category_or_none)
        """
        queries = []

        if brand_only:
            # Generate brand-only queries (no keywords)
            grouped_queries = self._group_brands_for_query(keyword=None)
            for query in grouped_queries:
                queries.append((query, None))
        else:
            # Generate grouped brand queries for each keyword
            for keyword in KEYWORDS:
                grouped_queries = self._group_brands_for_query(keyword)
                for query in grouped_queries:
                    queries.append((query, None))

        return queries

    def get_remaining_calls(self, max_calls: int | None = None) -> int:
        """Get number of API calls remaining for the day."""
        max_calls = max_calls or settings.max_api_calls_per_day
        return max(0, max_calls - self.api_calls_made)
