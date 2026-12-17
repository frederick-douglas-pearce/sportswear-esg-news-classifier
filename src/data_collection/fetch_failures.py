"""What one fetch from a news source returned, and why it failed when it did (#387, D072).

A collection client makes one fetch per query. `FetchResult` is what each client's
`search_news` returns: the parsed articles, or the class of the failure. The collector counts
failures by class in the run's stats, and a run in which every fetch failed records an error,
so it exits 2 and its `collection_runs` row is not `success`.

The classes are what a client can observe from its HTTP exchange:

- `rate_limited`: HTTP 429.
- `http_error`: any other non-success status, and a NewsData 200 whose JSON body reports an
  error (`status` other than `success`). A GDELT 200 with a plain-text error body is `parse`.
- `transport`: the request did not complete (timeout, connection refused or dropped).
- `parse`: the body could not be read as the expected shape, or every item in it failed to parse.
- `checksum`: a bulk GKG file whose md5 is not the one GDELT lists for it (#390, D074).

The bulk GKG path reuses them for file fetches: its parser (`gkg_parser.parse_gkg_file`, #390)
returns `checksum` or `parse`, and #392's download is to return `http_error` or `transport`. A
poll that finds no new file is not a fetch failure and must never count toward "every fetch
failed" (D072).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from .api_client import ArticleData

logger = logging.getLogger(__name__)


class FetchFailure(StrEnum):
    """Why one fetch from a news source returned no usable result."""

    RATE_LIMITED = "rate_limited"
    HTTP_ERROR = "http_error"
    TRANSPORT = "transport"
    PARSE = "parse"
    CHECKSUM = "checksum"


@dataclass
class FetchResult:
    """The outcome of one fetch: articles, or a failure class with a loggable detail.

    `unparseable` counts items the source returned that were dropped because they could not be
    parsed; it is set on a successful fetch and on a fetch that failed because every item was
    unparseable. `dropped` counts items a source returned that were left out by rule rather than
    as unparseable, by reason (the GKG parser's `non_web`, `no_title`, `no_brand`, #390); the API clients leave
    it empty. `status_code` is the HTTP status of a response whose status was not 200; it is
    None for a 200 whose body reports an error and for a request that got no response. Today
    only NewsData's retry rule reads it; run stats do not record it (per-source metrics: #391).
    """

    articles: list[ArticleData] = field(default_factory=list)
    next_page: str | None = None
    failure: FetchFailure | None = None
    detail: str | None = None
    status_code: int | None = None
    unparseable: int = 0
    dropped: dict[str, int] = field(default_factory=dict)


def failure_for_status(status_code: int) -> FetchFailure:
    """The class of a non-success HTTP status."""
    if status_code == 429:
        return FetchFailure.RATE_LIMITED
    return FetchFailure.HTTP_ERROR


def failure_for_request_error(exc: httpx.RequestError) -> FetchFailure:
    """The class of an httpx request error.

    A body that could not be decoded is `parse`; anything else a request can raise (timeouts,
    connection and protocol errors) is `transport`. The clients do not follow redirects, so a
    3xx arrives as a status and is `http_error`.
    """
    if isinstance(exc, httpx.DecodingError):
        return FetchFailure.PARSE
    return FetchFailure.TRANSPORT


def parse_items(
    raw_items: Iterable[Any],
    parse_one: Callable[[Any], ArticleData | None],
    source: str,
) -> tuple[list[ArticleData], int]:
    """Parse a source's items, dropping and counting those that raise or return None."""
    articles: list[ArticleData] = []
    unparseable = 0
    for raw in raw_items:
        try:
            article = parse_one(raw)
        except Exception as e:  # one bad item must not lose the rest of the fetch
            logger.warning(f"{source}: dropped an unparseable article: {type(e).__name__}: {e}")
            unparseable += 1
            continue
        if article is None:
            unparseable += 1
        else:
            articles.append(article)
    return articles, unparseable


def items_result(raw_items: list[Any], parse_one: Callable[[Any], ArticleData | None], source: str) -> FetchResult:
    """A fetch's result from its items: a `parse` failure when it returned items and none parsed."""
    articles, unparseable = parse_items(raw_items, parse_one, source)
    if raw_items and not articles:
        return FetchResult(
            failure=FetchFailure.PARSE,
            detail=f"all {len(raw_items)} items unparseable",
            unparseable=unparseable,
        )
    return FetchResult(articles=articles, unparseable=unparseable)


def log_failure(source: str, result: FetchResult) -> None:
    """One log line naming the source and the failure class."""
    logger.error(f"{source} fetch failed: {result.failure} ({result.detail})")
