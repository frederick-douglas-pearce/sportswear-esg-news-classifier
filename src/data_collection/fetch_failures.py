"""What one fetch from a news source returned, and why it failed when it did (#387, D072).

A NewsData fetch is one query and a bulk GDELT fetch is one GKG file. `NewsDataClient.search_news`
and `gkg_parser.parse_gkg_file` return a `FetchResult`: the parsed articles, or the class of the
failure. `GkgFeed.download` returns a `Download`: the file's bytes, or a `FetchResult` in its
`failure`. The collector counts
failures by class in the run's stats, and a run in which every fetch failed records an error,
so it exits 2 and its `collection_runs` row is not `success`.

The classes are what a client can observe from its HTTP exchange:

- `rate_limited`: HTTP 429.
- `http_error`: any other non-success status, and a NewsData 200 whose JSON body reports an
  error (`status` other than `success`).
- `transport`: the request did not complete (timeout, connection refused or dropped).
- `parse`: the body could not be read as the expected shape, or every item in it failed to parse.
- `checksum`: a bulk GKG file whose md5 is not the one GDELT lists for it (#390, D074).

The bulk GKG path reuses them for file fetches: its parser (`gkg_parser.parse_gkg_file`, #390)
returns `checksum` or `parse`, and its download (`gkg_feed.GkgFeed.download`, #392) returns
`rate_limited`, `http_error` or `transport`, never `parse`. A poll that finds no new file is not a fetch failure and must never
count toward "every fetch failed" (D072); a file list that cannot be read is a run error, not a
fetch (D076 §4).

A collection run records one source's fetches (#391, D075): `SourceRunMetrics.record` turns each
`FetchResult` into the run's counts, which `collection_runs` stores beside the run's `source` and
`run_mode`. `SOURCE_UNITS` is the run-source vocabulary and each source's fetch unit. A run's
source names the fetch path, and the caller creating the run passes it: `collect_daily_news`
writes `NewsCollector.source` (`newsdata`), and a run on the bulk path passes `gdelt_gkg` (#392).
It is a different field from an article's provenance (D074 §2), though the bulk path spells both
`GKG_SOURCE`.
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

# The bulk GKG path's name, as a run's source and as a stored row's raw_response["source"]
# (gkg_parser re-exports it)
GKG_SOURCE = "gdelt_gkg"

# Each run source and what one of its fetches is: `newsdata` makes calls, `gdelt_gkg` reads files
# (D075 §3). `gdelt` is the DOC API, deleted in #393 (D077): kept because stored collection_runs
# rows name it; no collector writes it now, though create_collection_run still accepts it
SOURCE_UNITS: dict[str, str] = {
    "newsdata": "call",
    "gdelt": "call",
    GKG_SOURCE: "file",
}

# A backfill run reads past news, so it is not part of a live source's record of health (D075 §6)
RUN_MODES = ("live", "backfill")


def fetch_unit(source: str) -> str:
    """The fetch unit of a run source; a ValueError names a source outside the vocabulary."""
    try:
        return SOURCE_UNITS[source]
    except KeyError:
        raise ValueError(f"unknown collection source {source!r}; expected one of {sorted(SOURCE_UNITS)}") from None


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
    None for a 200 whose body reports an error and for a request that got no response. Only
    NewsData's retry rule reads it; run stats do not record it. `retried` is True on the final
    result of a fetch that was retried (NewsData, D072 §2): with no failure, the retry recovered.
    """

    articles: list[ArticleData] = field(default_factory=list)
    next_page: str | None = None
    failure: FetchFailure | None = None
    detail: str | None = None
    status_code: int | None = None
    unparseable: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    retried: bool = False


@dataclass
class SourceRunMetrics:
    """One run's fetches from its source, counted from their results (#391, D075 §4).

    Each fetch is recorded once, retried or not, so `succeeded + sum(failures.values())` is
    `attempted` and `recovered <= retried <= attempted`. `returned` counts the articles successful
    fetches returned, before the collector's filters; `unparseable` and `dropped` are summed from
    every result (a fetch that failed because none of its items parsed still reports them).
    A fetch that raised returned no result, so it is not recorded: the run ends with status
    `failed`, its exception, then any errors recorded before it, in `error_message` (D075 §4 as
    amended by D076).
    """

    attempted: int = 0
    succeeded: int = 0
    failures: dict[str, int] = field(default_factory=dict)
    retried: int = 0
    recovered: int = 0
    returned: int = 0
    unparseable: int = 0
    dropped: dict[str, int] = field(default_factory=dict)

    def record(self, result: FetchResult) -> None:
        """Count one fetch's result."""
        self.attempted += 1
        self.unparseable += result.unparseable
        for reason, n in result.dropped.items():
            self.dropped[reason] = self.dropped.get(reason, 0) + n
        if result.retried:
            self.retried += 1
        if result.failure is None:
            self.succeeded += 1
            self.returned += len(result.articles)
            if result.retried:
                self.recovered += 1
        else:
            self.failures[result.failure.value] = self.failures.get(result.failure.value, 0) + 1

    @property
    def failed(self) -> int:
        """Fetches that returned no usable result."""
        return self.attempted - self.succeeded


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
