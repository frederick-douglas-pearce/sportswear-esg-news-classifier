"""Main collection orchestrator for ESG news data."""

import logging
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlparse

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .api_client import ArticleData, NewsDataClient
from .config import BLOCKED_DOMAINS, settings
from .database import Database, db
from .fetch_failures import SourceRunMetrics, fetch_unit
from .models import CollectionRun
from .text_normalize import stored_title
from .scraper import ArticleScraper

logger = logging.getLogger(__name__)


def normalize_title(title: str | None) -> str:
    """The in-run title dedup key: the title as a row stores it (`stored_title`), lowercased (#412).

    Built from the text `Database.upsert_article` checks, so in-run and stored dedup agree up to
    lowercasing: Python's `lower()` and PostgreSQL's can disagree on a few characters (final sigma,
    dotted capital I, the server's locale). A pair Python lowercases alike and PostgreSQL does not
    differs in case alone and is dropped here; a pair PostgreSQL lowercases alike and Python does
    not passes here and is found by the database check, which is authoritative. An empty key (no
    title, or one empty or whitespace-only once normalized) is not deduplicated in-run
    (`filter_articles` skips it); the database check refuses a second such title.
    """
    return (stored_title(title) or "").lower()


def is_blocked_domain(url: str | None, source_url: str | None) -> bool:
    """Check if URL or source is from a blocked domain.

    Args:
        url: Article URL
        source_url: Source domain URL from API

    Returns:
        True if domain is in BLOCKED_DOMAINS
    """
    if not BLOCKED_DOMAINS:
        return False

    # Check source_url first (most reliable)
    if source_url:
        source_lower = source_url.lower()
        for blocked in BLOCKED_DOMAINS:
            if blocked.lower() in source_lower:
                return True

    # Also check the article URL
    if url:
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            for blocked in BLOCKED_DOMAINS:
                if blocked.lower() in domain:
                    return True
        except Exception:
            pass

    return False


@dataclass
class CollectionStats:
    """Statistics from a collection run.

    The run's fetches are counted once, in `metrics` (#391, D075); `api_calls`, `fetch_failures`
    and `articles_unparseable` read from it.
    """

    articles_fetched: int = 0  # Rows inserted as new (a dry run: articles it would have saved)
    articles_duplicates: int = 0
    articles_duplicate_title: int = 0  # Same title from different sources
    articles_no_brand: int = 0  # Filtered out - no tracked brand mentioned
    articles_blocked_domain: int = 0  # Filtered out - from blocked source
    articles_scraped: int = 0
    articles_scrape_failed: int = 0
    metrics: SourceRunMetrics = field(default_factory=SourceRunMetrics)
    errors: list[str] = field(default_factory=list)

    @property
    def api_calls(self) -> int:
        """This run's fetches (a retried fetch counts once)."""
        return self.metrics.attempted

    @property
    def fetch_failures(self) -> dict[str, int]:
        """Failed fetches by FetchFailure value (#387, D072)."""
        return self.metrics.failures

    @property
    def articles_unparseable(self) -> int:
        """Articles a source returned that could not be parsed."""
        return self.metrics.unparseable


# How many of a run's errors collection_runs.error_message holds
ERROR_MESSAGE_MAX_ERRORS = 5


def error_message_for(errors: list[str]) -> str | None:
    """The run's errors for collection_runs.error_message, capped; None when there are none."""
    if not errors:
        return None
    shown = "; ".join(errors[:ERROR_MESSAGE_MAX_ERRORS])
    hidden = len(errors) - ERROR_MESSAGE_MAX_ERRORS
    return f"{shown} (+{hidden} more)" if hidden > 0 else shown


# How a run's log and errors name its source's fetch unit (fetch_failures.SOURCE_UNITS): no fetch
# made, and many
_UNIT_WORDS = {"call": ("no API call was made", "calls"), "file": ("no file was read", "files")}


def all_fetches_failed_error(source: str, metrics: SourceRunMetrics) -> str:
    """The error a run records when every one of its source's fetches failed.

    Its prefix names the source, which collection_runs.source also records (#391); the unit is
    the source's (calls or files, #392).
    """
    breakdown = ", ".join(f"{cls}={n}" for cls, n in sorted(metrics.failures.items()))
    return f"{source}: all {metrics.attempted} {_UNIT_WORDS[fetch_unit(source)][1]} failed ({breakdown})"


def no_fetch_message(source: str) -> str:
    """The message a run logs when it made no fetch of its source."""
    return f"{source}: {_UNIT_WORDS[fetch_unit(source)][0]} this run"


@dataclass
class FilterCounts:
    """What `filter_articles` left out of one batch, by reason."""

    duplicate_id: int = 0
    duplicate_title: int = 0
    no_brand: int = 0
    blocked_domain: int = 0

    def add_to(self, stats: CollectionStats) -> None:
        stats.articles_duplicates += self.duplicate_id
        stats.articles_duplicate_title += self.duplicate_title
        stats.articles_no_brand += self.no_brand
        stats.articles_blocked_domain += self.blocked_domain


def filter_articles(
    articles: list[ArticleData], seen_ids: set[str], seen_titles: set[str]
) -> tuple[list[ArticleData], FilterCounts]:
    """The articles of one batch the collector would save, and what it left out.

    In order: an id or a normalized title already seen this run, no tracked brand, a blocked
    domain. Adds the ids and titles it keeps to `seen_ids` and `seen_titles`; a caller that may
    roll the batch back passes copies and keeps them only once the batch has committed (the bulk
    path's `GkgCollector._read`, D076 amendment §6).
    Touches no database and no stats: the caller adds the counts.
    """
    counts = FilterCounts()
    allowed = []
    for article in articles:
        if article.article_id in seen_ids:
            counts.duplicate_id += 1
            continue
        seen_ids.add(article.article_id)
        normalized = normalize_title(article.title)
        if normalized and normalized in seen_titles:
            counts.duplicate_title += 1
            continue
        if normalized:
            seen_titles.add(normalized)
        if not article.brands_mentioned:
            counts.no_brand += 1
        elif is_blocked_domain(article.url, article.source_url):
            counts.blocked_domain += 1
            logger.debug(f"Blocked domain: {article.source_url or article.url}")
        else:
            allowed.append(article)
    return allowed, counts


def save_articles(
    database: Database,
    session: Session,
    articles: list[ArticleData],
    on_error: Callable[[ArticleData, Exception], None] | None = None,
) -> dict[str, int]:
    """Upsert `articles` in `session`, which the caller commits; the counts by upsert status.

    Each upsert runs in its own savepoint. One that violates a unique index (an id or a title
    stored meanwhile by another run, which `upsert_article`'s own checks cannot see) is rolled
    back to its savepoint and counted as the duplicate the index names, so the batch goes on (D076
    amendment §3 and its #412 amendment). Any other exception, another integrity error (NOT NULL,
    CHECK, foreign key) included, is rolled back to its savepoint too and goes to
    `on_error`, the rest still saved, or, with no handler, propagates, so the caller can roll the
    whole batch back (D076 §3). The caller adds the counts to its stats only once its session has
    committed (D075 §10).
    """
    saved = {"new": 0, "duplicate_id": 0, "duplicate_title": 0}
    for article_data in articles:
        savepoint = session.begin_nested()
        try:
            _, status = database.upsert_article(session, article_data)
        except IntegrityError as e:
            savepoint.rollback()
            if not is_unique_violation(e):
                if on_error is None:
                    raise
                on_error(article_data, e)
                continue
            status = duplicate_status(e)
            logger.info(f"Article {article_data.article_id} conflicts with a stored row ({status}); counted as a duplicate")
        except Exception as e:
            savepoint.rollback()
            if on_error is None:
                raise
            on_error(article_data, e)
            continue
        else:
            savepoint.commit()
        if status in saved:
            saved[status] += 1
    return saved


# PostgreSQL's SQLSTATE for a unique violation
UNIQUE_VIOLATION = "23505"


def is_unique_violation(error: IntegrityError) -> bool:
    """Whether an integrity error is a unique-index violation, the one kind that means a duplicate."""
    return getattr(error.orig, "pgcode", None) == UNIQUE_VIOLATION


def duplicate_status(error: IntegrityError) -> str:
    """The duplicate a unique violation stands for: a title index's is `duplicate_title`, any other `duplicate_id`."""
    constraint = getattr(getattr(error.orig, "diag", None), "constraint_name", None) or ""
    return "duplicate_title" if "title" in constraint else "duplicate_id"


def add_saved(stats: CollectionStats, saved: dict[str, int]) -> None:
    """Count a committed batch's upserts into the run's stats."""
    stats.articles_fetched += saved["new"]
    stats.articles_duplicates += saved["duplicate_id"]
    stats.articles_duplicate_title += saved["duplicate_title"]


def scrape_pending(
    database: Database,
    scraper: ArticleScraper,
    limit: int = 100,
    dry_run: bool = False,
    stats: CollectionStats | None = None,
) -> CollectionStats:
    """Scrape full content for pending articles, newest published first (`newest_published_first`), from every source.

    The pending rows are read in one session and each article's update is written and committed
    in a session of its own, counted into the stats once that commit succeeds (D075 §10, per
    article). A run stopped mid-phase, as the bulk cron's wall clock stops one (D077), keeps every
    scrape committed before it, and no scrape holds row locks across the phase.

    The pending list is not claimed, so two phases running at once (a run refused the live lock
    still scrapes) can both scrape an article. `update_article_content` writes only a row still
    pending, so the first committed write wins; a later one writes nothing and is counted as
    neither scraped nor failed, only logged (D077).
    """
    stats = stats if stats is not None else CollectionStats()

    # Plain values, read while the session is open: its rows expire when it commits
    with database.get_session() as session:
        pending = [
            (article.article_id, article.url, list(article.brands_mentioned or []))
            for article in database.get_articles_pending_scrape(session, limit=limit)
        ]
    logger.info(f"Found {len(pending)} articles pending scrape")

    for article_id, url, expected_brands in pending:
        logger.debug(f"Scraping: {url}")

        if dry_run:
            logger.info(f"[DRY RUN] Would scrape: {url}")
            stats.articles_scraped += 1
            continue

        # Expected brands are passed for validation
        result = scraper.scrape_with_delay(url, expected_brands)

        with database.get_session() as session:
            if result.success:
                written = database.update_article_content(session, article_id, result.content, "success")
            else:
                # result.content is None except for a scrape skipped because the content
                # names none of the article's brands outside a cookie notice (#227, #273):
                # stored, so the row could be re-checked without a re-fetch if the brand
                # patterns widen (no tool does yet)
                written = database.update_article_content(
                    session, article_id, result.content, result.status, result.error
                )
        if not written:
            logger.info(f"Article {article_id} was no longer pending scrape; another scrape's result was kept")
        elif result.success:
            stats.articles_scraped += 1
        else:
            stats.articles_scrape_failed += 1

    scraper_stats = scraper.get_stats()
    logger.info(
        f"Scraping complete: {stats.articles_scraped} success, "
        f"{stats.articles_scrape_failed} failed, "
        f"{scraper_stats.get('brand_validation_warnings', 0)} brand validation warnings"
    )
    return stats


def run_lifecycle(
    database: Database,
    *,
    source: str,
    run_mode: str,
    dry_run: bool,
    body: Callable[[CollectionStats, object | None], None],
) -> CollectionStats:
    """Run `body` as one collection run of `source`, recorded in collection_runs.

    Creates the run's row with its source and mode (none on a dry run, D075 §11), calls
    `body(stats, run_id)`, and completes the row: `success`, or `partial` when the body recorded
    errors, or `failed` with the exception's text followed by any errors recorded before it,
    writing the counts reached, before re-raising (D075 §10). Both collectors call it, each passing its own source (D076 §6).
    """
    database.init_db()

    run_id = None
    if not dry_run:
        with database.get_session() as session:
            run = database.create_collection_run(session, source=source, run_mode=run_mode)
            run_id = run.id

    stats = CollectionStats()
    try:
        body(stats, run_id)
        status = "success" if not stats.errors else "partial"
        if run_id is not None:
            complete_run(database, run_id, stats, status=status, error_message=error_message_for(stats.errors))
        logger.info(f"Collection run complete: {stats}")
        return stats
    except Exception as e:
        logger.error(f"Collection failed: {e}")
        if run_id is not None:
            # The exception first, then any errors the run had recorded before it raised
            complete_run(database, run_id, stats, status="failed", error_message=error_message_for([str(e), *stats.errors]))
        raise


def complete_run(database: Database, run_id, stats: CollectionStats, status: str, error_message: str | None) -> None:
    """Write the run's stats and status to its collection_runs row."""
    with database.get_session() as session:
        run = session.get(CollectionRun, run_id)
        if run:
            database.complete_collection_run(
                session,
                run,
                metrics=stats.metrics,
                articles_fetched=stats.articles_fetched,
                articles_duplicates=stats.articles_duplicates,
                articles_scraped=stats.articles_scraped,
                articles_scrape_failed=stats.articles_scrape_failed,
                status=status,
                error_message=error_message,
            )


class NewsCollector:
    """Orchestrates NewsData.io collection and scraping (GDELT is `gkg_collector.GkgCollector`)."""

    # The run source this collector records (fetch_failures.SOURCE_UNITS)
    source = "newsdata"

    def __init__(
        self,
        database: Database | None = None,
        api_client: NewsDataClient | None = None,
        scraper: ArticleScraper | None = None,
    ):
        self.db = database or db
        self.api_client = api_client if api_client is not None else NewsDataClient()
        self.scraper = scraper or ArticleScraper()

    def collect_from_api(
        self,
        max_calls: int | None = None,
        dry_run: bool = False,
        brand_only: bool = True,
        stats: CollectionStats | None = None,
    ) -> CollectionStats:
        """
        Phase 1: Collect article metadata from the NewsData.io API.

        Args:
            max_calls: Maximum API calls to make (default: from settings)
            dry_run: If True, don't save to database
            brand_only: If True, search only by brand names (no keywords)
            stats: The run's stats, counted into as the phase goes, so a caller holding them
                still has the counts reached when this raises (default: new stats)

        Returns:
            CollectionStats with results
        """
        max_calls = max_calls or settings.max_api_calls_per_day
        stats = stats if stats is not None else CollectionStats()
        # This run's fetches are counted in stats.metrics; the client's api_calls_made, which
        # the max_calls check reads, is cumulative over the client's life
        metrics = stats.metrics

        # In-memory deduplication to track articles seen this run
        seen_article_ids: set[str] = set()
        seen_titles: set[str] = set()

        queries = self.api_client.generate_search_queries(brand_only=brand_only)
        random.shuffle(queries)

        logger.info(f"Starting {self.source.upper()} collection with {len(queries)} queries, max {max_calls} calls")

        for query, category in queries:
            if self.api_client.api_calls_made >= max_calls:
                logger.info(f"Reached max API calls ({max_calls})")
                break

            logger.debug(f"Searching: {query}")

            result = self.api_client.search_news(query, category=category)

            metrics.record(result)
            if result.failure is not None:
                continue

            articles = result.articles
            if not articles:
                continue

            allowed_articles, counts = filter_articles(articles, seen_article_ids, seen_titles)
            counts.add_to(stats)

            if dry_run:
                stats.articles_fetched += len(allowed_articles)
                if allowed_articles or counts.no_brand or counts.blocked_domain:
                    logger.info(
                        f"[DRY RUN] Would save {len(allowed_articles)} articles "
                        f"({counts.duplicate_id} dup ID, {counts.duplicate_title} dup title, "
                        f"{counts.no_brand} no brand, {counts.blocked_domain} blocked)"
                    )
                continue

            def record_error(article_data, e):
                error_msg = f"Failed to save article {article_data.article_id}: {e}"
                logger.warning(error_msg)
                stats.errors.append(error_msg)

            # Counted into the stats only once the session has committed: a commit that fails
            # rolls back every insert it held, and a run that raises writes the counts it
            # reached (D075 §10)
            with self.db.get_session() as session:
                saved = save_articles(self.db, session, allowed_articles, on_error=record_error)
            add_saved(stats, saved)

        if metrics.attempted == 0:
            logger.warning(no_fetch_message(self.source))
        elif metrics.failed == metrics.attempted:
            error_msg = all_fetches_failed_error(self.source, metrics)
            logger.error(error_msg)
            stats.errors.append(error_msg)

        logger.info(
            f"API collection complete: {stats.api_calls} calls, "
            f"{stats.articles_fetched} new, {stats.articles_duplicates} dup ID, "
            f"{stats.articles_duplicate_title} dup title, {stats.articles_no_brand} no brand, "
            f"{stats.articles_blocked_domain} blocked, {metrics.failed} failed calls {stats.fetch_failures}, "
            f"{metrics.retried} retried ({metrics.recovered} recovered), "
            f"{stats.articles_unparseable} unparseable"
        )
        return stats

    def scrape_pending_articles(
        self,
        limit: int = 100,
        dry_run: bool = False,
        stats: CollectionStats | None = None,
    ) -> CollectionStats:
        """
        Phase 2: Scrape full content for pending articles.

        Args:
            limit: Maximum articles to scrape
            dry_run: If True, don't save to database
            stats: The run's stats, counted into as each article's update commits
                (default: new stats)

        Returns:
            CollectionStats with results
        """
        return scrape_pending(self.db, self.scraper, limit=limit, dry_run=dry_run, stats=stats)

    def collect_daily_news(
        self,
        max_calls: int | None = None,
        scrape_limit: int = 100,
        dry_run: bool = False,
        brand_only: bool = True,
    ) -> CollectionStats:
        """
        Run full daily collection: API fetch + scraping.

        Args:
            max_calls: Maximum API calls
            scrape_limit: Maximum articles to scrape
            dry_run: If True, don't save to database
            brand_only: If True, search only by brand names (no keywords)

        A NewsData run reads recent news, so its collection_runs row is a `live` run (D075 §6,
        amended by D077). A dry run writes no collection_runs row (D075 §11). A run that raises
        records the counts it reached, with status `failed`.

        Returns:
            Combined CollectionStats
        """
        def body(stats: CollectionStats, run_id) -> None:
            self.collect_from_api(
                max_calls=max_calls,
                dry_run=dry_run,
                brand_only=brand_only,
                stats=stats,
            )
            self.scrape_pending_articles(limit=scrape_limit, dry_run=dry_run, stats=stats)

        return run_lifecycle(
            self.db,
            source=self.source,
            run_mode="live",
            dry_run=dry_run,
            body=body,
        )
