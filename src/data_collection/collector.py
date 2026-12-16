"""Main collection orchestrator for ESG news data."""

import dataclasses
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from urllib.parse import urlparse

from .api_client import NewsDataClient
from .config import BLOCKED_DOMAINS, settings
from .database import Database, db
from .gdelt_client import GDELTClient
from .scraper import ArticleScraper

logger = logging.getLogger(__name__)

# Type alias for supported API sources
ApiSource = Literal["newsdata", "gdelt"]


def normalize_title(title: str | None) -> str:
    """Normalize title for deduplication comparison."""
    if not title:
        return ""
    return title.lower().strip()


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
    """Statistics from a collection run."""

    api_calls: int = 0
    articles_fetched: int = 0
    articles_duplicates: int = 0
    articles_duplicate_title: int = 0  # Same title from different sources
    articles_no_brand: int = 0  # Filtered out - no tracked brand mentioned
    articles_blocked_domain: int = 0  # Filtered out - from blocked source
    articles_scraped: int = 0
    articles_scrape_failed: int = 0
    # Failed fetches by FetchFailure value, and articles a source returned that could not be
    # parsed (#387, D072)
    fetch_failures: dict[str, int] = field(default_factory=dict)
    articles_unparseable: int = 0
    errors: list[str] = field(default_factory=list)


# How many of a run's errors collection_runs.error_message holds
ERROR_MESSAGE_MAX_ERRORS = 5


def error_message_for(errors: list[str]) -> str | None:
    """The run's errors for collection_runs.error_message, capped; None when there are none."""
    if not errors:
        return None
    shown = "; ".join(errors[:ERROR_MESSAGE_MAX_ERRORS])
    hidden = len(errors) - ERROR_MESSAGE_MAX_ERRORS
    return f"{shown} (+{hidden} more)" if hidden > 0 else shown


def all_fetches_failed_error(source: str, calls: int, fetch_failures: dict[str, int]) -> str:
    """The error a run records when every one of its source's fetches failed.

    Its prefix names the source, which collection_runs has no column for until #391.
    """
    breakdown = ", ".join(f"{cls}={n}" for cls, n in sorted(fetch_failures.items()))
    return f"{source}: all {calls} calls failed ({breakdown})"


class NewsCollector:
    """Orchestrates the news collection and scraping process."""

    def __init__(
        self,
        database: Database | None = None,
        api_client: NewsDataClient | GDELTClient | None = None,
        scraper: ArticleScraper | None = None,
        source: ApiSource = "newsdata",
    ):
        self.db = database or db
        self.source = source

        if api_client is not None:
            self.api_client = api_client
        elif source == "gdelt":
            self.api_client = GDELTClient()
        else:
            self.api_client = NewsDataClient()

        self.scraper = scraper or ArticleScraper()

    def collect_from_api(
        self,
        max_calls: int | None = None,
        dry_run: bool = False,
        brand_only: bool = True,
        start_datetime: datetime | None = None,
        end_datetime: datetime | None = None,
        timespan: str | None = None,
    ) -> CollectionStats:
        """
        Phase 1: Collect article metadata from API (NewsData.io or GDELT).

        Args:
            max_calls: Maximum API calls to make (default: from settings)
            dry_run: If True, don't save to database
            brand_only: If True, search only by brand names (no keywords)
            start_datetime: For GDELT - start of date range (overrides timespan)
            end_datetime: For GDELT - end of date range
            timespan: For GDELT - relative time window (e.g., "6h", "1w")

        Returns:
            CollectionStats with results
        """
        max_calls = max_calls or settings.max_api_calls_per_day
        stats = CollectionStats()
        # This run's fetches, counted here: the client's api_calls_made is cumulative over its
        # life and reset by hand in gdelt_backfill.py
        calls_made = 0
        calls_failed = 0

        # In-memory deduplication to track articles seen this run
        seen_article_ids: set[str] = set()
        seen_titles: set[str] = set()

        queries = self.api_client.generate_search_queries(brand_only=brand_only)
        random.shuffle(queries)

        # Build time range description for logging
        if start_datetime and end_datetime:
            time_desc = f" ({start_datetime.date()} to {end_datetime.date()})"
        elif start_datetime:
            time_desc = f" (from {start_datetime.date()})"
        elif timespan:
            time_desc = f" (timespan: {timespan})"
        else:
            time_desc = ""

        logger.info(f"Starting {self.source.upper()} collection with {len(queries)} queries, max {max_calls} calls{time_desc}")

        for query, category in queries:
            if self.api_client.api_calls_made >= max_calls:
                logger.info(f"Reached max API calls ({max_calls})")
                break

            logger.debug(f"Searching: {query}")

            # Call appropriate API based on source
            if self.source == "gdelt":
                # Use provided timespan or fall back to settings
                effective_timespan = timespan or settings.gdelt_timespan
                result = self.api_client.search_news(
                    query,
                    max_records=settings.gdelt_max_records,
                    timespan=effective_timespan,
                    start_datetime=start_datetime,
                    end_datetime=end_datetime,
                )
            else:
                result = self.api_client.search_news(query, category=category)

            stats.api_calls = self.api_client.api_calls_made
            calls_made += 1
            stats.articles_unparseable += result.unparseable
            if result.failure is not None:
                calls_failed += 1
                stats.fetch_failures[result.failure.value] = stats.fetch_failures.get(result.failure.value, 0) + 1
                continue

            articles = result.articles
            if not articles:
                continue

            # Filter out articles already seen this run (by ID)
            new_articles = []
            for article in articles:
                if article.article_id in seen_article_ids:
                    stats.articles_duplicates += 1
                else:
                    seen_article_ids.add(article.article_id)
                    new_articles.append(article)

            # Filter out duplicate titles (same article from different sources)
            unique_articles = []
            for article in new_articles:
                normalized = normalize_title(article.title)
                if normalized and normalized in seen_titles:
                    stats.articles_duplicate_title += 1
                else:
                    if normalized:
                        seen_titles.add(normalized)
                    unique_articles.append(article)

            # Filter out articles that don't mention any tracked brand
            branded_articles = []
            for article in unique_articles:
                if article.brands_mentioned:
                    branded_articles.append(article)
                else:
                    stats.articles_no_brand += 1

            # Filter out articles from blocked domains
            allowed_articles = []
            for article in branded_articles:
                if is_blocked_domain(article.url, article.source_url):
                    stats.articles_blocked_domain += 1
                    logger.debug(f"Blocked domain: {article.source_url or article.url}")
                else:
                    allowed_articles.append(article)

            if dry_run:
                stats.articles_fetched += len(allowed_articles)
                if allowed_articles or unique_articles:
                    dup_id = len(articles) - len(new_articles)
                    dup_title = len(new_articles) - len(unique_articles)
                    no_brand = len(unique_articles) - len(branded_articles)
                    blocked = len(branded_articles) - len(allowed_articles)
                    logger.info(
                        f"[DRY RUN] Would save {len(allowed_articles)} articles "
                        f"({dup_id} dup ID, {dup_title} dup title, {no_brand} no brand, {blocked} blocked)"
                    )
                continue

            with self.db.get_session() as session:
                for article_data in allowed_articles:
                    try:
                        _, status = self.db.upsert_article(session, article_data)
                        if status == "new":
                            stats.articles_fetched += 1
                        elif status == "duplicate_id":
                            stats.articles_duplicates += 1
                        elif status == "duplicate_title":
                            stats.articles_duplicate_title += 1
                    except Exception as e:
                        error_msg = f"Failed to save article {article_data.article_id}: {e}"
                        logger.warning(error_msg)
                        stats.errors.append(error_msg)

        if calls_made == 0:
            logger.warning(f"{self.source}: no API call was made this run")
        elif calls_failed == calls_made:
            error_msg = all_fetches_failed_error(self.source, calls_made, stats.fetch_failures)
            logger.error(error_msg)
            stats.errors.append(error_msg)

        logger.info(
            f"API collection complete: {stats.api_calls} calls, "
            f"{stats.articles_fetched} new, {stats.articles_duplicates} dup ID, "
            f"{stats.articles_duplicate_title} dup title, {stats.articles_no_brand} no brand, "
            f"{stats.articles_blocked_domain} blocked, {calls_failed} failed calls {stats.fetch_failures}, "
            f"{stats.articles_unparseable} unparseable"
        )
        return stats

    def scrape_pending_articles(
        self,
        limit: int = 100,
        dry_run: bool = False,
    ) -> CollectionStats:
        """
        Phase 2: Scrape full content for pending articles.

        Args:
            limit: Maximum articles to scrape
            dry_run: If True, don't save to database

        Returns:
            CollectionStats with results
        """
        stats = CollectionStats()

        with self.db.get_session() as session:
            pending = self.db.get_articles_pending_scrape(session, limit=limit)
            logger.info(f"Found {len(pending)} articles pending scrape")

            for article in pending:
                logger.debug(f"Scraping: {article.url}")

                if dry_run:
                    logger.info(f"[DRY RUN] Would scrape: {article.url}")
                    stats.articles_scraped += 1
                    continue

                # Pass expected brands for validation
                expected_brands = article.brands_mentioned or []
                result = self.scraper.scrape_with_delay(article.url, expected_brands)

                if result.success:
                    self.db.update_article_content(
                        session,
                        article.article_id,
                        result.content,
                        "success",
                    )
                    stats.articles_scraped += 1
                else:
                    # result.content is None except for a scrape skipped because the content
                    # names none of the article's brands outside a cookie notice (#227, #273):
                    # stored, so the row could be re-checked without a re-fetch if the brand
                    # patterns widen (no tool does yet)
                    self.db.update_article_content(
                        session,
                        article.article_id,
                        result.content,
                        result.status,
                        result.error,
                    )
                    stats.articles_scrape_failed += 1

        scraper_stats = self.scraper.get_stats()
        logger.info(
            f"Scraping complete: {stats.articles_scraped} success, "
            f"{stats.articles_scrape_failed} failed, "
            f"{scraper_stats.get('brand_validation_warnings', 0)} brand validation warnings"
        )
        return stats

    def collect_daily_news(
        self,
        max_calls: int | None = None,
        scrape_limit: int = 100,
        dry_run: bool = False,
        brand_only: bool = True,
        start_datetime: datetime | None = None,
        end_datetime: datetime | None = None,
        timespan: str | None = None,
    ) -> CollectionStats:
        """
        Run full daily collection: API fetch + scraping.

        Args:
            max_calls: Maximum API calls
            scrape_limit: Maximum articles to scrape
            dry_run: If True, don't save to database
            brand_only: If True, search only by brand names (no keywords)
            start_datetime: For GDELT - start of date range (overrides timespan)
            end_datetime: For GDELT - end of date range
            timespan: For GDELT - relative time window (e.g., "6h", "1w")

        Note: The API source is determined by the `source` parameter passed to __init__.

        Returns:
            Combined CollectionStats
        """
        self.db.init_db()

        with self.db.get_session() as session:
            run = self.db.create_collection_run(session)
            run_id = run.id

        try:
            api_stats = self.collect_from_api(
                max_calls=max_calls,
                dry_run=dry_run,
                brand_only=brand_only,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                timespan=timespan,
            )
            scrape_stats = self.scrape_pending_articles(limit=scrape_limit, dry_run=dry_run)

            # Every API-phase field carries over, so a field added to CollectionStats is not
            # dropped here
            combined = dataclasses.replace(
                api_stats,
                articles_scraped=scrape_stats.articles_scraped,
                articles_scrape_failed=scrape_stats.articles_scrape_failed,
                errors=api_stats.errors + scrape_stats.errors,
            )

            status = "success" if not combined.errors else "partial"

            with self.db.get_session() as session:
                run = session.query(type(run)).get(run_id)
                if run:
                    self.db.complete_collection_run(
                        session,
                        run,
                        combined.api_calls,
                        combined.articles_fetched,
                        combined.articles_duplicates,
                        combined.articles_scraped,
                        combined.articles_scrape_failed,
                        status=status,
                        error_message=error_message_for(combined.errors),
                    )

            logger.info(f"Daily collection complete: {combined}")
            return combined

        except Exception as e:
            logger.error(f"Collection failed: {e}")
            with self.db.get_session() as session:
                run = session.query(type(run)).get(run_id)
                if run:
                    self.db.complete_collection_run(
                        session,
                        run,
                        self.api_client.api_calls_made,
                        0,
                        0,
                        0,
                        0,
                        status="failed",
                        error_message=str(e),
                    )
            raise
