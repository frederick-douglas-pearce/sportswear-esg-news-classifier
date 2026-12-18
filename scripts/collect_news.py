#!/usr/bin/env python3
"""
ESG News Collection Script

Usage:
    python scripts/collect_news.py [OPTIONS]

Options:
    --source SOURCE     'newsdata', 'gdelt' (the DOC API) or 'gdelt_gkg' (GDELT's bulk GKG
                        files, #392) (default: newsdata)
    --dry-run           Don't save to database, just show what would be done
    --max-calls N       Maximum API calls to make (default: 200)
    --scrape-only       Only scrape pending articles, skip API collection
    --scrape-limit N    Maximum articles to scrape (default: 100)
    --with-keywords     Search with brand + keyword combinations (old behavior)
    --timespan SPAN     gdelt (DOC API) only: relative time window (e.g., 6h, 1d, 1w, 3m)
    --start-date DATE   gdelt (DOC API) only: start date for historical collection (YYYY-MM-DD)
    --end-date DATE     gdelt (DOC API) only: end date for historical collection (YYYY-MM-DD)
    --max-files N       gdelt_gkg only: most GKG files one run reads (default: GKG_MAX_FILES_PER_RUN, 48)
    --verbose, -v       Enable verbose logging

Exit codes:
    0  success; some calls may have failed (counted by class in the summary)
    1  configuration error, or collection raised
    2  errors recorded: every call of the source failed, or an article failed to save;
       gdelt_gkg also: another live run holds the live lock, a file failed or was refused, the
       file list could not be read, a stale feed, a catch-up skip, or a completed UTC day with no
       brand-matched article (D076)
       (uv and argparse also exit 2 on their own errors)

Examples:
    # Run full daily collection using NewsData.io (default)
    python scripts/collect_news.py

    # Collect from GDELT (free, no API key needed, 3 months history)
    python scripts/collect_news.py --source gdelt

    # GDELT with shorter time window (for cron jobs)
    python scripts/collect_news.py --source gdelt --timespan 6h

    # GDELT historical backfill for specific date range
    python scripts/collect_news.py --source gdelt --start-date 2025-10-01 --end-date 2025-10-07

    # Test GDELT without saving (dry run)
    python scripts/collect_news.py --source gdelt --dry-run --max-calls 3

    # Use keyword-filtered queries
    python scripts/collect_news.py --with-keywords

    # Read GDELT's bulk GKG files (each file once, catching up after a missed run)
    python scripts/collect_news.py --source gdelt_gkg

    # See what the bulk path would read and save, writing no rows (apply migration 011 first)
    python scripts/collect_news.py --source gdelt_gkg --dry-run --max-files 4

    # Only scrape pending articles
    python scripts/collect_news.py --scrape-only --scrape-limit 50
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection.collector import NewsCollector, scrape_pending
from src.data_collection.config import settings
from src.data_collection.database import db
from src.data_collection.fetch_failures import GKG_SOURCE
from src.data_collection.gkg_collector import GkgCollector
from src.data_collection.scraper import ArticleScraper


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect ESG news articles for sportswear brands",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        choices=["newsdata", "gdelt", GKG_SOURCE],
        default="newsdata",
        help=(
            "'newsdata' (requires API key), 'gdelt' (the DOC API, free, 3 months history) or "
            f"'{GKG_SOURCE}' (GDELT's bulk GKG files)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't save to database, just show what would be done",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help=f"{GKG_SOURCE} only: most GKG files one run reads (default: GKG_MAX_FILES_PER_RUN, 48)",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help=f"Maximum API calls to make (default: {settings.max_api_calls_per_day})",
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only scrape pending articles, skip API collection",
    )
    parser.add_argument(
        "--scrape-limit",
        type=int,
        default=100,
        help="Maximum articles to scrape (default: 100)",
    )
    parser.add_argument(
        "--with-keywords",
        action="store_true",
        help="Search with brand + keyword combinations (old behavior, default: brand-only)",
    )
    parser.add_argument(
        "--timespan",
        type=str,
        help="gdelt (DOC API) only: relative time window (e.g., 6h, 1d, 1w, 3m). Overrides GDELT_TIMESPAN env var.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        help="gdelt (DOC API) only: start date for historical collection (YYYY-MM-DD). Overrides --timespan.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        help="gdelt (DOC API) only: end date for historical collection (YYYY-MM-DD). Use with --start-date.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()


def format_fetch_failures(fetch_failures: dict[str, int]) -> str:
    """Failed calls in total and by class, e.g. "3 (rate_limited=2, transport=1)"."""
    total = sum(fetch_failures.values())
    if not total:
        return "0"
    breakdown = ", ".join(f"{cls}={n}" for cls, n in sorted(fetch_failures.items()))
    return f"{total} ({breakdown})"


def parse_date(date_str: str) -> datetime:
    """Parse date string (YYYY-MM-DD) into datetime at start of day."""
    return datetime.strptime(date_str, "%Y-%m-%d")


def report(logger: logging.Logger, stats, unit: str) -> int:
    """Log the run's summary; 2 when it recorded errors, else 0."""
    logger.info(f"Collection complete:")
    logger.info(f"  Fetches ({unit}): {stats.api_calls}")
    logger.info(f"  New articles: {stats.articles_fetched}")
    logger.info(f"  Duplicate IDs skipped: {stats.articles_duplicates}")
    logger.info(f"  Duplicate titles skipped: {stats.articles_duplicate_title}")
    logger.info(f"  Filtered (no brand): {stats.articles_no_brand}")
    logger.info(f"  Filtered (blocked domain): {stats.articles_blocked_domain}")
    logger.info(f"  Articles scraped: {stats.articles_scraped}")
    logger.info(f"  Scrape failures: {stats.articles_scrape_failed}")
    logger.info(f"  Failed {unit}: {format_fetch_failures(stats.fetch_failures)}")
    logger.info(f"  Retried {unit}: {stats.metrics.retried} ({stats.metrics.recovered} recovered)")
    logger.info(f"  Unparseable articles: {stats.articles_unparseable}")
    if stats.metrics.dropped:
        logger.info(f"  Dropped rows: {dict(sorted(stats.metrics.dropped.items()))}")

    if stats.errors:
        logger.warning(f"  Errors encountered: {len(stats.errors)}")
        for error in stats.errors[:5]:
            logger.warning(f"    - {error}")
        if len(stats.errors) > 5:
            logger.warning(f"    ... and {len(stats.errors) - 5} more")
        return 2

    return 0


def main() -> int:
    """Main entry point."""
    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)
    logger.info("Starting ESG News Collection")

    # Check for API key only when using NewsData.io
    if args.source == "newsdata" and not settings.newsdata_api_key and not args.scrape_only:
        logger.error("NEWSDATA_API_KEY not set. Please set it in .env file.")
        logger.info("Tip: Use --source gdelt to collect from GDELT (no API key needed)")
        return 1

    if args.source == GKG_SOURCE:
        refused = [
            flag
            for flag, given in (
                ("--max-calls", args.max_calls is not None),
                ("--timespan", args.timespan is not None),
                ("--start-date", args.start_date is not None),
                ("--end-date", args.end_date is not None),
                ("--with-keywords", args.with_keywords),
            )
            if given
        ]
        if refused:
            logger.error(f"{', '.join(refused)} cannot be used with --source {GKG_SOURCE}")
            return 1
    if args.max_files is not None and (args.source != GKG_SOURCE or args.scrape_only):
        logger.error(f"--max-files is only supported with --source {GKG_SOURCE}, and not with --scrape-only")
        return 1
    if args.max_files is not None and args.max_files < 1:
        logger.error("--max-files must be at least 1")
        return 1

    # Parse and validate date range options (gdelt, the DOC API, only)
    start_datetime = None
    end_datetime = None
    timespan = args.timespan

    if args.start_date or args.end_date:
        if args.source != "gdelt":
            logger.error("--start-date and --end-date are only supported with --source gdelt")
            return 1
        if args.start_date and not args.end_date:
            # If only start date provided, use end of today
            start_datetime = parse_date(args.start_date)
            end_datetime = datetime.now().replace(hour=23, minute=59, second=59)
            logger.info(f"Using date range: {args.start_date} to now")
        elif args.end_date and not args.start_date:
            logger.error("--end-date requires --start-date to be specified")
            return 1
        else:
            start_datetime = parse_date(args.start_date)
            end_datetime = parse_date(args.end_date).replace(hour=23, minute=59, second=59)
            logger.info(f"Using date range: {args.start_date} to {args.end_date}")

    if timespan and args.source != "gdelt":
        logger.warning("--timespan is only supported with --source gdelt, ignoring")
        timespan = None

    try:
        if args.source == GKG_SOURCE and args.scrape_only:
            # The bulk path's scrape phase needs no API client (NewsCollector would build one)
            logger.info("Running scrape-only mode")
            stats = scrape_pending(db, ArticleScraper(), limit=args.scrape_limit, dry_run=args.dry_run)
            return report(logger, stats, unit="files")

        if args.source == GKG_SOURCE:
            logger.info(f"Running {GKG_SOURCE} collection")
            stats = GkgCollector().collect(
                max_files=args.max_files,
                scrape_limit=args.scrape_limit,
                dry_run=args.dry_run,
            )
            return report(logger, stats, unit="files")

        collector = NewsCollector(source=args.source)

        brand_only = not args.with_keywords

        if args.scrape_only:
            logger.info("Running scrape-only mode")
            stats = collector.scrape_pending_articles(
                limit=args.scrape_limit,
                dry_run=args.dry_run,
            )
        else:
            mode = "brand-only" if brand_only else "with keywords"
            logger.info(f"Running {args.source.upper()} collection in {mode} mode")
            stats = collector.collect_daily_news(
                max_calls=args.max_calls if args.max_calls is not None else settings.max_api_calls_per_day,
                scrape_limit=args.scrape_limit,
                dry_run=args.dry_run,
                brand_only=brand_only,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                timespan=timespan,
            )

        return report(logger, stats, unit="calls")

    except Exception as e:
        logger.exception(f"Collection failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
