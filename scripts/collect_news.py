#!/usr/bin/env python3
"""
ESG News Collection Script

Usage:
    python scripts/collect_news.py [OPTIONS]

Options:
    --source SOURCE     'newsdata' or 'gdelt_gkg' (GDELT's bulk GKG files, #392)
                        (default: newsdata)
    --dry-run           Don't save to database, just show what would be done
    --max-calls N       Maximum API calls to make (default: 200)
    --scrape-only       Only scrape pending articles, skip API collection
    --scrape-limit N    Maximum articles to scrape (default: 100; not with --backfill)
    --with-keywords     Search with brand + keyword combinations (old behavior)
    --max-files N       gdelt_gkg only: most GKG files one run reads (default: GKG_MAX_FILES_PER_RUN, 48;
                        a backfill reads every file in its range unless given)
    --backfill          gdelt_gkg only: read the files below the live window (#394, D079); needs --start
    --start DATE        --backfill: first UTC day to read (YYYY-MM-DD)
    --end DATE          --backfill: read up to this UTC day, exclusive (default: the oldest live file)
    --sample-files N    --backfill --dry-run: files read to measure (default: 96)
    --verbose, -v       Enable verbose logging

Exit codes:
    0  success; some calls may have failed (counted by class in the summary)
    1  configuration error, or collection raised
    2  errors recorded: every call of the source failed, or an article failed to save;
       gdelt_gkg also: another live run holds the live lock, a file failed or was refused, the
       file list could not be read, a stale feed, a catch-up skip, or a completed UTC day with no
       brand-matched article (D076); a backfill also: another backfill holds the backfill lock, or
       it stopped after 10 failed files in a row (D079). A refused backfill range exits 1.
       (uv and argparse also exit 2 on their own errors)

Examples:
    # Run full daily collection using NewsData.io (default)
    python scripts/collect_news.py

    # Use keyword-filtered queries
    python scripts/collect_news.py --with-keywords

    # Read GDELT's bulk GKG files (each file once, catching up after a missed run)
    python scripts/collect_news.py --source gdelt_gkg

    # See what the bulk path would read and save, writing no rows (apply migration 011 first)
    python scripts/collect_news.py --source gdelt_gkg --dry-run --max-files 4

    # Backfill the files below the live window: first the plan and a measured sample, then the read
    python scripts/collect_news.py --source gdelt_gkg --backfill --start 2026-09-28 --dry-run
    python scripts/collect_news.py --source gdelt_gkg --backfill --start 2026-09-28 --max-files 1000

    # Only scrape pending articles
    python scripts/collect_news.py --scrape-only --scrape-limit 50
"""

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection.collector import NewsCollector, scrape_pending
from src.data_collection.config import settings
from src.data_collection.database import db
from src.data_collection.fetch_failures import GKG_SOURCE
from src.data_collection.gkg_collector import DRY_SAMPLE_FILES, BackfillRefused, GkgCollector
from src.data_collection.scraper import ArticleScraper


# The scrape limit when --scrape-limit is not given
DEFAULT_SCRAPE_LIMIT = 100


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
        choices=["newsdata", GKG_SOURCE],
        default="newsdata",
        help=f"'newsdata' (requires API key) or '{GKG_SOURCE}' (GDELT's bulk GKG files, no key)",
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
        help=f"{GKG_SOURCE} only: most GKG files one run reads (default: GKG_MAX_FILES_PER_RUN, 48; a backfill reads every file in its range unless given)",
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help=f"{GKG_SOURCE} only: read the files below the live window, from --start (#394); does not scrape",
    )
    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=None,
        help="--backfill: first UTC day to read (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=None,
        help="--backfill: read up to this UTC day, exclusive (default: the oldest live file)",
    )
    parser.add_argument(
        "--sample-files",
        type=int,
        default=None,
        help=f"--backfill --dry-run: files read to measure the read time and candidates (default: {DRY_SAMPLE_FILES})",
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
        default=None,
        help=f"Maximum articles to scrape (default: {DEFAULT_SCRAPE_LIMIT}; not with --backfill, which does not scrape)",
    )
    parser.add_argument(
        "--with-keywords",
        action="store_true",
        help="Search with brand + keyword combinations (old behavior, default: brand-only)",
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
        logger.info(f"Tip: Use --source {GKG_SOURCE} to collect from GDELT (no API key needed)")
        return 1

    if args.source == GKG_SOURCE:
        refused = [
            flag
            for flag, given in (
                ("--max-calls", args.max_calls is not None),
                ("--with-keywords", args.with_keywords),
            )
            if given
        ]
        if refused:
            logger.error(f"{', '.join(refused)} cannot be used with --source {GKG_SOURCE}")
            return 1
    if args.backfill and (args.source != GKG_SOURCE or args.scrape_only):
        logger.error(f"--backfill is only supported with --source {GKG_SOURCE}, and not with --scrape-only")
        return 1
    if args.backfill and args.scrape_limit is not None:
        logger.error("--scrape-limit cannot be used with --backfill: a backfill does not scrape (scrape with --scrape-only)")
        return 1
    if args.scrape_limit is None:
        args.scrape_limit = DEFAULT_SCRAPE_LIMIT
    if args.backfill and args.start is None:
        logger.error("--backfill needs --start")
        return 1
    misplaced = [
        flag
        for flag, given in (("--start", args.start is not None), ("--end", args.end is not None), ("--sample-files", args.sample_files is not None))
        if given and not args.backfill
    ]
    if misplaced:
        logger.error(f"{', '.join(misplaced)} only work with --backfill")
        return 1
    if args.sample_files is not None and not args.dry_run:
        logger.error("--sample-files only works with --dry-run")
        return 1
    if args.max_files is not None and (args.source != GKG_SOURCE or args.scrape_only):
        logger.error(f"--max-files is only supported with --source {GKG_SOURCE}, and not with --scrape-only")
        return 1
    if args.max_files is not None and args.max_files < 1:
        logger.error("--max-files must be at least 1")
        return 1

    try:
        if args.source == GKG_SOURCE and args.scrape_only:
            # The bulk path's scrape phase needs no API client (NewsCollector would build one)
            logger.info("Running scrape-only mode")
            stats = scrape_pending(db, ArticleScraper(), limit=args.scrape_limit, dry_run=args.dry_run)
            return report(logger, stats, unit="files")

        if args.backfill:
            logger.info(f"Running {GKG_SOURCE} backfill")
            try:
                stats = GkgCollector().backfill(
                    start=args.start,
                    end=args.end,
                    max_files=args.max_files,
                    dry_run=args.dry_run,
                    sample_files=args.sample_files if args.sample_files is not None else DRY_SAMPLE_FILES,
                )
            except BackfillRefused as e:
                logger.error(f"Backfill refused: {e}")
                return 1
            return report(logger, stats, unit="files")

        if args.source == GKG_SOURCE:
            logger.info(f"Running {GKG_SOURCE} collection")
            stats = GkgCollector().collect(
                max_files=args.max_files,
                scrape_limit=args.scrape_limit,
                dry_run=args.dry_run,
            )
            return report(logger, stats, unit="files")

        collector = NewsCollector()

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
            )

        return report(logger, stats, unit="calls")

    except Exception as e:
        logger.exception(f"Collection failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
