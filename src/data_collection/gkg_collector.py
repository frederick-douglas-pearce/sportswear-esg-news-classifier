"""Collect GDELT from its bulk GKG files, each file once, in order (#392, D076).

One run: list the files to read (``plan_run``), read each one (download, parse, filter, save),
judge any UTC day the run completed (``days_to_judge``), then scrape pending articles. The run
is recorded in ``collection_runs`` with source ``gdelt_gkg`` through ``collector.run_lifecycle``.

State lives in ``gkg_files`` (``models.GkgFile``), one row per listed file the path has
resolved. A file's articles and its ``processed`` row commit in one transaction, so a run killed
mid-file leaves neither and the next run reads the file again; ``upsert_article``'s id and title
checks make a second read insert nothing twice. A run claims a file before downloading it: a new
stamp by inserting its row (a concurrent insert of the same stamp waits for this transaction and
then does nothing), a ``failed`` one by locking its row with SKIP LOCKED, so two runs never read
one file at once and neither counts a file the other holds.

Which files (D076 §2): stamps listed after the newest live row, plus every ``failed`` row, oldest
first, at most ``max_files``; the rest are next run's. ``processed`` is final; ``refused`` (the
parser's ``parse``, an oversize file included) is never retried, and deleting its row re-queues
it. A first live run starts at the newest listed file (#394 backfills history). A live run whose
newest live row is older than the catch-up ceiling skips to the ceiling and records the skipped
span as an error.

Run errors (exit 2, D076 §5), written ahead of file errors: a listing that could not be read; a
stale feed (the newest listed file older than ``gkg_stale_after_minutes``); a catch-up skip; a
UTC day completed by this run whose processed files returned no brand-matched article; then each
failed or refused file. A run that finds no new file on a fresh feed records no fetch and no
error. Nothing is written to disk: each file is held in memory while it is read.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, or_
from sqlalchemy.dialects.postgresql import insert

from .collector import (
    CollectionStats,
    add_saved,
    all_fetches_failed_error,
    filter_articles,
    no_fetch_message,
    run_lifecycle,
    save_articles,
    scrape_pending,
)
from .config import settings
from .database import Database, db
from .fetch_failures import GKG_SOURCE, RUN_MODES, FetchFailure, FetchResult
from .gkg_feed import SLOT, GkgFeed, GkgListing, ListingError, merge_listings, stamp_at, stamp_day, stamp_time
from .gkg_parser import parse_gkg_file
from .models import GkgFile
from .scraper import ArticleScraper

logger = logging.getLogger(__name__)

# A gkg_files.failure for an exception raised while a file was being read or saved
ERROR_FAILURE = "error"

# How many days before the earliest file a run touched it reads back to judge days
_JUDGE_LOOKBACK_DAYS = 3


@dataclass(frozen=True)
class StateRow:
    """What the planner and the day judge read of one gkg_files row."""

    stamp: str
    status: str
    run_mode: str
    url: str
    size: int
    md5: str
    articles_returned: int | None = None

    @property
    def listing(self) -> GkgListing:
        return GkgListing(stamp=self.stamp, size=self.size, md5=self.md5, url=self.url)


@dataclass
class Candidate:
    """One file to read this run; `retry` when its row is `failed`."""

    listing: GkgListing
    retry: bool


@dataclass
class RunPlan:
    """The files one run reads, how many more are waiting, and the run errors found listing them."""

    candidates: list[Candidate]
    remainder: int
    errors: list[str]


def plan_run(
    rows: dict[str, StateRow],
    feed: GkgFeed,
    now: datetime,
    *,
    max_files: int,
    stale_after: timedelta,
    ceiling: timedelta,
) -> RunPlan:
    """The files a run reads, oldest first (module docstring; D076 §2, §4, §5).

    `rows` must hold every `failed` row, every live row's newest stamp, and every row stamped
    after the newest live row (`load_rows`).
    """
    errors: list[str] = []
    retries = [Candidate(row.listing, retry=True) for row in rows.values() if row.status == "failed"]
    new: list[GkgListing] = []
    try:
        latest = feed.latest()
    except ListingError as e:
        errors.append(f"{GKG_SOURCE}: could not read the file list: {e}")
        latest = None

    if latest is not None:
        age = now - stamp_time(latest.stamp)
        if age > stale_after:
            errors.append(
                f"{GKG_SOURCE}: stale feed: the newest listed file, {latest.stamp}, is "
                f"{int(age.total_seconds() // 60)} minutes old (limit {int(stale_after.total_seconds() // 60)})"
            )
        live = [stamp for stamp, row in rows.items() if row.run_mode == "live"]
        if not live:
            new = [latest]
        else:
            anchor = max(live)
            floor = stamp_at(now - ceiling)
            if anchor < floor:
                errors.append(
                    f"{GKG_SOURCE}: catch-up ceiling: files after {anchor} through {floor} skipped "
                    f"(the newest live file is older than {ceiling.days} days)"
                )
                anchor = floor
            if latest.stamp > anchor:
                if stamp_time(latest.stamp) - stamp_time(anchor) <= SLOT:
                    new = [latest]
                else:
                    try:
                        new = [listing for listing in merge_listings(feed.since(anchor), [latest]) if listing.stamp > anchor]
                    except ListingError as e:
                        errors.append(f"{GKG_SOURCE}: could not read the file list: {e}")
        new = [listing for listing in new if listing.stamp not in rows]

    candidates = sorted(retries + [Candidate(listing, retry=False) for listing in new], key=lambda c: c.listing.stamp)
    taken = candidates[: max(max_files, 0)]
    return RunPlan(candidates=taken, remainder=len(candidates) - len(taken), errors=errors)


def day_complete(rows: dict[str, StateRow], day: date, max_gap: timedelta) -> bool:
    """Whether UTC `day` is wholly resolved, so its yield can be judged (D076 §5).

    It is when a row not `failed` is stamped on a later day (the listing has moved past it), no
    row of the day is `failed`, a row is stamped before it (tracking did not start on it), and no
    two consecutive rows from the last one before it to the first one not `failed` after it are
    more than `max_gap` apart (no catch-up skip, or outage, cut it).
    """
    stamps = sorted(rows)
    days = {stamp: stamp_day(stamp) for stamp in stamps}
    if any(days[s] == day and rows[s].status == "failed" for s in stamps):
        return False
    before = [s for s in stamps if days[s] < day]
    after = [s for s in stamps if days[s] > day and rows[s].status != "failed"]
    if not before or not after:
        return False
    span = [s for s in stamps if before[-1] <= s <= after[0]]
    return all(stamp_time(b) - stamp_time(a) <= max_gap for a, b in zip(span, span[1:]))


def days_to_judge(rows: dict[str, StateRow], touched: set[str], max_gap: timedelta) -> list[date]:
    """The UTC days this run completed: complete now and not before it (D076 §5).

    Before this run, each row it touched is taken as `failed`: it was either absent or failed.
    """
    if not touched:
        return []
    before = {stamp: (replace(row, status="failed") if stamp in touched else row) for stamp, row in rows.items()}
    first = min(stamp_day(stamp) for stamp in touched) - timedelta(days=_JUDGE_LOOKBACK_DAYS)
    days = sorted({stamp_day(stamp) for stamp in rows if stamp_day(stamp) >= first})
    return [day for day in days if day_complete(rows, day, max_gap) and not day_complete(before, day, max_gap)]


def zero_match_error(rows: dict[str, StateRow], day: date) -> str | None:
    """The run error for a judged day whose processed files returned no brand-matched article."""
    processed = [row for row in rows.values() if stamp_day(row.stamp) == day and row.status == "processed"]
    if sum(row.articles_returned or 0 for row in processed) == 0:
        return f"{GKG_SOURCE}: no brand-matched article in the {len(processed)} processed files of {day.isoformat()}"
    return None


def load_rows(session, since_stamp: str) -> dict[str, StateRow]:
    """The gkg_files rows stamped at or after `since_stamp`, every `failed` row, and the newest live row."""
    newest_live = session.query(func.max(GkgFile.stamp)).filter(GkgFile.run_mode == "live").scalar()
    if newest_live is not None:
        since_stamp = min(since_stamp, newest_live)
    query = session.query(GkgFile).filter(or_(GkgFile.stamp >= since_stamp, GkgFile.status == "failed"))
    return {
        row.stamp: StateRow(
            stamp=row.stamp,
            status=row.status,
            run_mode=row.run_mode,
            url=row.url,
            size=row.size,
            md5=row.md5,
            articles_returned=row.articles_returned,
        )
        for row in query.all()
    }


class GkgCollector:
    """One bulk GDELT run (module docstring)."""

    def __init__(
        self,
        database: Database | None = None,
        feed: GkgFeed | None = None,
        scraper: ArticleScraper | None = None,
        now: Callable[[], datetime] | None = None,
    ):
        self.db = database or db
        self.feed = feed or GkgFeed()
        self.scraper = scraper or ArticleScraper()
        self._now = now or (lambda: datetime.now(timezone.utc))

    def collect(
        self,
        max_files: int | None = None,
        scrape_limit: int = 100,
        dry_run: bool = False,
        run_mode: str = "live",
    ) -> CollectionStats:
        """Read the files due, then scrape; one collection run of source `gdelt_gkg`."""
        if run_mode not in RUN_MODES:
            raise ValueError(f"unknown run mode {run_mode!r}; expected one of {list(RUN_MODES)}")
        max_files = settings.gkg_max_files_per_run if max_files is None else max_files

        def body(stats: CollectionStats, run_id) -> None:
            self._read_files(stats, run_id, max_files=max_files, dry_run=dry_run, run_mode=run_mode)
            scrape_pending(self.db, self.scraper, limit=scrape_limit, dry_run=dry_run, stats=stats)

        return run_lifecycle(self.db, source=GKG_SOURCE, run_mode=run_mode, dry_run=dry_run, body=body)

    def _read_files(self, stats: CollectionStats, run_id, *, max_files: int, dry_run: bool, run_mode: str) -> None:
        now = self._now()
        stale_after = timedelta(minutes=settings.gkg_stale_after_minutes)
        ceiling = timedelta(days=settings.gkg_catchup_max_days)
        with self.db.get_session() as session:
            rows = load_rows(session, stamp_at(now - ceiling - timedelta(days=1)))
        plan = plan_run(rows, self.feed, now, max_files=max_files, stale_after=stale_after, ceiling=ceiling)
        logger.info(
            f"{GKG_SOURCE}: {len(plan.candidates)} files to read"
            + (f", {plan.remainder} left for the next run" if plan.remainder else "")
            + (" [DRY RUN]" if dry_run else "")
        )
        for candidate in plan.candidates:
            logger.info(
                f"{GKG_SOURCE}: candidate {candidate.listing.stamp} ({candidate.listing.size} bytes"
                + (", retry" if candidate.retry else "")
                + ")"
            )

        run_errors = list(plan.errors)
        file_errors: list[str] = []
        seen_ids: set[str] = set()
        seen_titles: set[str] = set()
        touched: set[str] = set()
        for candidate in plan.candidates:
            if dry_run:
                self._dry_read(candidate.listing, stats, seen_ids, seen_titles, file_errors)
            else:
                self._read(candidate, stats, run_id, run_mode, seen_ids, seen_titles, file_errors, touched)

        metrics = stats.metrics
        if metrics.attempted == 0:
            logger.info(no_fetch_message(GKG_SOURCE))
        elif metrics.failed == metrics.attempted:
            run_errors.insert(0, all_fetches_failed_error(GKG_SOURCE, metrics))

        if touched:
            first = min(stamp_day(stamp) for stamp in touched) - timedelta(days=_JUDGE_LOOKBACK_DAYS)
            with self.db.get_session() as session:
                after = load_rows(session, first.strftime("%Y%m%d") + "000000")
            for day in days_to_judge(after, touched, stale_after):
                error = zero_match_error(after, day)
                if error:
                    run_errors.append(error)
                else:
                    logger.info(f"{GKG_SOURCE}: {day.isoformat()} complete with brand-matched articles")

        for error in run_errors + file_errors:
            logger.error(error)
        stats.errors.extend(run_errors + file_errors)
        logger.info(
            f"{GKG_SOURCE} collection: {metrics.attempted} files, {metrics.failed} failed {dict(metrics.failures)}, "
            f"{metrics.retried} retried ({metrics.recovered} recovered), {metrics.returned} brand-matched, "
            f"{stats.articles_fetched} new, dropped {dict(metrics.dropped)}, {metrics.unparseable} unparseable"
        )

    def _fetch(self, listing: GkgListing) -> FetchResult:
        download = self.feed.download(listing)
        if download.failure is not None:
            result = download.failure
        else:
            result = parse_gkg_file(download.data, listing.md5)
        result.retried = download.retried
        return result

    def _dry_read(self, listing, stats, seen_ids, seen_titles, file_errors) -> None:
        result = self._fetch(listing)
        stats.metrics.record(result)
        if result.failure is not None:
            file_errors.append(_file_error(listing, result))
            return
        allowed, counts = filter_articles(result.articles, seen_ids, seen_titles)
        counts.add_to(stats)
        stats.articles_fetched += len(allowed)
        logger.info(
            f"[DRY RUN] {listing.stamp}: would save {len(allowed)} of {len(result.articles)} brand-matched "
            f"({counts.duplicate_id} dup ID, {counts.duplicate_title} dup title, {counts.blocked_domain} blocked)"
        )
        for article in allowed:
            logger.info(f"[DRY RUN]   {', '.join(article.brands_mentioned)} | {article.title[:120]} | {article.url}")

    def _read(self, candidate, stats, run_id, run_mode, seen_ids, seen_titles, file_errors, touched) -> None:
        listing = candidate.listing
        ids, titles = set(seen_ids), set(seen_titles)
        try:
            with self.db.get_session() as session:
                row = self._claim(session, candidate, run_id, run_mode)
                if row is None:
                    logger.info(f"{GKG_SOURCE}: {listing.stamp} is held or resolved by another run; skipped")
                    return
                result = self._fetch(listing)
                row.attempts += 1
                row.run_id = run_id
                row.run_mode = run_mode
                row.processed_at = self._now()
                saved = None
                if result.failure is FetchFailure.PARSE:
                    row.status, row.failure = "refused", result.failure.value
                elif result.failure is not None:
                    row.status, row.failure = "failed", result.failure.value
                else:
                    allowed, counts = filter_articles(result.articles, ids, titles)
                    saved = save_articles(self.db, session, allowed)
                    row.status, row.failure = "processed", None
                    row.articles_returned = len(result.articles)
                    row.rows_unparseable = result.unparseable
        except Exception as e:
            touched.add(listing.stamp)
            file_errors.append(f"{GKG_SOURCE}: file {listing.stamp} raised {type(e).__name__}: {e}")
            self._record_error(listing, run_id, run_mode)
            return

        touched.add(listing.stamp)
        stats.metrics.record(result)
        if saved is None:
            file_errors.append(_file_error(listing, result))
            return
        counts.add_to(stats)
        add_saved(stats, saved)
        seen_ids.update(ids)
        seen_titles.update(titles)
        logger.info(
            f"{GKG_SOURCE}: {listing.stamp} processed: {len(result.articles)} brand-matched, {saved['new']} new"
        )

    def _claim(self, session, candidate: Candidate, run_id, run_mode) -> GkgFile | None:
        """Lock the file's row for this transaction, or None when another run holds or resolved it."""
        listing = candidate.listing
        if candidate.retry:
            return (
                session.query(GkgFile)
                .filter(GkgFile.stamp == listing.stamp, GkgFile.status == "failed")
                .with_for_update(skip_locked=True)
                .one_or_none()
            )
        claimed = session.execute(
            insert(GkgFile)
            .values(
                stamp=listing.stamp,
                url=listing.url,
                size=listing.size,
                md5=listing.md5,
                status="failed",
                attempts=0,
                run_id=run_id,
                run_mode=run_mode,
            )
            .on_conflict_do_nothing(index_elements=["stamp"])
            .returning(GkgFile.stamp)
        ).scalar_one_or_none()
        if claimed is None:
            return None
        return session.get(GkgFile, listing.stamp)

    def _record_error(self, listing: GkgListing, run_id, run_mode: str) -> None:
        """Mark a file whose transaction raised as `failed`, in a fresh transaction (D076 §3).

        Updates only a row still `failed` (or inserts one), so a file another run has since
        processed is left as it is.
        """
        table = GkgFile.__table__
        statement = insert(GkgFile).values(
            stamp=listing.stamp,
            url=listing.url,
            size=listing.size,
            md5=listing.md5,
            status="failed",
            failure=ERROR_FAILURE,
            attempts=1,
            run_id=run_id,
            run_mode=run_mode,
            processed_at=self._now(),
        )
        statement = statement.on_conflict_do_update(
            index_elements=["stamp"],
            set_={
                "failure": ERROR_FAILURE,
                "attempts": table.c.attempts + 1,
                "run_id": run_id,
                "run_mode": run_mode,
                "processed_at": statement.excluded.processed_at,
            },
            where=table.c.status == "failed",
        )
        try:
            with self.db.get_session() as session:
                session.execute(statement)
        except Exception as e:
            logger.error(f"{GKG_SOURCE}: could not record {listing.stamp} as failed: {type(e).__name__}: {e}")


def _file_error(listing: GkgListing, result: FetchResult) -> str:
    return f"{GKG_SOURCE}: file {listing.stamp} {result.failure.value} ({result.detail})"

