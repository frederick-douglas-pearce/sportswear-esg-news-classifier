"""Collect GDELT from its bulk GKG files, each file once, in order (#392, D076).

One live run: take the live lock, list the files to read (``plan_run``), read each one
(download, parse, filter, save), judge any UTC day the run completed (``days_to_judge``), release
the lock, then scrape pending articles. The run is recorded in ``collection_runs`` with source
``gdelt_gkg`` through ``collector.run_lifecycle``.

State lives in ``gkg_files`` (``models.GkgFile``), one row per listed file the path has
resolved. A file's articles and its ``processed`` row commit in one transaction, so a run killed
mid-file leaves neither and the next run reads the file again. Each article is saved in its own
savepoint, and one that violates a unique index (an id or title stored meanwhile, or a title that
matches a stored one only after normalization) counts as a duplicate, so it never fails its file
(D076 amendment §3). A run claims a file before downloading it: a new stamp by inserting its row,
a ``failed`` one by locking its row with SKIP LOCKED. A claim on a new stamp that another
transaction holds waits for it and then skips the file if it was resolved.

The live lock: a live run holds a PostgreSQL advisory lock (``LIVE_LOCK_KEY``) across reading files
and judging days. A second live run that cannot take it records a run error and reads no file, so
two live runs never interleave and a day is judged by one run. Backfill runs (#394) do not take it,
so a long backfill never stops the live path. A dry run takes no lock and writes no row.

Which files (D076 §2, amended): every listed file with no row from the window's start through the
newest listed file, plus the live ``failed`` rows. The window starts at the later of the catch-up
ceiling (``GKG_CATCHUP_MAX_DAYS`` before now, 1 to ``MAX_CATCHUP_DAYS``) and the oldest live row in
the table, so any file missing below the newest one is read on a later run and a first live run
starts at the newest listed file (#394 backfills history). Retries take at most a quarter of the
run's ``max_files`` (at least one), oldest first; new files fill the rest, oldest first; the remainder
is a later run's. ``processed`` is final; ``refused`` (the parser refused the file, or its listed
size is over the parser's cap) is not retried, and deleting its row re-queues it while its stamp
is inside the window. A ``failed`` row keeps the run mode it was claimed under.

Counting (D075 §4 per file): a file counts as one fetch, in its result's class, once its download
and parse returned, even if its transaction then raised; one that raised before that counts
nothing. Either way an exception is a file error.

Run errors (exit 2), written ahead of file errors: the live lock held by another run; a listing
that could not be read (the run still reads the newest listed file); a stale feed (the newest
listed file older than ``gkg_stale_after_minutes``); a catch-up skip; a UTC day completed by this
run whose processed files returned no brand-matched article; then each failed or refused file.
They are kept on the run, and logged, even when the run then raises. A
run that finds no new file on a fresh feed records no fetch and no error. Nothing is written to
disk: each file is held in memory while it is read.

A backfill (#394, D079; ``GkgCollector.backfill``) reads the files below the live window, from a
start date up to the oldest live row (exclusive), through the same claim, read and save as a live
run, its rows marked ``run_mode='backfill'``. Its bounds keep it disjoint from the live window: a
live run reads only stamps after the slot before its oldest live row, and retries only live
``failed`` rows; a backfill retries only backfill ones. It takes its own advisory lock
(``BACKFILL_LOCK_KEY``), never the live one, so two backfills never interleave and a long one never
stops the live path. It has no stale-feed or catch-up check, stops after
``BACKFILL_FAILURE_STREAK`` failed files in a row, and judges each day it touched once every listed
file of the day in its range is resolved (``backfill_days_to_judge``; never the day of an end that is
not a UTC midnight, which it reads only part of). It does not scrape: its rows
wait in the shared queue, newest published first (``database.newest_published_first``), behind the
live rows. Resuming is re-invoking it: resolved files drop out of the plan.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import func, or_, text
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
from .fetch_failures import GKG_SOURCE, FetchFailure, FetchResult
from .gkg_feed import (
    BACKFILL_REACH_DAYS,
    BACKFILL_TAIL_MAX_BYTES,
    MAX_CATCHUP_DAYS,
    TAIL_BYTES_PER_DAY,
    GkgFeed,
    GkgListing,
    ListingError,
    merge_listings,
    stamp_at,
    stamp_day,
    stamp_time,
)
from .gkg_parser import parse_gkg_file
from .models import GkgFile
from .scraper import REQUEST_TIMEOUT_SECONDS, ArticleScraper

logger = logging.getLogger(__name__)

# A gkg_files.failure for an exception raised while a file was being read or saved
ERROR_FAILURE = "error"

# The PostgreSQL advisory lock a live bulk run holds across reading files and judging days
LIVE_LOCK_KEY = 392_000_001

# The advisory lock a backfill holds across reading files and judging days (#394); never the live one
BACKFILL_LOCK_KEY = 394_000_001

# The longest range one backfill reads, start to end (#394)
BACKFILL_MAX_DAYS = 120

# How many failed files in a row end a backfill's reading (a network drop, not a bad file)
BACKFILL_FAILURE_STREAK = 10

# How many files a backfill's dry run reads to measure, spread evenly over its range
DRY_SAMPLE_FILES = 96

# A typical scrape: SCRAPE_DELAY_SECONDS' 2 s default plus a fetch, about 4 s (#394's plan; assumed, not measured)
TYPICAL_SCRAPE_SECONDS = 4.0

# How many days before the earliest file a run touched it reads back to judge days
_JUDGE_LOOKBACK_DAYS = 3

# A zip holds its member plus headers; a listed size this far over the parser's unzipped cap
# cannot be a file the parser would read, so it is refused without being downloaded
_ZIP_OVERHEAD_BYTES = 64 * 1024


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


def retry_slots(max_files: int) -> int:
    """How many of a run's files may be retries: a quarter, at least one (D076 amendment §2)."""
    return max(1, max_files // 4) if max_files > 0 else 0


def previous_slot(stamp: str) -> str:
    """The stamp of the 15-minute slot before `stamp`'s."""
    return stamp_at(stamp_time(stamp) - timedelta(seconds=1))


def plan_run(
    rows: dict[str, StateRow],
    feed: GkgFeed,
    now: datetime,
    *,
    max_files: int,
    stale_after: timedelta,
    ceiling: timedelta,
    oldest_live: str | None = None,
) -> RunPlan:
    """The files a live run reads, oldest first (module docstring; D076 §2, §4, §5).

    `rows` must hold every `failed` row and every row stamped from the window's start (or from the
    newest live row, if that is earlier) on, as `load_rows` loads them. `oldest_live` is the oldest
    live row's stamp in the whole table (`oldest_live_stamp`); without it, the oldest live row in
    `rows` stands in, which is the table's oldest only when `rows` reaches back that far.
    """
    errors: list[str] = []
    retries = sorted(
        (Candidate(row.listing, retry=True) for row in rows.values() if row.status == "failed" and row.run_mode == "live"),
        key=lambda c: c.listing.stamp,
    )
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
        live = sorted(stamp for stamp, row in rows.items() if row.run_mode == "live")
        first_live = oldest_live if oldest_live is not None else (live[0] if live else None)
        if not live:
            new = [latest]
        else:
            floor = stamp_at(now - ceiling)
            if live[-1] < floor:
                errors.append(
                    f"{GKG_SOURCE}: catch-up ceiling: files after {live[-1]} through {floor} skipped "
                    f"(the newest live file is older than {ceiling.days} days)"
                )
            # Exclusive: the window starts after the ceiling, and no earlier than the oldest live row
            lower = max(floor, previous_slot(first_live))
            try:
                listed = merge_listings(feed.since(lower), [latest])
            except ListingError as e:
                errors.append(f"{GKG_SOURCE}: could not read the file list: {e}")
                listed = [latest]
            new = [listing for listing in listed if listing.stamp > lower]
        new = [listing for listing in new if listing.stamp not in rows]

    taken_retries = retries[: min(retry_slots(max_files), max(max_files, 0))]
    taken_new = [Candidate(listing, retry=False) for listing in new[: max(max_files - len(taken_retries), 0)]]
    candidates = sorted(taken_retries + taken_new, key=lambda c: c.listing.stamp)
    remainder = len(retries) - len(taken_retries) + len(new) - len(taken_new)
    return RunPlan(candidates=candidates, remainder=remainder, errors=errors)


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


def days_to_judge(rows: dict[str, StateRow], touched: set[str], new_claims: set[str], max_gap: timedelta) -> list[date]:
    """The UTC days this run completed: complete now and not before it (D076 §5).

    Before this run, a stamp it newly claimed had no row, and a `failed` row it retried was
    `failed`.
    """
    if not touched:
        return []
    before = {
        stamp: (replace(row, status="failed") if stamp in touched else row)
        for stamp, row in rows.items()
        if stamp not in new_claims
    }
    first = min(stamp_day(stamp) for stamp in touched) - timedelta(days=_JUDGE_LOOKBACK_DAYS)
    days = sorted({stamp_day(stamp) for stamp in rows if stamp_day(stamp) >= first})
    return [day for day in days if day_complete(rows, day, max_gap) and not day_complete(before, day, max_gap)]


def zero_match_error(rows: dict[str, StateRow], day: date) -> str | None:
    """The run error for a judged day whose processed files returned no brand-matched article."""
    processed = [row for row in rows.values() if stamp_day(row.stamp) == day and row.status == "processed"]
    if sum(row.articles_returned or 0 for row in processed) == 0:
        return f"{GKG_SOURCE}: no brand-matched article in the {len(processed)} processed files of {day.isoformat()}"
    return None


@dataclass(frozen=True)
class ReadOutcome:
    """What one file read left: its row's status, the articles it returned and how many were new."""

    status: str
    returned: int = 0
    new: int = 0


def plan_backfill(rows: dict[str, StateRow], listed: list[GkgListing], *, max_files: int | None) -> RunPlan:
    """The files a backfill reads, oldest first (#394, D079).

    `listed` is the master list's files in the backfill's range, and `rows` the gkg_files rows in
    it (`load_range`). A listed file with no row is new; a backfill `failed` row in the range is a
    retry; any other row, live or backfill, is left. With `max_files`, retries take at most
    `retry_slots(max_files)` and new files fill the rest, the remainder counted for a later
    invocation; without it, every one is read.
    """
    retries = sorted(
        (Candidate(row.listing, retry=True) for row in rows.values() if row.status == "failed" and row.run_mode == "backfill"),
        key=lambda c: c.listing.stamp,
    )
    new = [listing for listing in sorted(listed, key=lambda listing: listing.stamp) if listing.stamp not in rows]
    if max_files is None:
        taken_retries, taken_new = retries, [Candidate(listing, retry=False) for listing in new]
    else:
        taken_retries = retries[: min(retry_slots(max_files), max(max_files, 0))]
        taken_new = [Candidate(listing, retry=False) for listing in new[: max(max_files - len(taken_retries), 0)]]
    candidates = sorted(taken_retries + taken_new, key=lambda c: c.listing.stamp)
    remainder = len(retries) - len(taken_retries) + len(new) - len(taken_new)
    return RunPlan(candidates=candidates, remainder=remainder, errors=[])


def backfill_days_to_judge(rows: dict[str, StateRow], listed: set[str], touched: set[str], end_stamp: str) -> list[date]:
    """The days a backfill judges: the ones it touched that are now complete (#394, D079 §6).

    A day is complete when every stamp of it the backfill knows of, listed in its range or with a
    row there, has a row that is not `failed`. Counting the listed stamps, not 96 slots, keeps a day
    GDELT skipped a slot of judgeable; judging only touched days keeps a later invocation from
    repeating an earlier one's errors. The day of an `end_stamp` that is not a UTC midnight (the
    oldest live row, by default) is never judged: the backfill reads only its part before the end,
    and judging the day on that part would report a day with brand matches after the end as having
    none. Neither run judges that day (D079 §6).
    """
    partial = stamp_day(end_stamp) if not end_stamp.endswith("000000") else None
    days = sorted({stamp_day(stamp) for stamp in touched} - {partial})
    known = set(listed) | set(rows)
    complete = []
    for day in days:
        stamps = [stamp for stamp in known if stamp_day(stamp) == day]
        if stamps and all(stamp in rows and rows[stamp].status != "failed" for stamp in stamps):
            complete.append(day)
    return complete


def scrape_seconds(articles: int) -> tuple[float, float]:
    """Scraping `articles` one after another: typical, and a slow case (the delay plus one request
    timeout each). Not a bound: the timeout is per connect and per read, and the scraper's library
    makes further requests to check for binary content."""
    return articles * TYPICAL_SCRAPE_SECONDS, articles * (settings.scrape_delay_seconds + REQUEST_TIMEOUT_SECONDS)


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h"


def scrape_time_line(pending: int) -> str:
    """The pending-scrape count with its typical and slow-case scrape times."""
    typical, slow = scrape_seconds(pending)
    return (
        f"{pending} articles pending scrape (every source): typical {_hours(typical)} "
        f"({TYPICAL_SCRAPE_SECONDS:g} s each), slow case {_hours(slow)} "
        f"(SCRAPE_DELAY_SECONDS {settings.scrape_delay_seconds:g} s + a {REQUEST_TIMEOUT_SECONDS} s timeout each; not a bound)"
    )


def sample_indices(n: int, k: int) -> list[int]:
    """Up to `k` of `n` positions, spread evenly from the first to the last."""
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [0]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


@dataclass
class BackfillEstimate:
    """A backfill dry run's report (#394): the plan's counts and what a sample of files measured."""

    listed: int
    resolved: int
    to_read: int
    retries: int
    remainder: int
    bytes_to_read: int
    sampled: int
    sample_read: int
    sample_seconds: float
    sample_candidates: int

    def candidates(self) -> int | None:
        """Candidates over the files to read, from the sample's rate; None when no sampled file was read."""
        if self.sample_read == 0:
            return None
        return round(self.sample_candidates / self.sample_read * self.to_read)

    def lines(self) -> list[str]:
        lines = [
            f"{self.listed} files listed in the range, {self.resolved} already resolved, {self.to_read} to read "
            f"({self.retries} retries)"
            + (f", {self.remainder} left for a later invocation" if self.remainder else "")
            + f", {self.bytes_to_read / 1e9:.2f} GB to download"
        ]
        if self.sampled:
            per_file = self.sample_seconds / self.sampled
            lines.append(
                f"sampled {self.sampled} files spread over the {self.to_read} to read: {per_file:.1f} s a file measured; "
                f"reading them takes about {_hours(per_file * self.to_read)}"
            )
        candidates = self.candidates()
        if candidates is None:
            lines.append("candidates: no sampled file was read, so no estimate")
        else:
            typical, slow = scrape_seconds(candidates)
            lines.append(
                f"candidates (an estimate from the sample, likely high: a dry read dedups only within its "
                f"sample, not against stored rows): about {candidates} ({self.sample_candidates} in {self.sample_read} sampled files)"
            )
            lines.append(
                f"scrape time for them: slow case {_hours(slow)} (SCRAPE_DELAY_SECONDS "
                f"{settings.scrape_delay_seconds:g} s + a {REQUEST_TIMEOUT_SECONDS} s timeout each; not a bound), "
                f"typical {_hours(typical)} ({TYPICAL_SCRAPE_SECONDS:g} s each)"
            )
        return lines


class BackfillRefused(ValueError):
    """A backfill refused before any run starts: its range, file bound or sample size (#394)."""


def backfill_bounds(start: date, end: date | None, oldest_live: str | None, now: datetime) -> tuple[str, str]:
    """A backfill's range as stamps `[start, end)` (#394, D079).

    `end` defaults to the oldest live row's stamp. Refused (BackfillRefused): no live row and no `end`; an `end`
    after today (UTC), which could reach the newest listed file a first live run reads, or after the
    oldest live row; a start not before the end; a range over BACKFILL_MAX_DAYS; a start more than
    BACKFILL_REACH_DAYS before now (the refusal bound, inside the master-list tail's reach).
    With a live row, the range ends below it; with none, it ends at or before today's midnight,
    and a first live run reads the newest listed file, which is not before that once GDELT has
    listed the day's first file (D079 §3).
    """
    start_stamp = start.strftime("%Y%m%d") + "000000"
    if end is None:
        if oldest_live is None:
            raise BackfillRefused("no live gkg_files row to end the backfill at; pass --end")
        end_stamp = oldest_live
    else:
        end_stamp = end.strftime("%Y%m%d") + "000000"
        today = now.astimezone(timezone.utc).date()
        if end > today:
            raise BackfillRefused(f"--end {end.isoformat()} is after today ({today.isoformat()}, UTC)")
        if oldest_live is not None and end_stamp > oldest_live:
            raise BackfillRefused(
                f"--end {end.isoformat()} is after the oldest live file, {oldest_live}; the live path reads from there"
            )
    if start_stamp >= end_stamp:
        raise BackfillRefused(f"--start {start.isoformat()} is not before the backfill's end, {end_stamp}")
    if stamp_time(end_stamp) - stamp_time(start_stamp) > timedelta(days=BACKFILL_MAX_DAYS):
        raise BackfillRefused(f"the range {start_stamp} to {end_stamp} is over {BACKFILL_MAX_DAYS} days")
    if now - stamp_time(start_stamp) > timedelta(days=BACKFILL_REACH_DAYS):
        raise BackfillRefused(
            f"--start {start.isoformat()} is more than {BACKFILL_REACH_DAYS} days ago; "
            "the master list's tail is not read that far back"
        )
    return start_stamp, end_stamp


def oldest_live_stamp(session) -> str | None:
    """The oldest live gkg_files row's stamp, where the live window may start at the earliest."""
    return session.query(func.min(GkgFile.stamp)).filter(GkgFile.run_mode == "live").scalar()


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


def load_range(session, start_stamp: str, end_stamp: str) -> dict[str, StateRow]:
    """The gkg_files rows stamped in `[start_stamp, end_stamp)`, live or backfill."""
    query = session.query(GkgFile).filter(GkgFile.stamp >= start_stamp, GkgFile.stamp < end_stamp)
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


def size_limit() -> int:
    """The largest listed file size the path downloads: the parser's unzipped cap, plus zip overhead."""
    cap = settings.gkg_max_uncompressed_bytes
    return cap + cap // 100 + _ZIP_OVERHEAD_BYTES


class LockHeld(Exception):
    """Another run holds the advisory lock asked for (the live lock, or the backfill lock)."""


class GkgCollector:
    """One live bulk GDELT run, or one backfill (module docstring)."""

    def __init__(
        self,
        database: Database | None = None,
        feed: GkgFeed | None = None,
        scraper: ArticleScraper | None = None,
        now: Callable[[], datetime] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.db = database or db
        self.feed = feed or GkgFeed()
        self.scraper = scraper or ArticleScraper()
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._clock = clock

    def collect(
        self,
        max_files: int | None = None,
        scrape_limit: int = 100,
        dry_run: bool = False,
    ) -> CollectionStats:
        """Read the files due, then scrape; one live collection run of source `gdelt_gkg`.

        A catch-up ceiling outside 1 to MAX_CATCHUP_DAYS (the master list's tail is not read past
        that many days), a stale limit under one minute, or a file bound under one raises
        ValueError before any run starts.
        """
        if not 1 <= settings.gkg_catchup_max_days <= MAX_CATCHUP_DAYS:
            raise ValueError(
                f"GKG_CATCHUP_MAX_DAYS is {settings.gkg_catchup_max_days}; it must be 1 to {MAX_CATCHUP_DAYS}"
            )
        if settings.gkg_stale_after_minutes < 1:
            raise ValueError(f"GKG_STALE_AFTER_MINUTES is {settings.gkg_stale_after_minutes}; it must be at least 1")
        max_files = settings.gkg_max_files_per_run if max_files is None else max_files
        if max_files < 1:
            raise ValueError(f"the run's file bound (GKG_MAX_FILES_PER_RUN or --max-files) is {max_files}; it must be at least 1")

        def body(stats: CollectionStats, run_id) -> None:
            self._read_files(stats, run_id, max_files=max_files, dry_run=dry_run)
            scrape_pending(self.db, self.scraper, limit=scrape_limit, dry_run=dry_run, stats=stats)

        return run_lifecycle(self.db, source=GKG_SOURCE, run_mode="live", dry_run=dry_run, body=body)

    @contextmanager
    def _advisory_lock(self, key: int):
        """Hold advisory lock `key` for the block, on a connection of its own; LockHeld if another run has it."""
        connection = self.db.engine.connect()
        held = False
        try:
            held = connection.execute(text("SELECT pg_try_advisory_lock(:key)"), {"key": key}).scalar()
            connection.commit()  # a session-level lock outlives the transaction; leave none open
            if not held:
                raise LockHeld
            yield
        finally:
            if held:
                connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
                connection.commit()
            connection.close()

    def _read_files(self, stats: CollectionStats, run_id, *, max_files: int, dry_run: bool) -> None:
        if dry_run:
            self._read_files_held(stats, run_id, max_files=max_files, dry_run=True)
            return
        try:
            with self._advisory_lock(LIVE_LOCK_KEY):
                self._read_files_held(stats, run_id, max_files=max_files, dry_run=False)
        except LockHeld:
            error = f"{GKG_SOURCE}: another live run holds the live lock; no file read"
            logger.error(error)
            stats.errors.append(error)

    def _read_files_held(self, stats: CollectionStats, run_id, *, max_files: int, dry_run: bool) -> None:
        now = self._now()
        stale_after = timedelta(minutes=settings.gkg_stale_after_minutes)
        ceiling = timedelta(days=settings.gkg_catchup_max_days)
        with self.db.get_session() as session:
            rows = load_rows(session, stamp_at(now - ceiling - timedelta(days=1)))
            oldest_live = oldest_live_stamp(session)
        plan = plan_run(
            rows, self.feed, now, max_files=max_files, stale_after=stale_after, ceiling=ceiling, oldest_live=oldest_live
        )
        run_errors = list(plan.errors)
        file_errors: list[str] = []
        try:
            self._read_planned(stats, run_id, plan, run_errors, file_errors, stale_after=stale_after, dry_run=dry_run)
        finally:
            # Kept whether or not the run raised: a skipped span or a stale feed is recorded only here
            for error in run_errors + file_errors:
                logger.error(error)
            stats.errors.extend(run_errors + file_errors)

    def _read_planned(self, stats, run_id, plan: RunPlan, run_errors, file_errors, *, stale_after, dry_run) -> None:
        logger.info(
            f"{GKG_SOURCE}: {len(plan.candidates)} files to read"
            + (f", {plan.remainder} left for a later run" if plan.remainder else "")
            + (" [DRY RUN]" if dry_run else "")
        )
        for candidate in plan.candidates:
            logger.info(
                f"{GKG_SOURCE}: candidate {candidate.listing.stamp} ({candidate.listing.size} bytes"
                + (", retry" if candidate.retry else "")
                + ")"
            )

        seen_ids: set[str] = set()
        seen_titles: set[str] = set()
        touched: set[str] = set()
        new_claims: set[str] = set()
        for candidate in plan.candidates:
            if dry_run:
                self._dry_read(candidate.listing, stats, seen_ids, seen_titles, file_errors)
            elif self._read(candidate, stats, run_id, seen_ids, seen_titles, file_errors, run_mode="live") is not None:
                touched.add(candidate.listing.stamp)
                if not candidate.retry:
                    new_claims.add(candidate.listing.stamp)

        metrics = stats.metrics
        if metrics.attempted == 0 and not file_errors:
            logger.info(no_fetch_message(GKG_SOURCE))
        elif metrics.attempted and metrics.failed == metrics.attempted:
            run_errors.insert(0, all_fetches_failed_error(GKG_SOURCE, metrics))

        if touched:
            first = min(stamp_day(stamp) for stamp in touched) - timedelta(days=_JUDGE_LOOKBACK_DAYS)
            with self.db.get_session() as session:
                after = load_rows(session, first.strftime("%Y%m%d") + "000000")
            for day in days_to_judge(after, touched, new_claims, stale_after):
                error = zero_match_error(after, day)
                if error:
                    run_errors.append(error)
                else:
                    logger.info(f"{GKG_SOURCE}: {day.isoformat()} complete with brand-matched articles")

        logger.info(
            f"{GKG_SOURCE} collection: {metrics.attempted} files, {metrics.failed} failed {dict(metrics.failures)}, "
            f"{metrics.retried} retried ({metrics.recovered} recovered), {metrics.returned} brand-matched, "
            f"{stats.articles_fetched} new, dropped {dict(metrics.dropped)}, {metrics.unparseable} unparseable"
        )

    def backfill(
        self,
        start: date,
        end: date | None = None,
        max_files: int | None = None,
        dry_run: bool = False,
        sample_files: int = DRY_SAMPLE_FILES,
    ) -> CollectionStats:
        """Read the files from `start` up to `end` (default: the oldest live row); one backfill run (#394, D079).

        The range is refused before any run starts (`backfill_bounds`), as is a file bound or a
        sample size under one; refusals raise BackfillRefused. A dry run takes no lock, writes no row,
        and reports the plan's counts and a sample's measurements (`BackfillEstimate`). A backfill
        does not scrape.
        """
        if max_files is not None and max_files < 1:
            raise BackfillRefused(f"--max-files is {max_files}; it must be at least 1")
        if sample_files < 1:
            raise BackfillRefused(f"--sample-files is {sample_files}; it must be at least 1")
        now = self._now()
        with self.db.get_session() as session:
            oldest_live = oldest_live_stamp(session)
        start_stamp, end_stamp = backfill_bounds(start, end, oldest_live, now)

        def body(stats: CollectionStats, run_id) -> None:
            if dry_run:
                self._backfill_held(stats, run_id, start_stamp, end_stamp, now, max_files=max_files, dry_run=True, sample_files=sample_files)
                return
            try:
                with self._advisory_lock(BACKFILL_LOCK_KEY):
                    self._backfill_held(stats, run_id, start_stamp, end_stamp, now, max_files=max_files, dry_run=False, sample_files=sample_files)
            except LockHeld:
                error = f"{GKG_SOURCE}: another backfill holds the backfill lock; no file read"
                logger.error(error)
                stats.errors.append(error)

        return run_lifecycle(self.db, source=GKG_SOURCE, run_mode="backfill", dry_run=dry_run, body=body)

    def _backfill_listing(self, start_stamp: str, end_stamp: str, now: datetime) -> list[GkgListing]:
        """The master list's files in `[start_stamp, end_stamp)`, the tail read sized to reach the start."""
        days_back = (now - stamp_time(start_stamp)).days + 1
        start_bytes = min(TAIL_BYTES_PER_DAY * days_back, BACKFILL_TAIL_MAX_BYTES)
        listed = self.feed.since(previous_slot(start_stamp), max_bytes=BACKFILL_TAIL_MAX_BYTES, start_bytes=start_bytes)
        return [listing for listing in listed if start_stamp <= listing.stamp < end_stamp]

    def _backfill_held(self, stats, run_id, start_stamp, end_stamp, now, *, max_files, dry_run, sample_files) -> None:
        run_errors: list[str] = []
        file_errors: list[str] = []
        try:
            try:
                listed = self._backfill_listing(start_stamp, end_stamp, now)
            except ListingError as e:
                run_errors.append(f"{GKG_SOURCE}: could not read the file list: {e}")
                return
            with self.db.get_session() as session:
                rows = load_range(session, start_stamp, end_stamp)
            plan = plan_backfill(rows, listed, max_files=max_files)
            logger.info(
                f"{GKG_SOURCE} backfill {start_stamp} to {end_stamp} (exclusive): {len(listed)} files listed, "
                f"{len(plan.candidates)} to read"
                + (f", {plan.remainder} left for a later invocation" if plan.remainder else "")
                + (" [DRY RUN]" if dry_run else "")
            )
            if dry_run:
                self._backfill_dry(stats, listed, rows, plan, sample_files, file_errors)
            else:
                self._backfill_read(stats, run_id, listed, plan, run_errors, file_errors, start_stamp, end_stamp)
        finally:
            for error in run_errors + file_errors:
                logger.error(error)
            stats.errors.extend(run_errors + file_errors)

    def _backfill_dry(self, stats, listed, rows, plan: RunPlan, sample_files, file_errors) -> None:
        """Read a sample spread over the planned files (with --max-files, that chunk) and log the estimate (no row written)."""
        sample = [plan.candidates[i] for i in sample_indices(len(plan.candidates), sample_files)]
        seen_ids: set[str] = set()
        seen_titles: set[str] = set()
        began = self._clock()
        for candidate in sample:
            self._dry_read(candidate.listing, stats, seen_ids, seen_titles, file_errors)
        elapsed = self._clock() - began
        listed_stamps = {listing.stamp for listing in listed}
        estimate = BackfillEstimate(
            listed=len(listed),
            resolved=sum(1 for stamp, row in rows.items() if stamp in listed_stamps and row.status != "failed"),
            to_read=len(plan.candidates),
            retries=sum(1 for c in plan.candidates if c.retry),
            remainder=plan.remainder,
            bytes_to_read=sum(c.listing.size for c in plan.candidates),
            sampled=len(sample),
            sample_read=stats.metrics.succeeded,
            sample_seconds=elapsed,
            sample_candidates=stats.articles_fetched,
        )
        for line in estimate.lines():
            logger.info(f"[DRY RUN] {GKG_SOURCE} backfill: {line}")

    def _backfill_read(self, stats, run_id, listed, plan: RunPlan, run_errors, file_errors, start_stamp, end_stamp) -> None:
        seen_ids: set[str] = set()
        seen_titles: set[str] = set()
        touched: set[str] = set()
        per_day: dict[date, list[int]] = {}
        streak = 0
        for position, candidate in enumerate(plan.candidates):
            outcome = self._read(candidate, stats, run_id, seen_ids, seen_titles, file_errors, run_mode="backfill")
            if outcome is None:
                continue
            touched.add(candidate.listing.stamp)
            counts = per_day.setdefault(stamp_day(candidate.listing.stamp), [0, 0, 0])
            counts[0] += 1
            counts[1] += outcome.returned
            counts[2] += outcome.new
            streak = streak + 1 if outcome.status == "failed" else 0
            if streak >= BACKFILL_FAILURE_STREAK:
                not_read = len(plan.candidates) - position - 1
                run_errors.append(
                    f"{GKG_SOURCE}: backfill stopped after {streak} failed files in a row; "
                    f"{not_read} planned files not read (and {plan.remainder} beyond this invocation's --max-files); "
                    "the failed files are retried by later invocations (all at once without --max-files, a quarter of --max-files at a time with it)"
                )
                break

        metrics = stats.metrics
        if metrics.attempted == 0 and not file_errors:
            logger.info(no_fetch_message(GKG_SOURCE))
        elif metrics.attempted and metrics.failed == metrics.attempted:
            run_errors.insert(0, all_fetches_failed_error(GKG_SOURCE, metrics))

        for day in sorted(per_day):
            files, returned, new = per_day[day]
            logger.info(f"{GKG_SOURCE} backfill {day.isoformat()}: {files} files read, {returned} brand-matched, {new} new")
        if touched:
            with self.db.get_session() as session:
                after = load_range(session, start_stamp, end_stamp)
            for day in backfill_days_to_judge(after, {listing.stamp for listing in listed}, touched, end_stamp):
                error = zero_match_error(after, day)
                if error:
                    run_errors.append(error)
                else:
                    logger.info(f"{GKG_SOURCE}: {day.isoformat()} complete with brand-matched articles")

        logger.info(
            f"{GKG_SOURCE} backfill: {metrics.attempted} files, {metrics.failed} failed {dict(metrics.failures)}, "
            f"{metrics.retried} retried ({metrics.recovered} recovered), {metrics.returned} brand-matched, "
            f"{stats.articles_fetched} new, dropped {dict(metrics.dropped)}, {metrics.unparseable} unparseable"
        )
        with self.db.get_session() as session:
            pending = self.db.count_articles_pending_scrape(session)
        logger.info(f"{GKG_SOURCE} backfill: {scrape_time_line(pending)}")

    def _fetch(self, listing: GkgListing) -> FetchResult:
        """One file's result: refused unread when its listed size is over the limit, else downloaded and parsed."""
        limit = size_limit()
        if listing.size > limit:
            return FetchResult(
                failure=FetchFailure.PARSE,
                detail=f"{listing.stamp} is listed at {listing.size} bytes, over the {limit} a parseable file can be",
            )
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

    def _read(self, candidate, stats, run_id, seen_ids, seen_titles, file_errors, *, run_mode: str) -> ReadOutcome | None:
        """Read one file; None when another run holds or resolved it (nothing touched).

        A new file's row is claimed under `run_mode`; a retried row keeps the mode it has.
        """
        listing = candidate.listing
        ids, titles = set(seen_ids), set(seen_titles)
        try:
            with self.db.get_session() as session:
                row = self._claim(session, candidate, run_id, run_mode=run_mode)
                if row is None:
                    logger.info(f"{GKG_SOURCE}: {listing.stamp} is held or resolved by another run; skipped")
                    return None
                result = self._fetch(listing)
                stats.metrics.record(result)
                row.attempts += 1
                row.run_id = run_id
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
            file_errors.append(f"{GKG_SOURCE}: file {listing.stamp} raised {type(e).__name__}: {e}")
            self._record_error(listing, run_id, run_mode=run_mode)
            return ReadOutcome("failed")

        if saved is None:
            file_errors.append(_file_error(listing, result))
            return ReadOutcome("refused" if result.failure is FetchFailure.PARSE else "failed")
        counts.add_to(stats)
        add_saved(stats, saved)
        seen_ids.update(ids)
        seen_titles.update(titles)
        logger.info(
            f"{GKG_SOURCE}: {listing.stamp} processed: {len(result.articles)} brand-matched, {saved['new']} new"
        )
        return ReadOutcome("processed", returned=len(result.articles), new=saved["new"])

    def _claim(self, session, candidate: Candidate, run_id, *, run_mode: str) -> GkgFile | None:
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

    def _record_error(self, listing: GkgListing, run_id, *, run_mode: str) -> None:
        """Mark a file whose transaction raised as `failed`, in a fresh transaction (D076 §3).

        Updates only a row still `failed` (or inserts one, under `run_mode`), so a file another run
        has since processed is left as it is, and never changes a row's run mode. If this write
        fails too, the run raises.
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
                "processed_at": statement.excluded.processed_at,
            },
            where=table.c.status == "failed",
        )
        try:
            with self.db.get_session() as session:
                session.execute(statement)
        except Exception as e:
            # Stop the run (it ends failed): a file left with no row must not be passed by a
            # later file the run would commit (the window re-reads it, but not silently)
            logger.error(f"{GKG_SOURCE}: could not record {listing.stamp} as failed: {type(e).__name__}: {e}")
            raise


def _file_error(listing: GkgListing, result: FetchResult) -> str:
    return f"{GKG_SOURCE}: file {listing.stamp} {result.failure.value} ({result.detail})"
