"""Which GKG files a run reads, which days it judges, and the CLI (#392, D076).

Pure planning and judging over StateRow snapshots and a FakeGdelt feed; the database-backed
behavior (one transaction per file, claims, run records) is in tests/test_gkg_collector_db.py.
"""

import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.data_collection.collector import CollectionStats, all_fetches_failed_error, no_fetch_message
from src.data_collection.fetch_failures import GKG_SOURCE, SourceRunMetrics
from src.data_collection.gkg_collector import StateRow, day_complete, days_to_judge, plan_run, zero_match_error
from src.data_collection.gkg_feed import GKG_HOST, ListingError, stamp_day, stamp_time
from tests.test_collection_fetch_failures import _restore_httpx_log_levels  # noqa: F401
from tests.test_gkg_feed import FakeGdelt, gkg_file, stamps_from

import scripts.collect_news as collect_news

GAP = timedelta(minutes=90)
STALE = timedelta(minutes=90)
CEILING = timedelta(days=3)


def state(stamp, status="processed", run_mode="live", returned=1):
    return StateRow(
        stamp=stamp,
        status=status,
        run_mode=run_mode,
        url=f"https://{GKG_HOST}/gdeltv2/{stamp}.gkg.csv.zip",
        size=10,
        md5="a" * 32,
        articles_returned=returned if status == "processed" else None,
    )


def rows_of(*rows):
    return {row.stamp: row for row in rows}


def fresh(stamp):
    """A clock a few minutes after `stamp`."""
    return stamp_time(stamp) + timedelta(minutes=5)


def plan(rows, fake, now, max_files=48):
    return plan_run(rows, fake.feed(), now, max_files=max_files, stale_after=STALE, ceiling=CEILING)


def stamps(plan_):
    return [c.listing.stamp for c in plan_.candidates]


# Planning


def test_a_first_live_run_reads_only_the_newest_file():
    listed = stamps_from("20261218000000", 8)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan({}, fake, fresh(listed[-1]))
    assert stamps(result) == [listed[-1]] and result.errors == [] and result.remainder == 0


def test_a_missed_run_catches_up_in_order():
    listed = stamps_from("20261218000000", 8)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[2])), fake, fresh(listed[-1]))
    assert stamps(result) == listed[3:]


def test_every_live_run_reads_the_master_tail_for_its_window():
    listed = stamps_from("20261218000000", 2)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[0])), fake, fresh(listed[-1]))
    assert stamps(result) == [listed[1]]
    assert any("masterfilelist" in str(r.url) for r in fake.requests)


def test_a_file_missing_below_the_newest_row_inside_the_window_is_read():
    listed = stamps_from("20261218000000", 6)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(state(listed[0]), state(listed[1]), state(listed[3]), state(listed[4]))
    result = plan(rows, fake, fresh(listed[-1]))
    assert stamps(result) == [listed[2], listed[5]]
    assert [c.retry for c in result.candidates] == [False, False]


def test_a_refused_row_deleted_inside_the_window_is_read_again():
    listed = stamps_from("20261218000000", 4)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(state(listed[0]), state(listed[2]), state(listed[3]))  # listed[1] was refused, its row deleted
    assert stamps(plan(rows, fake, fresh(listed[-1]))) == [listed[1]]


def test_a_master_list_lagging_lastupdate_leaves_its_files_for_a_later_run():
    listed = stamps_from("20261218000000", 5)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    original = fake.master_text
    fake.master_text = lambda: original().replace(fake.line(listed[2]).encode() + b"\n", b"").replace(
        fake.line(listed[3]).encode() + b"\n", b""
    )
    first = plan(rows_of(state(listed[0])), fake, fresh(listed[-1]))
    assert stamps(first) == [listed[1], listed[4]]
    fake.master_text = original
    rows = rows_of(state(listed[0]), state(listed[1]), state(listed[4]))
    assert stamps(plan(rows, fake, fresh(listed[-1]))) == [listed[2], listed[3]]


def test_a_file_before_the_first_live_row_is_not_read():
    listed = stamps_from("20261218000000", 6)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[3])), fake, fresh(listed[-1]))
    assert stamps(result) == listed[4:]


def test_no_new_file_on_a_fresh_feed_is_neither_a_candidate_nor_an_error():
    listed = stamps_from("20261218000000", 2)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[1])), fake, fresh(listed[-1]))
    assert result.candidates == [] and result.errors == []


def test_the_bound_is_honored_and_the_rest_is_counted():
    listed = stamps_from("20261218000000", 10)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[0])), fake, fresh(listed[-1]), max_files=4)
    assert stamps(result) == listed[1:5] and result.remainder == 5


def test_failed_rows_are_retried_oldest_first_even_behind_the_newest_row():
    listed = stamps_from("20261218000000", 6)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(state(listed[0]), state(listed[1], "failed"), state(listed[2]), state(listed[3]))
    result = plan(rows, fake, fresh(listed[-1]))
    assert stamps(result) == [listed[1], listed[4], listed[5]]
    assert [c.retry for c in result.candidates] == [True, False, False]


def test_retries_are_taken_oldest_first_whatever_order_the_rows_come_in():
    listed = stamps_from("20261218000000", 10)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(*[state(s, "failed") for s in reversed(listed[1:9])], state(listed[0]), state(listed[9]))
    result = plan(rows, fake, fresh(listed[-1]), max_files=8)
    assert stamps(result) == listed[1:3]  # a quarter of 8, oldest first
    assert result.remainder == 6


def test_retries_take_at_most_a_quarter_of_the_run_so_new_files_are_read():
    listed = stamps_from("20261218000000", 60)
    fake = FakeGdelt({s: b"x" for s in listed})
    rows = rows_of(state(listed[0]), *[state(s, "failed") for s in listed[1:50]])
    result = plan(rows, fake, fresh(listed[-1]), max_files=48)
    retried = [c.listing.stamp for c in result.candidates if c.retry]
    assert retried == listed[1:13] and len(result.candidates) == 22  # 12 retries and the 10 new files
    assert [c.listing.stamp for c in result.candidates if not c.retry] == listed[50:]


@pytest.mark.parametrize("max_files, slots", [(1, 1), (3, 1), (4, 1), (8, 2), (48, 12)])
def test_retry_slots(max_files, slots):
    from src.data_collection.gkg_collector import retry_slots

    assert retry_slots(max_files) == slots


def test_a_backfill_failed_row_is_not_a_live_retry():
    listed = stamps_from("20261218000000", 3)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(state(listed[0]), state(listed[1], "failed", run_mode="backfill"), state(listed[2]))
    assert plan(rows, fake, fresh(listed[-1])).candidates == []


def test_processed_and_refused_rows_are_not_read_again():
    listed = stamps_from("20261218000000", 4)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(state(listed[0]), state(listed[1], "refused"), state(listed[2]))
    result = plan(rows, fake, fresh(listed[-1]))
    assert stamps(result) == [listed[3]]


def test_backfill_rows_do_not_move_the_live_anchor_and_are_not_read_again():
    listed = stamps_from("20261218000000", 6)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(state(listed[0]), state(listed[3], run_mode="backfill"))
    result = plan(rows, fake, fresh(listed[-1]))
    assert stamps(result) == [listed[1], listed[2], listed[4], listed[5]]


def test_backfill_rows_alone_leave_a_live_run_starting_at_the_newest_file():
    listed = stamps_from("20261218000000", 6)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[0], run_mode="backfill")), fake, fresh(listed[-1]))
    assert stamps(result) == [listed[-1]]


def test_a_stale_feed_is_a_run_error():
    listed = stamps_from("20261218000000", 2)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[1])), fake, stamp_time(listed[1]) + timedelta(minutes=91))
    assert len(result.errors) == 1 and "stale feed" in result.errors[0] and "91 minutes" in result.errors[0]


def test_a_feed_at_the_stale_limit_is_not_stale():
    listed = stamps_from("20261218000000", 2)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[1])), fake, stamp_time(listed[1]) + STALE)
    assert result.errors == []


def test_a_backlog_past_the_ceiling_is_skipped_and_reported():
    listed = stamps_from("20261214000000", 4 * 24 * 4 + 1)  # four days and a slot
    fake = FakeGdelt({s: b"x" for s in listed})
    now = fresh(listed[-1])
    result = plan(rows_of(state(listed[0])), fake, now, max_files=1000)
    floor = (now - CEILING).replace(minute=0, second=0).strftime("%Y%m%d%H%M%S")
    assert len(result.errors) == 1 and "catch-up ceiling" in result.errors[0]
    assert f"files after {listed[0]} through" in result.errors[0]
    assert stamps(result)[0] > floor and stamps(result)[-1] == listed[-1]
    assert all(stamp_time(s) > now - CEILING - timedelta(minutes=15) for s in stamps(result))


def test_a_listing_failure_is_a_run_error_and_failed_rows_are_still_retried():
    listed = stamps_from("20261218000000", 3)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    fake.lastupdate_status = 503
    result = plan(rows_of(state(listed[0], "failed")), fake, fresh(listed[-1]))
    assert stamps(result) == [listed[0]]
    assert len(result.errors) == 1 and "could not read the file list" in result.errors[0]


def test_a_master_list_failure_is_a_run_error_and_the_newest_file_is_still_read():
    listed = stamps_from("20261218000000", 5)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    fake.master_status = 200
    result = plan(rows_of(state(listed[0])), fake, fresh(listed[-1]))
    assert stamps(result) == [listed[-1]] and "could not read the file list" in result.errors[0]


# Judging days

DAY = stamps_from("20261217000000", 96)
NEXT = stamps_from("20261218000000", 4)
PREVIOUS = "20261216234500"


def whole_day(returned=1, status="processed"):
    return rows_of(state(PREVIOUS), *[state(s, status, returned=returned) for s in DAY], state(NEXT[0]))


def test_a_day_with_every_file_resolved_and_a_later_one_is_complete():
    assert day_complete(whole_day(), stamp_day(DAY[0]), GAP)


def test_a_day_with_no_later_file_is_not_complete():
    rows = whole_day()
    del rows[NEXT[0]]
    assert not day_complete(rows, stamp_day(DAY[0]), GAP)


def test_a_day_whose_only_later_file_failed_is_not_complete():
    rows = whole_day()
    rows[NEXT[0]] = state(NEXT[0], "failed")
    assert not day_complete(rows, stamp_day(DAY[0]), GAP)


def test_a_day_with_a_failed_file_is_not_complete():
    rows = whole_day()
    rows[DAY[40]] = state(DAY[40], "failed")
    assert not day_complete(rows, stamp_day(DAY[0]), GAP)


def test_a_day_tracking_began_on_is_not_complete():
    rows = whole_day()
    del rows[PREVIOUS]
    assert not day_complete(rows, stamp_day(DAY[0]), GAP)


def test_a_day_cut_by_a_gap_is_not_complete():
    rows = whole_day()
    for s in DAY[10:20]:
        del rows[s]
    assert not day_complete(rows, stamp_day(DAY[0]), GAP)


def test_a_few_missing_slots_do_not_stop_a_day_being_judged():
    rows = whole_day()
    for s in (DAY[10], DAY[11], DAY[50]):
        del rows[s]
    assert day_complete(rows, stamp_day(DAY[0]), GAP)


def test_the_run_that_completes_a_day_judges_it_and_a_later_run_does_not():
    rows = whole_day()
    assert days_to_judge(rows, {NEXT[0]}, {NEXT[0]}, GAP) == [stamp_day(DAY[0])]
    rows.update(rows_of(*[state(s) for s in NEXT[1:]]))
    assert days_to_judge(rows, set(NEXT[1:]), set(NEXT[1:]), GAP) == []


def test_retrying_a_failed_file_of_a_past_day_judges_that_day():
    rows = whole_day()
    assert days_to_judge(rows, {DAY[30]}, set(), GAP) == [stamp_day(DAY[0])]


def test_a_new_claim_the_day_depends_on_counts_as_absent_before_the_run():
    rows = whole_day()  # PREVIOUS was newly claimed by this run: before it, nothing preceded the day
    assert days_to_judge(rows, {PREVIOUS}, {PREVIOUS}, GAP) == [stamp_day(DAY[0])]
    # Retried, the row existed before the run (failed), so the day was already complete and judged
    assert days_to_judge(rows, {PREVIOUS}, set(), GAP) == []


def test_a_new_claim_filling_a_gap_counts_as_absent_before_the_run():
    rows = whole_day()
    gap = DAY[20:30]  # newly read this run, after a gap the window healed
    assert days_to_judge(rows, set(gap), set(gap), GAP) == [stamp_day(DAY[0])]


def test_a_partial_day_is_not_judged():
    rows = rows_of(state(PREVIOUS), *[state(s, returned=0) for s in DAY[:48]])
    assert days_to_judge(rows, set(DAY[:48]), set(DAY[:48]), GAP) == []


def test_a_completed_day_with_no_article_is_a_run_error():
    rows = whole_day(returned=0)
    error = zero_match_error(rows, stamp_day(DAY[0]))
    assert error == f"{GKG_SOURCE}: no brand-matched article in the 96 processed files of 2026-12-17"
    assert zero_match_error(whole_day(), stamp_day(DAY[0])) is None


def test_refused_files_are_not_evidence_of_articles():
    rows = whole_day(returned=0)
    rows[DAY[5]] = state(DAY[5], "refused")
    assert "95 processed files" in zero_match_error(rows, stamp_day(DAY[0]))


# Wording by unit (#391 deferral 3)


def test_errors_and_logs_name_the_source_unit():
    metrics = SourceRunMetrics(attempted=2, failures={"checksum": 2})
    assert all_fetches_failed_error(GKG_SOURCE, metrics) == f"{GKG_SOURCE}: all 2 files failed (checksum=2)"
    assert all_fetches_failed_error("newsdata", metrics) == "newsdata: all 2 calls failed (checksum=2)"
    assert no_fetch_message(GKG_SOURCE) == f"{GKG_SOURCE}: no file was read this run"
    assert no_fetch_message("newsdata") == "newsdata: no API call was made this run"


# CLI


class LiveCall(BaseException):
    """A CLI test reached a real collector, scraper or database.

    A BaseException, so collect_news.main()'s `except Exception` cannot turn it into exit 1 and
    let a refusal test pass: a leak fails the test instead of running a live collection against
    whatever database the environment names.
    """


def _no_live(name):
    def refuse(*args, **kwargs):
        raise LiveCall(f"collect_news.{name} was called from a CLI test")

    return refuse


def run_cli(*argv, stats=None, scrape=None, newsdata_api_key=""):
    """collect_news.main() with every live path stubbed: GkgCollector by a mock; NewsCollector,
    scrape_pending (unless `scrape` is given), ArticleScraper and db by stubs that raise LiveCall."""
    collector = MagicMock()
    collector.collect.return_value = stats or CollectionStats()
    with (
        patch.object(sys, "argv", ["collect_news.py", *argv]),
        patch.object(collect_news, "GkgCollector", lambda: collector),
        patch.object(collect_news, "NewsCollector", _no_live("NewsCollector")),
        patch.object(collect_news, "scrape_pending", scrape if scrape is not None else _no_live("scrape_pending")),
        patch.object(collect_news, "ArticleScraper", MagicMock),
        patch.object(collect_news, "db", MagicMock(side_effect=_no_live("db"), **{"get_session.side_effect": _no_live("db")})),
        patch.object(collect_news, "settings", SimpleNamespace(newsdata_api_key=newsdata_api_key, max_api_calls_per_day=200)),
    ):
        return collect_news.main(), collector


def test_the_bulk_source_runs_the_gkg_collector():
    code, collector = run_cli("--source", GKG_SOURCE, "--max-files", "4", "--dry-run", "--scrape-limit", "7")
    assert code == 0
    collector.collect.assert_called_once_with(max_files=4, scrape_limit=7, dry_run=True)


def test_recorded_errors_exit_2():
    stats = CollectionStats()
    stats.errors.append(f"{GKG_SOURCE}: stale feed")
    code, _ = run_cli("--source", GKG_SOURCE, stats=stats)
    assert code == 2


@pytest.mark.parametrize(
    "flags",
    [["--max-calls", "3"], ["--with-keywords"]],
)
def test_call_options_are_refused_with_the_bulk_source(flags):
    code, collector = run_cli("--source", GKG_SOURCE, *flags)
    assert code == 1 and not collector.collect.called


@pytest.mark.parametrize(
    "argv",
    [
        ["--source", "gdelt"],
        ["--source", GKG_SOURCE, "--timespan", "6h"],
        ["--source", GKG_SOURCE, "--start-date", "2026-12-01"],
        ["--source", GKG_SOURCE, "--end-date", "2026-12-02"],
    ],
)
def test_the_deleted_doc_source_and_its_flags_are_refused(argv):
    """The DOC client is deleted (#393, D077): its source and flags are argparse errors."""
    with pytest.raises(SystemExit) as raised:
        run_cli(*argv)
    assert raised.value.code == 2


def test_max_files_is_refused_with_another_source():
    """With a NewsData key set, nothing but the refusal stops the run: without it, NewsCollector is
    reached and raises LiveCall."""
    code, collector = run_cli("--source", "newsdata", "--max-files", "3", newsdata_api_key="test-key")
    assert code == 1 and not collector.collect.called


def test_max_files_must_be_positive():
    code, collector = run_cli("--source", GKG_SOURCE, "--max-files", "0")
    assert code == 1 and not collector.collect.called


def test_max_files_is_refused_with_scrape_only():
    code, collector = run_cli("--source", GKG_SOURCE, "--scrape-only", "--max-files", "3")
    assert code == 1 and not collector.collect.called


def test_scrape_only_with_the_bulk_source_scrapes_without_an_api_client():
    scrape = MagicMock(return_value=CollectionStats())
    code, collector = run_cli("--source", GKG_SOURCE, "--scrape-only", "--scrape-limit", "7", scrape=scrape)
    assert code == 0 and not collector.collect.called
    assert scrape.call_args.kwargs == {"limit": 7, "dry_run": False}


def test_a_cli_test_that_reaches_a_live_collector_fails_loudly():
    with pytest.raises(LiveCall, match="NewsCollector"):
        run_cli("--source", "newsdata", "--scrape-only")


# The catch-up ceiling's bound and the other run settings (D076 amendment §2)


@pytest.mark.parametrize(
    "days, files, stale, max_files, refused",
    [
        (0, 48, 90, None, "GKG_CATCHUP_MAX_DAYS"),
        (31, 48, 90, None, "GKG_CATCHUP_MAX_DAYS"),
        (-1, 48, 90, None, "GKG_CATCHUP_MAX_DAYS"),
        (3, 0, 90, None, "GKG_MAX_FILES_PER_RUN"),
        (3, -4, 90, None, "GKG_MAX_FILES_PER_RUN"),
        (3, 48, 90, 0, "--max-files"),
        (3, 48, 0, None, "GKG_STALE_AFTER_MINUTES"),
    ],
)
def test_run_settings_outside_their_bounds_refuse_the_run_before_it_starts(days, files, stale, max_files, refused, monkeypatch):
    from src.data_collection import gkg_collector

    monkeypatch.setattr(
        gkg_collector,
        "settings",
        SimpleNamespace(gkg_catchup_max_days=days, gkg_max_files_per_run=files, gkg_stale_after_minutes=stale),
    )
    database = MagicMock()
    with pytest.raises(ValueError, match=refused):
        gkg_collector.GkgCollector(database=database, feed=MagicMock(), scraper=MagicMock()).collect(max_files=max_files)
    assert not database.create_collection_run.called and not database.init_db.called


# A listed size no parseable file can have (D076 amendment §4)


def test_a_file_listed_over_the_size_limit_is_refused_without_a_request():
    from src.data_collection.gkg_collector import GkgCollector, size_limit
    from src.data_collection.gkg_feed import GkgListing

    fake = FakeGdelt({s: gkg_file(s) for s in stamps_from("20261218000000", 1)})
    collector = GkgCollector(database=MagicMock(), feed=fake.feed(), scraper=MagicMock())
    listing = GkgListing("20261218000000", size_limit() + 1, "a" * 32, f"https://{GKG_HOST}/gdeltv2/20261218000000.gkg.csv.zip")
    result = collector._fetch(listing)
    assert result.failure.value == "parse" and "over the" in result.detail
    assert fake.requests == []
    collector._fetch(GkgListing(listing.stamp, size_limit(), listing.md5, listing.url))
    assert fake.file_requests(listing.stamp) == 1  # at the limit, it is downloaded


# Only a unique violation is a duplicate article (D076 amendment §4)


def integrity_error(pgcode, constraint=None):
    from sqlalchemy.exc import IntegrityError

    orig = SimpleNamespace(pgcode=pgcode, diag=SimpleNamespace(constraint_name=constraint))
    return IntegrityError("INSERT", {}, orig)


def test_a_unique_violation_is_counted_as_the_duplicate_its_index_names():
    from src.data_collection.collector import save_articles

    database = MagicMock()
    database.upsert_article.side_effect = [integrity_error("23505", "ix_articles_title_lower"), integrity_error("23505", "articles_pkey"), (None, "new")]
    saved = save_articles(database, MagicMock(), [MagicMock(), MagicMock(), MagicMock()])
    assert saved == {"new": 1, "duplicate_id": 1, "duplicate_title": 1}


@pytest.mark.parametrize("pgcode", ["23502", "23514", "23503", None])
def test_another_integrity_error_takes_the_error_path(pgcode):
    from sqlalchemy.exc import IntegrityError

    from src.data_collection.collector import save_articles

    database = MagicMock()
    database.upsert_article.side_effect = integrity_error(pgcode)
    session = MagicMock()
    with pytest.raises(IntegrityError):
        save_articles(database, session, [MagicMock()])
    assert session.begin_nested.return_value.rollback.called
    errors = []
    database.upsert_article.side_effect = [integrity_error(pgcode), (None, "new")]
    saved = save_articles(database, session, [MagicMock(), MagicMock()], on_error=lambda a, e: errors.append(e))
    assert len(errors) == 1 and saved["new"] == 1 and saved["duplicate_id"] == 0


def test_plan_run_uses_the_tables_oldest_live_row_for_the_window():
    listed = stamps_from("20261218000000", 8)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    rows = rows_of(state(listed[5]))  # the only live row loaded; the table's oldest is listed[1]
    without = plan(rows, fake, fresh(listed[-1]))
    with_oldest = plan_run(rows, fake.feed(), fresh(listed[-1]), max_files=48, stale_after=STALE, ceiling=CEILING, oldest_live=listed[1])
    assert stamps(without) == listed[6:]
    # The window now starts just before listed[1]; listed[1] itself has no row in `rows`, so it is due too
    assert stamps(with_oldest) == listed[1:5] + listed[6:]


# Guards the acceptance gate's mutation pass found loose (#392)


class StaticFeed:
    """A feed whose lastupdate names `latest` and whose master tail lists `tail`."""

    def __init__(self, latest, tail=()):
        self._latest, self._tail = latest, list(tail)

    def latest(self):
        return self._latest

    def since(self, after):
        return [listing for listing in self._tail if listing.stamp > after]


def test_a_lastupdate_file_below_the_window_is_not_read():
    from src.data_collection.gkg_feed import GkgListing

    listed = stamps_from("20261218000000", 6)
    regressed = GkgListing(listed[0], 10, "a" * 32, f"https://{GKG_HOST}/gdeltv2/{listed[0]}.gkg.csv.zip")
    rows = rows_of(state(listed[3]), state(listed[4]))  # the oldest live row is listed[3]
    result = plan_run(rows, StaticFeed(regressed), fresh(listed[4]), max_files=48, stale_after=timedelta(days=9), ceiling=CEILING, oldest_live=listed[3])
    assert result.candidates == []


def test_the_size_limit_is_the_parsers_cap_plus_zip_overhead(monkeypatch):
    from src.data_collection import gkg_collector

    monkeypatch.setattr(gkg_collector, "settings", SimpleNamespace(gkg_max_uncompressed_bytes=1_000_000))
    assert gkg_collector.size_limit() == 1_000_000 + 10_000 + 64 * 1024


# Backfill (#394, D079): planning, day judging, bounds, the dry run's estimate, the CLI


def listing_of(stamp):
    return state(stamp).listing


def bf_plan(rows, listed, max_files=None):
    from src.data_collection.gkg_collector import plan_backfill

    return plan_backfill(rows, [listing_of(s) for s in listed], max_files=max_files)


BF = stamps_from("20261001000000", 12)


def test_a_backfill_plans_every_listed_file_with_no_row_oldest_first():
    result = bf_plan({}, list(reversed(BF)))
    assert stamps(result) == BF and result.remainder == 0 and result.errors == []


def test_a_backfill_skips_files_with_any_row_live_or_backfill():
    rows = rows_of(state(BF[1]), state(BF[2], run_mode="backfill"), state(BF[3], "refused", "backfill"), state(BF[4], "failed", "live"))
    assert stamps(bf_plan(rows, BF)) == [BF[0]] + BF[5:]


def test_a_backfill_retries_only_backfill_failed_rows():
    rows = rows_of(state(BF[1], "failed", "backfill"), state(BF[2], "failed", "live"))
    result = bf_plan(rows, BF)
    assert [(c.listing.stamp, c.retry) for c in result.candidates if c.retry] == [(BF[1], True)]
    assert BF[2] not in stamps(result)


def test_a_backfill_bound_chunks_the_range_and_counts_the_rest():
    first = bf_plan({}, BF, max_files=5)
    assert stamps(first) == BF[:5] and first.remainder == 7


def test_a_backfill_bound_caps_retries_at_a_quarter():
    rows = rows_of(*(state(s, "failed", "backfill") for s in BF[:6]))
    result = bf_plan(rows, BF, max_files=8)
    assert sum(c.retry for c in result.candidates) == 2 and len(result.candidates) == 8
    assert result.remainder == 4  # the four retries over the cap wait; the six new files are read


def test_a_resumed_backfill_reads_only_what_the_interrupted_one_left():
    done = rows_of(*(state(s, run_mode="backfill") for s in BF[:7]))
    assert stamps(bf_plan(done, BF)) == BF[7:]


def judge(rows, listed, touched, end_stamp="20261010000000"):
    from src.data_collection.gkg_collector import backfill_days_to_judge

    return backfill_days_to_judge(rows, set(listed), set(touched), end_stamp)


BF_DAY = stamps_from("20261005000000", 96)
BF_NEXT = stamps_from("20261006000000", 96)


def test_a_backfill_judges_a_touched_day_whose_listed_files_are_all_resolved():
    rows = rows_of(*(state(s, run_mode="backfill") for s in BF_DAY))
    assert judge(rows, BF_DAY, BF_DAY[-3:]) == [stamp_day(BF_DAY[0])]


def test_a_day_with_a_listed_file_unread_or_failed_is_not_judged():
    unread = rows_of(*(state(s, run_mode="backfill") for s in BF_DAY[:-1]))
    assert judge(unread, BF_DAY, BF_DAY[:5]) == []
    failed = rows_of(*(state(s, run_mode="backfill") for s in BF_DAY[:-1]), state(BF_DAY[-1], "failed", "backfill"))
    assert judge(failed, BF_DAY, BF_DAY[:5]) == []


def test_a_slot_gdelt_never_listed_does_not_stop_a_day_being_judged():
    listed = BF_DAY[:40] + BF_DAY[41:]
    rows = rows_of(*(state(s, run_mode="backfill") for s in listed))
    assert judge(rows, listed, listed[:1]) == [stamp_day(BF_DAY[0])]


def test_a_day_the_backfill_did_not_touch_is_not_judged_again():
    rows = rows_of(*(state(s, run_mode="backfill") for s in BF_DAY + BF_NEXT))
    assert judge(rows, BF_DAY + BF_NEXT, BF_NEXT[:1]) == [stamp_day(BF_NEXT[0])]


def test_the_day_of_an_end_that_is_not_midnight_is_never_judged():
    """D079 §6: the backfill reads only the part of that day before the end (the oldest live row)."""
    part = BF_DAY[:12]  # 00:00 to 02:45; the end is 03:00
    rows = rows_of(*(state(s, run_mode="backfill") for s in part))
    assert judge(rows, part, part, end_stamp=BF_DAY[12]) == []
    assert judge(rows, part, part, end_stamp=BF_NEXT[0]) == [stamp_day(BF_DAY[0])]  # a midnight end: judged


def test_a_refused_file_resolves_its_day():
    rows = rows_of(*(state(s, run_mode="backfill") for s in BF_DAY[:-1]), state(BF_DAY[-1], "refused", "backfill"))
    assert judge(rows, BF_DAY, BF_DAY[-1:]) == [stamp_day(BF_DAY[0])]


def bounds(start, end=None, oldest_live="20261219110000", now=datetime(2026, 12, 23, tzinfo=timezone.utc)):
    from src.data_collection.gkg_collector import backfill_bounds

    return backfill_bounds(start, end, oldest_live, now)


def test_a_backfill_ends_at_the_oldest_live_file_by_default():
    from datetime import date

    assert bounds(date(2026, 9, 28)) == ("20260928000000", "20261219110000")
    assert bounds(date(2026, 9, 28), date(2026, 12, 1)) == ("20260928000000", "20261201000000")
    assert bounds(date(2026, 9, 28), date(2026, 12, 1), oldest_live=None) == ("20260928000000", "20261201000000")


@pytest.mark.parametrize(
    "start, end, oldest_live, refusal",
    [
        ((2026, 9, 28), None, None, "no live gkg_files row"),
        ((2026, 9, 28), (2026, 12, 20), "20261219110000", "after the oldest live file"),
        ((2026, 12, 19), (2026, 12, 19), None, "not before"),
        ((2026, 12, 20), None, "20261219110000", "not before"),
        ((2026, 8, 1), (2026, 12, 1), None, "over 120 days"),
        ((2026, 6, 1), (2026, 7, 1), None, "more than 180 days ago"),
        ((2026, 12, 1), (2026, 12, 24), None, "after today"),
        ((2026, 12, 1), (2027, 1, 10), None, "after today"),
    ],
)
def test_a_backfill_range_is_refused_before_any_run_starts(start, end, oldest_live, refusal):
    from datetime import date

    from src.data_collection.gkg_collector import BackfillRefused

    with pytest.raises(BackfillRefused, match=refusal):
        bounds(date(*start), date(*end) if end else None, oldest_live=oldest_live)


def test_a_day_past_the_longest_range_or_the_furthest_start_is_refused():
    """Both sides of each bound (#394; #422's F6): 121 days of range, and a start 181 days back."""
    from datetime import date

    from src.data_collection.gkg_collector import BackfillRefused

    with pytest.raises(BackfillRefused, match="over 120 days"):
        bounds(date(2026, 8, 20), date(2026, 12, 19), oldest_live=None)  # 121 days
    with pytest.raises(BackfillRefused, match="more than 180 days ago"):
        bounds(date(2026, 6, 25), date(2026, 7, 1), oldest_live=None)  # 181 days before now


def test_the_longest_range_and_the_furthest_start_are_accepted():
    from datetime import date

    assert bounds(date(2026, 8, 21), date(2026, 12, 19), oldest_live=None)  # exactly 120 days
    assert bounds(date(2026, 6, 26), date(2026, 7, 1), oldest_live=None)  # exactly 180 days before now
    assert bounds(date(2026, 12, 1), date(2026, 12, 23), oldest_live=None) == ("20261201000000", "20261223000000")  # today


@pytest.mark.parametrize("n, k, expected", [(10, 3, [0, 4, 9]), (10, 1, [0]), (3, 5, [0, 1, 2]), (0, 5, []), (5, 0, [])])
def test_a_sample_is_spread_from_the_first_file_to_the_last(n, k, expected):
    from src.data_collection.gkg_collector import sample_indices

    assert sample_indices(n, k) == expected


def test_scrape_time_slow_case_is_the_delay_plus_the_scrapers_timeout(monkeypatch):
    from src.data_collection import gkg_collector

    monkeypatch.setattr(gkg_collector, "settings", SimpleNamespace(scrape_delay_seconds=2.0))
    assert gkg_collector.scrape_seconds(100) == (400.0, 100 * (2.0 + gkg_collector.REQUEST_TIMEOUT_SECONDS))
    assert gkg_collector.REQUEST_TIMEOUT_SECONDS == 30
    line = gkg_collector.scrape_time_line(900)
    assert line.startswith("900 articles pending scrape") and "typical 1.0 h" in line and "slow case 8.0 h" in line


def estimate(**overrides):
    from src.data_collection.gkg_collector import BackfillEstimate

    fields = dict(listed=100, resolved=10, to_read=90, retries=2, remainder=0, bytes_to_read=3_000_000_000,
                  sampled=9, sample_read=9, sample_seconds=18.0, sample_candidates=12)
    fields.update(overrides)
    return BackfillEstimate(**fields)


def test_the_dry_run_estimate_reports_counts_time_and_a_likely_high_estimate(monkeypatch):
    from src.data_collection import gkg_collector

    monkeypatch.setattr(gkg_collector, "settings", SimpleNamespace(scrape_delay_seconds=2.0))
    lines = estimate().lines()
    assert lines[0] == "100 files listed in the range, 10 already resolved, 90 to read (2 retries), 3.00 GB to download"
    assert "spread over the 90 to read: 2.0 s a file measured" in lines[1] and "about 0.1 h" in lines[1]
    assert "likely high" in lines[2] and "about 120" in lines[2]
    assert lines[3].startswith("scrape time for them: slow case 1.1 h") and "typical 0.1 h" in lines[3]


def test_the_estimate_scales_candidates_by_the_files_that_were_read():
    assert estimate(sample_read=6, sample_candidates=12).candidates() == 180
    assert estimate(sample_read=0, sample_candidates=0).candidates() is None
    assert any("no sampled file was read" in line for line in estimate(sample_read=0, sample_candidates=0).lines())


def test_an_estimate_names_what_a_bounded_run_leaves():
    assert "5 left for a later invocation" in estimate(remainder=5).lines()[0]


def run_backfill_cli(*argv):
    collector = MagicMock()
    collector.backfill.return_value = CollectionStats()
    with (
        patch.object(sys, "argv", ["collect_news.py", *argv]),
        patch.object(collect_news, "GkgCollector", lambda: collector),
        patch.object(collect_news, "NewsCollector", _no_live("NewsCollector")),
        patch.object(collect_news, "scrape_pending", _no_live("scrape_pending")),
        patch.object(collect_news, "db", MagicMock(side_effect=_no_live("db"), **{"get_session.side_effect": _no_live("db")})),
        patch.object(collect_news, "settings", SimpleNamespace(newsdata_api_key="test-key", max_api_calls_per_day=200)),
    ):
        return collect_news.main(), collector


def test_the_backfill_flag_runs_the_backfill_and_not_the_live_collection():
    from datetime import date

    code, collector = run_backfill_cli("--source", GKG_SOURCE, "--backfill", "--start", "2026-09-28", "--end", "2026-12-01",
                                       "--max-files", "50", "--dry-run", "--sample-files", "12")
    assert code == 0 and not collector.collect.called
    collector.backfill.assert_called_once_with(start=date(2026, 9, 28), end=date(2026, 12, 1), max_files=50, dry_run=True, sample_files=12)


def test_a_backfill_defaults_to_every_file_and_the_standard_sample():
    from datetime import date

    from src.data_collection.gkg_collector import DRY_SAMPLE_FILES

    code, collector = run_backfill_cli("--source", GKG_SOURCE, "--backfill", "--start", "2026-09-28")
    assert code == 0
    collector.backfill.assert_called_once_with(start=date(2026, 9, 28), end=None, max_files=None, dry_run=False, sample_files=DRY_SAMPLE_FILES)


def test_a_refused_backfill_exits_1():
    from src.data_collection.gkg_collector import BackfillRefused

    collector = MagicMock()
    collector.backfill.side_effect = BackfillRefused("no live gkg_files row")
    with (
        patch.object(sys, "argv", ["collect_news.py", "--source", GKG_SOURCE, "--backfill", "--start", "2026-09-28"]),
        patch.object(collect_news, "GkgCollector", lambda: collector),
    ):
        assert collect_news.main() == 1


def test_a_backfill_with_recorded_errors_exits_2():
    stats = CollectionStats()
    stats.errors.append(f"{GKG_SOURCE}: backfill stopped after 10 failed files in a row")
    collector = MagicMock()
    collector.backfill.return_value = stats
    with (
        patch.object(sys, "argv", ["collect_news.py", "--source", GKG_SOURCE, "--backfill", "--start", "2026-09-28"]),
        patch.object(collect_news, "GkgCollector", lambda: collector),
    ):
        assert collect_news.main() == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--source", "newsdata", "--backfill", "--start", "2026-09-28"],
        ["--source", GKG_SOURCE, "--backfill", "--scrape-only", "--start", "2026-09-28"],
        ["--source", GKG_SOURCE, "--backfill"],
        ["--source", GKG_SOURCE, "--start", "2026-09-28"],
        ["--source", GKG_SOURCE, "--end", "2026-12-01"],
        ["--source", GKG_SOURCE, "--dry-run", "--sample-files", "5"],
        ["--source", GKG_SOURCE, "--backfill", "--start", "2026-09-28", "--sample-files", "5"],
        ["--source", GKG_SOURCE, "--backfill", "--start", "2026-09-28", "--scrape-limit", "5000"],
    ],
)
def test_backfill_flags_are_refused_out_of_place(argv):
    code, collector = run_backfill_cli(*argv)
    assert code == 1 and not collector.backfill.called and not collector.collect.called


def test_a_malformed_backfill_date_is_an_argparse_error():
    with pytest.raises(SystemExit) as raised:
        run_backfill_cli("--source", GKG_SOURCE, "--backfill", "--start", "28/09/2026")
    assert raised.value.code == 2
