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


def test_the_next_slot_is_read_from_lastupdate_alone():
    listed = stamps_from("20261218000000", 2)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    result = plan(rows_of(state(listed[0])), fake, fresh(listed[-1]))
    assert stamps(result) == [listed[1]]
    assert not any("masterfilelist" in str(r.url) for r in fake.requests)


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


def test_a_master_list_failure_is_a_run_error():
    listed = stamps_from("20261218000000", 5)
    fake = FakeGdelt({s: gkg_file(s) for s in listed})
    fake.master_status = 200
    result = plan(rows_of(state(listed[0])), fake, fresh(listed[-1]))
    assert result.candidates == [] and "could not read the file list" in result.errors[0]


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
    assert days_to_judge(rows, {NEXT[0]}, GAP) == [stamp_day(DAY[0])]
    rows.update(rows_of(*[state(s) for s in NEXT[1:]]))
    assert days_to_judge(rows, set(NEXT[1:]), GAP) == []


def test_retrying_a_failed_file_of_a_past_day_judges_that_day():
    rows = whole_day()
    assert days_to_judge(rows, {DAY[30]}, GAP) == [stamp_day(DAY[0])]


def test_a_partial_day_is_not_judged():
    rows = rows_of(state(PREVIOUS), *[state(s, returned=0) for s in DAY[:48]])
    assert days_to_judge(rows, set(DAY[:48]), GAP) == []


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
    assert no_fetch_message("gdelt") == "gdelt: no API call was made this run"


# CLI


def run_cli(*argv, stats=None):
    collector = MagicMock()
    collector.collect.return_value = stats or CollectionStats()
    with (
        patch.object(sys, "argv", ["collect_news.py", *argv]),
        patch.object(collect_news, "GkgCollector", lambda: collector),
        patch.object(collect_news, "settings", SimpleNamespace(newsdata_api_key="", max_api_calls_per_day=200)),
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
    [["--max-calls", "3"], ["--timespan", "6h"], ["--start-date", "2026-12-01"], ["--with-keywords"]],
)
def test_call_options_are_refused_with_the_bulk_source(flags):
    code, collector = run_cli("--source", GKG_SOURCE, *flags)
    assert code == 1 and not collector.collect.called


def test_max_files_is_refused_with_another_source():
    code, collector = run_cli("--source", "gdelt", "--max-files", "3")
    assert code == 1


def test_max_files_must_be_positive():
    code, collector = run_cli("--source", GKG_SOURCE, "--max-files", "0")
    assert code == 1 and not collector.collect.called
