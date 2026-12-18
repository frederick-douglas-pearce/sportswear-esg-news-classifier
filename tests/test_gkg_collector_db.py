"""The bulk GDELT path against PostgreSQL (#392, D076; RUN_DB_TESTS=1).

Each run reads a FakeGdelt feed (tests/test_gkg_feed.py) through the real GkgCollector, writes
to the test database, and is read back from gkg_files, articles and collection_runs. Also the
end-to-end run record of each run writer (#391's deferral 1), a file run's NULL api_calls_made
(D076 §10) and migration 011 against the model.
"""

import builtins
import logging
import os
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

import scripts.collect_news as collect_news
from src.data_collection import gkg_collector as gkg_collector_module
from src.data_collection.collector import NewsCollector
from src.data_collection.database import Database
from src.data_collection.fetch_failures import GKG_SOURCE
from src.data_collection.gkg_collector import GkgCollector
from src.data_collection.gkg_feed import stamp_time
from src.data_collection.models import Article, CollectionRun, GkgFile
from tests.test_collection_fetch_failures import _restore_httpx_log_levels, article, make_client, ok_body  # noqa: F401
from tests.test_database import requires_postgres
from tests.test_gkg_feed import FakeGdelt, gkg_file, stamps_from

MIGRATION_011 = Path(__file__).resolve().parent.parent / "migrations" / "011_gkg_files.sql"

pytestmark = requires_postgres


def _clean(database):
    with database.get_session() as session:
        session.query(GkgFile).delete()
        session.query(Article).delete()
        session.query(CollectionRun).delete()


@pytest.fixture
def database():
    url = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5434/esg_news_test")
    test_database = Database(database_url=url)
    test_database.init_db()
    _clean(test_database)
    yield test_database
    _clean(test_database)


def collector(database, fake, now, scraper=None):
    scraper = scraper or MagicMock(**{"get_stats.return_value": {}})
    return GkgCollector(database=database, feed=fake.feed(), scraper=scraper, now=lambda: now)


def run(database, fake, now=None, **kwargs):
    now = now or fresh(max(fake.files))
    kwargs.setdefault("scrape_limit", 0)
    return collector(database, fake, now).collect(**kwargs)


def run_main(database, fake, *argv, now=None):
    """collect_news.main() for the bulk source, its collector bound to the test database."""
    bound = collector(database, fake, now or fresh(max(fake.files)))
    with (
        patch.object(sys, "argv", ["collect_news.py", "--source", GKG_SOURCE, "--scrape-limit", "0", *argv]),
        patch.object(collect_news, "GkgCollector", lambda: bound),
    ):
        return collect_news.main()


def fresh(stamp):
    return stamp_time(stamp) + timedelta(minutes=5)


def files_table(database):
    with database.get_session() as session:
        return {
            row.stamp: SimpleNamespace(
                status=row.status, failure=row.failure, attempts=row.attempts,
                returned=row.articles_returned, run_mode=row.run_mode, run_id=row.run_id,
            )
            for row in session.query(GkgFile).all()
        }


def article_urls(database):
    with database.get_session() as session:
        return sorted(a.url for a in session.query(Article).all())


def runs(database):
    with database.get_session() as session:
        return [
            SimpleNamespace(**{c.name: getattr(r, c.name) for c in CollectionRun.__table__.columns})
            for r in session.query(CollectionRun).order_by(CollectionRun.started_at).all()
        ]


def downloads(fake):
    """The stamps whose files were requested, in request order."""
    return [str(r.url).rsplit("/", 1)[1][:14] for r in fake.requests if str(r.url).endswith(".gkg.csv.zip")]


LISTED = stamps_from("20261218000000", 10)


# AC1: catch-up in order, never twice


def test_a_missed_run_catches_up_in_order_and_no_file_is_read_twice(database):
    fake = FakeGdelt({s: gkg_file(s) for s in LISTED[:3]})
    run(database, fake)
    assert downloads(fake) == [LISTED[2]]

    fake.files.update({s: gkg_file(s) for s in LISTED[3:8]})  # runs missed while these were published
    fake.requests.clear()
    stats = run(database, fake)
    assert downloads(fake) == LISTED[3:8]
    assert stats.errors == [] and stats.articles_fetched == 5

    fake.requests.clear()
    run(database, fake)
    assert downloads(fake) == []
    assert {s: r.status for s, r in files_table(database).items()} == {s: "processed" for s in LISTED[2:8]}
    assert len(article_urls(database)) == 6


# AC2: a run interrupted mid-file


def three_story_file(stamp):
    return gkg_file(stamp, "Nike story one", "Adidas story two", "Puma story three")


def test_a_file_that_raises_mid_file_is_rolled_back_and_read_again_whole(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files[LISTED[1]] = three_story_file(LISTED[1])

    real = database.upsert_article
    calls = {"n": 0}

    def second_fails(session, data):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk full")
        return real(session, data)

    with patch.object(database, "upsert_article", side_effect=second_fails):
        stats = run(database, fake)
    assert stats.errors == [f"{GKG_SOURCE}: file {LISTED[1]} raised RuntimeError: disk full"]
    assert files_table(database)[LISTED[1]].status == "failed"
    assert files_table(database)[LISTED[1]].failure == "error"
    assert len(article_urls(database)) == 1  # the first story of the file was rolled back with it
    assert runs(database)[-1].status == "partial"

    stats = run(database, fake)
    assert stats.errors == [] and stats.articles_fetched == 3
    row = files_table(database)[LISTED[1]]
    assert (row.status, row.attempts, row.returned) == ("processed", 2, 3)
    urls = article_urls(database)
    assert len(urls) == 4 and len(set(urls)) == 4


def test_a_run_killed_mid_file_leaves_the_file_unrecorded_and_the_next_run_reads_it_once(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files[LISTED[1]] = three_story_file(LISTED[1])

    real = database.upsert_article
    calls = {"n": 0}

    def killed(session, data):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(session, data)

    with patch.object(database, "upsert_article", side_effect=killed), pytest.raises(KeyboardInterrupt):
        run(database, fake)
    assert LISTED[1] not in files_table(database)
    assert len(article_urls(database)) == 1

    run(database, fake)
    assert files_table(database)[LISTED[1]].status == "processed"
    urls = article_urls(database)
    assert len(urls) == 4 and len(set(urls)) == 4


def test_a_file_whose_articles_are_already_stored_inserts_nothing_twice(database):
    fake = FakeGdelt({LISTED[0]: three_story_file(LISTED[0])})
    run(database, fake)
    with database.get_session() as session:
        session.query(GkgFile).delete()  # as if the row's commit were lost but the articles kept
    stats = run(database, fake)
    assert stats.articles_fetched == 0 and stats.articles_duplicates == 3
    assert len(article_urls(database)) == 3


# AC3: each failure is a recorded error, exit 2 and a run record


def test_a_download_error_is_recorded_exit_2_and_retried_next_run(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files[LISTED[1]] = gkg_file(LISTED[1])
    fake.responses[LISTED[1]] = [lambda request: httpx.Response(404)]

    assert run_main(database, fake) == 2
    record = runs(database)[-1]
    assert (record.source, record.run_mode, record.status) == (GKG_SOURCE, "live", "partial")
    assert (record.fetches_attempted, record.fetches_succeeded, record.fetch_failures) == (1, 0, {"http_error": 1})
    assert f"file {LISTED[1]} http_error" in record.error_message
    assert record.api_calls_made is None
    assert files_table(database)[LISTED[1]].status == "failed"

    assert run_main(database, fake) == 0
    assert files_table(database)[LISTED[1]].status == "processed"


def test_an_md5_mismatch_is_recorded_exit_2_and_retried_next_run(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files[LISTED[1]] = gkg_file(LISTED[1])
    fake.listed_md5[LISTED[1]] = "f" * 32

    assert run_main(database, fake) == 2
    record = runs(database)[-1]
    assert record.status == "partial" and record.fetch_failures == {"checksum": 1}
    assert record.error_message.startswith(f"{GKG_SOURCE}: all 1 files failed (checksum=1)")
    row = files_table(database)[LISTED[1]]
    assert (row.status, row.failure) == ("failed", "checksum")


def test_no_new_file_on_a_stale_feed_is_recorded_exit_2(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    late = stamp_time(LISTED[0]) + timedelta(hours=3)

    assert run_main(database, fake, now=late) == 2
    record = runs(database)[-1]
    assert record.status == "partial" and record.fetches_attempted == 0
    assert f"stale feed: the newest listed file, {LISTED[0]}" in record.error_message


def test_no_new_file_on_a_fresh_feed_is_a_clean_run(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    assert run_main(database, fake) == 0
    record = runs(database)[-1]
    assert (record.status, record.fetches_attempted, record.error_message) == ("success", 0, None)


def test_a_day_completed_with_no_brand_match_is_recorded_exit_2(database):
    previous = "20261216234500"
    fake = FakeGdelt({previous: gkg_file(previous)})
    run(database, fake)
    day = stamps_from("20261217000000", 96)
    nothing = lambda s: gkg_file(s, "Weather report for the weekend")  # noqa: E731
    fake.files.update({s: nothing(s) for s in day})
    fake.files["20261218000000"] = gkg_file("20261218000000")

    assert run_main(database, fake, "--max-files", "200") == 2
    record = runs(database)[-1]
    assert "no brand-matched article in the 96 processed files of 2026-12-17" in record.error_message
    assert record.articles_dropped == {"no_brand": 96}

    fake.files["20261218001500"] = gkg_file("20261218001500")
    assert run_main(database, fake) == 0  # judged once, by the run that completed it


def test_a_day_completed_with_brand_matches_is_not_an_error(database):
    previous = "20261216234500"
    fake = FakeGdelt({previous: gkg_file(previous)})
    run(database, fake)
    fake.files.update({s: gkg_file(s) for s in stamps_from("20261217000000", 96) + ["20261218000000"]})
    assert run_main(database, fake, "--max-files", "200") == 0


def test_a_refused_file_is_recorded_exit_2_and_not_read_again(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files[LISTED[1]] = b"not a zip"

    assert run_main(database, fake) == 2
    row = files_table(database)[LISTED[1]]
    assert (row.status, row.failure) == ("refused", "parse")

    fake.files[LISTED[2]] = gkg_file(LISTED[2])
    fake.requests.clear()
    assert run_main(database, fake) == 0
    assert downloads(fake) == [LISTED[2]]


def test_a_failed_file_is_retried_after_a_later_file_succeeded(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files.update({LISTED[1]: gkg_file(LISTED[1]), LISTED[2]: gkg_file(LISTED[2])})
    fake.responses[LISTED[1]] = [lambda request: httpx.Response(404)]
    run(database, fake)
    assert files_table(database)[LISTED[1]].status == "failed"
    assert files_table(database)[LISTED[2]].status == "processed"

    fake.requests.clear()
    run(database, fake)
    assert downloads(fake) == [LISTED[1]]
    row = files_table(database)[LISTED[1]]
    assert (row.status, row.attempts, row.failure) == ("processed", 2, None)


# AC4: the per-run bound


def test_the_file_bound_is_honored_and_the_rest_is_read_next_run(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files.update({s: gkg_file(s) for s in LISTED[1:7]})
    fake.requests.clear()
    assert run_main(database, fake, "--max-files", "4") == 0
    assert downloads(fake) == LISTED[1:5]
    fake.requests.clear()
    assert run_main(database, fake, "--max-files", "4") == 0
    assert downloads(fake) == LISTED[5:7]


# AC5: no downloaded file remains


def test_no_file_is_written_whether_a_file_succeeds_or_fails(database, tmp_path, monkeypatch):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files.update({LISTED[1]: gkg_file(LISTED[1]), LISTED[2]: gkg_file(LISTED[2])})
    fake.listed_md5[LISTED[2]] = "f" * 32

    real_open = builtins.open
    writes = []

    def no_write(file, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wax+"):
            writes.append(file)
            raise AssertionError(f"wrote {file}")
        return real_open(file, mode, *args, **kwargs)

    def no_temp(*args, **kwargs):
        raise AssertionError("made a temporary file")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(builtins, "open", no_write)
    for name in ("mkstemp", "NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile", "mkdtemp"):
        monkeypatch.setattr(tempfile, name, no_temp)
    stats = run(database, fake)

    assert stats.metrics.succeeded == 1 and stats.metrics.failures == {"checksum": 1}
    assert writes == [] and list(tmp_path.iterdir()) == []


# AC6: a dry run


def test_a_dry_run_writes_nothing_and_logs_what_it_would_save(database, caplog):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0], "Nike opens a recycling plant")})
    with caplog.at_level(logging.INFO):
        stats = run(database, fake, dry_run=True)
    assert stats.articles_fetched == 1
    assert files_table(database) == {} and article_urls(database) == [] and runs(database) == []
    assert f"candidate {LISTED[0]}" in caplog.text
    assert "[DRY RUN]" in caplog.text and "Nike opens a recycling plant" in caplog.text


# Concurrent runs (D076 §3)


def test_a_new_file_another_run_resolved_after_planning_is_skipped(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files[LISTED[1]] = gkg_file(LISTED[1])
    real_plan = gkg_collector_module.plan_run

    def plan_then_another_run_commits(*args, **kwargs):
        plan = real_plan(*args, **kwargs)
        with database.get_session() as session:
            session.add(GkgFile(stamp=LISTED[1], url="u", size=1, md5="a" * 32, status="processed", attempts=1, run_mode="live"))
        return plan

    fake.requests.clear()
    with patch.object(gkg_collector_module, "plan_run", plan_then_another_run_commits):
        stats = run(database, fake)
    assert downloads(fake) == [] and stats.metrics.attempted == 0 and stats.errors == []


def test_a_failed_file_another_run_holds_is_skipped(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    run(database, fake)
    fake.files[LISTED[1]] = gkg_file(LISTED[1])
    fake.responses[LISTED[1]] = [lambda request: httpx.Response(404)]
    run(database, fake)

    other = sessionmaker(bind=create_engine(database.database_url))()
    try:
        other.query(GkgFile).filter(GkgFile.stamp == LISTED[1]).with_for_update().one()
        fake.requests.clear()
        stats = run(database, fake)
        assert downloads(fake) == [] and stats.metrics.attempted == 0
    finally:
        other.rollback()
        other.close()
    assert files_table(database)[LISTED[1]].status == "failed"


# #391's deferrals: each run writer's record end to end; a file run's api_calls_made


def test_a_gkg_run_that_raises_records_its_counts_and_failed(database):
    fake = FakeGdelt({LISTED[0]: gkg_file(LISTED[0])})
    scraper = MagicMock()
    scraper.scrape_with_delay.side_effect = RuntimeError("scraper broke")
    with pytest.raises(RuntimeError):
        collector(database, fake, fresh(LISTED[0]), scraper=scraper).collect(scrape_limit=5)
    record = runs(database)[-1]
    assert (record.source, record.run_mode, record.status) == (GKG_SOURCE, "live", "failed")
    assert record.error_message == "scraper broke"
    assert (record.fetches_attempted, record.articles_fetched, record.api_calls_made) == (1, 1, None)


def test_a_gkg_run_records_its_source_mode_and_counts(database):
    fake = FakeGdelt({LISTED[0]: three_story_file(LISTED[0])})
    run(database, fake)
    record = runs(database)[-1]
    assert (record.source, record.run_mode, record.status, record.error_message) == (GKG_SOURCE, "live", "success", None)
    assert (record.fetches_attempted, record.fetches_succeeded, record.articles_returned, record.articles_fetched) == (1, 1, 3, 3)
    assert record.api_calls_made is None
    assert files_table(database)[LISTED[0]].run_id == record.id


def gdelt_ok(request, n):
    return httpx.Response(200, json=ok_body("gdelt", [article("gdelt")]))


def test_an_api_run_records_its_source_mode_and_counts(database):
    client, _ = make_client("gdelt", gdelt_ok)
    NewsCollector(database=database, api_client=client, scraper=MagicMock(), source="gdelt").collect_daily_news(
        max_calls=1, scrape_limit=0
    )
    record = runs(database)[-1]
    assert (record.source, record.run_mode, record.status) == ("gdelt", "live", "success")
    assert (record.fetches_attempted, record.api_calls_made, record.articles_fetched) == (1, 1, 1)


def test_an_api_run_that_raises_records_its_counts_and_failed(database):
    client, _ = make_client("gdelt", gdelt_ok)
    scraper = MagicMock()
    scraper.scrape_with_delay.side_effect = RuntimeError("scraper broke")
    with pytest.raises(RuntimeError):
        NewsCollector(database=database, api_client=client, scraper=scraper, source="gdelt").collect_daily_news(
            max_calls=1, scrape_limit=5
        )
    record = runs(database)[-1]
    assert (record.source, record.status, record.error_message) == ("gdelt", "failed", "scraper broke")
    assert (record.fetches_attempted, record.articles_fetched) == (1, 1)


@pytest.mark.parametrize("source, expected", [(GKG_SOURCE, None), ("newsdata", 0)])
def test_a_run_killed_before_it_completed_keeps_api_calls_made_by_unit(database, source, expected):
    with database.get_session() as session:
        database.create_collection_run(session, source=source, run_mode="live")
    assert runs(database)[-1].api_calls_made == expected


# Migration 011


def _table_shape(conn, schema):
    columns = conn.execute(
        text(
            "SELECT column_name, data_type, character_maximum_length, is_nullable, column_default "
            "FROM information_schema.columns WHERE table_schema = :s AND table_name = 'gkg_files' ORDER BY column_name"
        ),
        {"s": schema},
    ).fetchall()
    indexes = conn.execute(
        text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = :s AND tablename = 'gkg_files'"),
        {"s": schema},
    ).fetchall()
    constraints = conn.execute(
        text(
            "SELECT conname, pg_get_constraintdef(c.oid) FROM pg_constraint c "
            "JOIN pg_class t ON t.oid = c.conrelid JOIN pg_namespace n ON n.oid = t.relnamespace "
            "WHERE n.nspname = :s AND t.relname = 'gkg_files' ORDER BY conname"
        ),
        {"s": schema},
    ).fetchall()
    return (
        columns,
        sorted((name, definition.replace(f"{schema}.", "")) for name, definition in indexes),
        [(name, definition.replace(f"{schema}.", "")) for name, definition in constraints],
    )


def test_migration_011_builds_what_the_model_builds(database):
    with database.engine.begin() as conn:
        for schema in ("t392_migrated", "t392_model"):
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
            conn.execute(text(f"CREATE SCHEMA {schema}"))
        try:
            conn.execute(text("SET LOCAL search_path TO t392_model, public"))
            CollectionRun.__table__.create(conn)
            GkgFile.__table__.create(conn)
            conn.execute(text("SET LOCAL search_path TO t392_migrated, public"))
            CollectionRun.__table__.create(conn)
            for _ in range(2):  # applied twice, as a re-run would
                conn.connection.cursor().execute(MIGRATION_011.read_text())
            model = _table_shape(conn, "t392_model")
            migrated = _table_shape(conn, "t392_migrated")
            assert model[0] and migrated == model
        finally:
            for schema in ("t392_migrated", "t392_model"):
                conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
