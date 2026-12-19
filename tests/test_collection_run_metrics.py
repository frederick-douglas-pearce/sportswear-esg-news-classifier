"""Each collection run records its source and its fetches' counts (#391, D075).

Clients run for real against an httpx MockTransport and the database is a mock. The
RUN_DB_TESTS tier in tests/test_database.py writes hand-built metrics through the Database API
and reads them back; tests/test_gkg_collector_db.py runs each collector end to end (#392).
"""

from contextlib import contextmanager
from datetime import datetime
from unittest.mock import MagicMock

import httpx
import pytest

from src.data_collection import gkg_parser
from src.data_collection.collector import CollectionStats, NewsCollector, run_mode_for
from src.data_collection.database import Database
from src.data_collection.models import CollectionRun
from src.data_collection.scraper import ScrapeResult
from src.data_collection.fetch_failures import (
    GKG_SOURCE,
    RUN_MODES,
    SOURCE_UNITS,
    FetchFailure,
    FetchResult,
    SourceRunMetrics,
    fetch_unit,
)
from tests.test_collection_fetch_failures import (  # noqa: F401 (the autouse fixture restores httpx log levels)
    _restore_httpx_log_levels,
    article,
    connection_error,
    make_client,
    ok_body,
    rate_limited,
    run_main,
)


def recorded_metrics(database):
    """The metrics collect_daily_news wrote to collection_runs."""
    return database.complete_collection_run.call_args.kwargs["metrics"]


def created_run(database):
    """The source and run mode collect_daily_news created its collection_runs row with."""
    kwargs = database.create_collection_run.call_args.kwargs
    return kwargs["source"], kwargs["run_mode"]


def saving_database():
    """A mock database whose upsert stores every article as new."""
    database = MagicMock()
    database.upsert_article.return_value = (None, "new")
    return database


class TestSourceRunMetrics:
    def test_each_result_is_counted_once_by_outcome(self):
        metrics = SourceRunMetrics()
        ok = FetchResult(articles=[MagicMock(), MagicMock()], unparseable=1, dropped={"no_brand": 2})
        recovered = FetchResult(articles=[MagicMock()], retried=True)
        retried_and_failed = FetchResult(failure=FetchFailure.RATE_LIMITED, retried=True)
        failed = FetchResult(failure=FetchFailure.PARSE, unparseable=3, dropped={"no_brand": 1, "non_web": 4})

        for result in (ok, recovered, retried_and_failed, failed):
            metrics.record(result)

        assert metrics.attempted == 4
        assert metrics.succeeded == 2
        assert metrics.failures == {"rate_limited": 1, "parse": 1}
        assert metrics.failed == 2
        assert metrics.retried == 2
        assert metrics.recovered == 1
        assert metrics.returned == 3
        assert metrics.unparseable == 4
        assert metrics.dropped == {"no_brand": 3, "non_web": 4}

    def test_invariants_hold_over_every_mix(self):
        results = [
            FetchResult(),
            FetchResult(retried=True),
            FetchResult(failure=FetchFailure.TRANSPORT, retried=True),
            FetchResult(failure=FetchFailure.HTTP_ERROR),
            FetchResult(failure=FetchFailure.CHECKSUM),
        ]
        metrics = SourceRunMetrics()
        for result in results * 3:
            metrics.record(result)

        assert metrics.succeeded + sum(metrics.failures.values()) == metrics.attempted
        assert metrics.recovered <= metrics.retried <= metrics.attempted

    def test_collection_stats_read_their_counts_from_the_metrics(self):
        stats = CollectionStats()
        stats.metrics.record(FetchResult(failure=FetchFailure.TRANSPORT, unparseable=2))

        assert stats.api_calls == 1
        assert stats.fetch_failures == {"transport": 1}
        assert stats.articles_unparseable == 2


class TestSourceVocabulary:
    def test_each_source_has_its_unit(self):
        assert fetch_unit("newsdata") == "call"
        assert fetch_unit("gdelt") == "call"
        assert fetch_unit("gdelt_gkg") == "file"
        assert set(SOURCE_UNITS) == {"newsdata", "gdelt", "gdelt_gkg"}

    def test_the_bulk_path_spells_its_source_as_its_rows_do(self):
        assert gkg_parser.GKG_SOURCE == GKG_SOURCE == "gdelt_gkg"

    def test_an_unknown_source_is_refused(self):
        with pytest.raises(ValueError, match="unknown collection source 'gdelt_doc'"):
            fetch_unit("gdelt_doc")

    @pytest.mark.parametrize("source,run_mode", [("bing", "live"), ("newsdata", "replay")])
    def test_create_collection_run_refuses_an_unknown_source_or_mode(self, source, run_mode):
        session = MagicMock()

        with pytest.raises(ValueError):
            Database.create_collection_run(MagicMock(), session, source=source, run_mode=run_mode)

        session.add.assert_not_called()

    def test_create_collection_run_requires_the_run_mode(self):
        """No default: a caller that leaves it out is refused, not recorded as live (D075 §6)."""
        with pytest.raises(TypeError):
            Database.create_collection_run(MagicMock(), MagicMock(), source="gdelt_gkg")

    def test_run_modes(self):
        assert RUN_MODES == ("live", "backfill")


class TestRetryFlag:
    """D072 §2: a retried NewsData fetch says so on its final result."""

    def test_a_retry_that_recovers(self):
        def unavailable_then_ok(request, n):
            if n == 1:
                return httpx.Response(503)
            return httpx.Response(200, json=ok_body("newsdata", [article("newsdata")]))

        client, recorder = make_client("newsdata", unavailable_then_ok)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 2
        assert result.retried is True
        assert result.failure is None

    def test_a_retry_that_fails_with_another_class(self):
        def transport_then_429(request, n):
            if n == 1:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(429)

        client, _ = make_client("newsdata", transport_then_429)

        result = client.search_news("Nike")

        assert result.retried is True
        assert result.failure is FetchFailure.RATE_LIMITED

    def test_a_429_is_not_retried(self):
        client, recorder = make_client("newsdata", rate_limited)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 1
        assert result.retried is False

    def test_gdelt_does_not_retry(self):
        client, recorder = make_client("gdelt", connection_error)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 1
        assert result.retried is False


class TestRunRecord:
    """AC2/AC5: a NewsData run writes one record with its source, unit's counts and retries."""

    def test_a_newsdata_run_writes_its_source_and_fetch_counts(self):
        def first_recovers_second_fails(request, n):
            # call 1: 503 then recovered; call 2: transport then transport; the rest succeed
            if n in (1, 3, 4):
                if n == 1:
                    return httpx.Response(503)
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json=ok_body("newsdata", [article("newsdata")]))

        code, database = run_main("newsdata", first_recovers_second_fails, database=saving_database())

        metrics = recorded_metrics(database)
        assert created_run(database) == ("newsdata", "live")
        assert database.create_collection_run.call_count == 1
        assert database.complete_collection_run.call_count == 1
        assert metrics.retried == 2
        assert metrics.recovered == 1
        assert metrics.failures == {"transport": 1}
        assert metrics.succeeded == metrics.attempted - 1
        assert metrics.returned == metrics.succeeded
        assert code == 0

    def test_a_run_with_a_start_date_is_a_backfill(self):
        _, database = run_main(
            "gdelt",
            lambda r, n: httpx.Response(200, json=ok_body("gdelt", [])),
            argv_extra=["--start-date", "2026-12-01", "--end-date", "2026-12-02"],
        )

        assert created_run(database) == ("gdelt", "backfill")

    def test_run_mode_for(self):
        assert run_mode_for(None) == "live"
        assert run_mode_for(MagicMock()) == "backfill"

    def test_a_dry_run_writes_no_run_row(self):
        code, database = run_main(
            "gdelt", lambda r, n: httpx.Response(200, json=ok_body("gdelt", [article("gdelt")])), argv_extra=["--dry-run"]
        )

        assert code == 0
        database.create_collection_run.assert_not_called()
        database.complete_collection_run.assert_not_called()
        database.upsert_article.assert_not_called()


class TestRunThatRaises:
    """AC3: a run that raises writes its record with status failed and the counts it reached."""

    def test_the_counts_reached_are_written(self):
        def ok_then_bug(request, n):
            if n == 1:
                return httpx.Response(200, json=ok_body("gdelt", [article("gdelt")]))
            raise RuntimeError("a bug, not a fetch failure")

        code, database = run_main("gdelt", ok_then_bug, database=saving_database())

        kwargs = database.complete_collection_run.call_args.kwargs
        assert code == 1
        assert kwargs["status"] == "failed"
        assert kwargs["metrics"].attempted == 1
        assert kwargs["metrics"].succeeded == 1
        assert kwargs["articles_fetched"] == 1
        assert created_run(database) == ("gdelt", "live")

    def test_articles_whose_session_did_not_commit_are_not_counted_as_new(self):
        database = saving_database()
        sessions = []

        @contextmanager
        def get_session():
            # 1: create the run; 2: save the first fetch's articles, whose commit fails;
            # 3: complete the run
            sessions.append(1)
            yield MagicMock()
            if len(sessions) == 2:
                raise RuntimeError("commit failed")

        database.get_session.side_effect = get_session

        code, database = run_main(
            "gdelt", lambda r, n: httpx.Response(200, json=ok_body("gdelt", [article("gdelt")])), database=database
        )

        kwargs = database.complete_collection_run.call_args.kwargs
        assert code == 1
        assert kwargs["status"] == "failed"
        assert kwargs["metrics"].succeeded == 1
        assert database.upsert_article.call_count == 1
        assert kwargs["articles_fetched"] == 0


def ok_gdelt(request, n):
    return httpx.Response(200, json=ok_body("gdelt", [article("gdelt")]))


def collector_with(database, scraper, respond=ok_gdelt):
    client, _ = make_client("gdelt", respond)
    return NewsCollector(database=database, api_client=client, scraper=scraper, source="gdelt")


def pending(n):
    return [MagicMock(url=f"https://news.example.com/{i}", article_id=f"a{i}", brands_mentioned=["Nike"]) for i in range(n)]


class TestRunLifecycle:
    def test_the_run_created_is_the_run_completed(self):
        database = saving_database()

        collector_with(database, MagicMock()).collect_daily_news()

        session = database.get_session.return_value.__enter__.return_value
        created = database.create_collection_run.return_value
        session.get.assert_called_with(CollectionRun, created.id)
        assert database.complete_collection_run.call_args.args[1] is session.get.return_value

    def test_a_run_given_a_start_date_is_a_backfill_whoever_calls(self):
        """gdelt_backfill.py calls collect_daily_news with a start date, not through collect_news.py."""
        database = saving_database()

        collector_with(database, MagicMock()).collect_daily_news(
            start_datetime=datetime(2026, 12, 1), end_datetime=datetime(2026, 12, 2)
        )

        assert created_run(database) == ("gdelt", "backfill")

    def test_a_run_with_no_start_date_is_live(self):
        database = saving_database()

        collector_with(database, MagicMock()).collect_daily_news()

        assert created_run(database) == ("gdelt", "live")


class TestScrapePhaseReachesTheRecord:
    def test_scrape_counts_are_written(self):
        database = saving_database()
        database.get_articles_pending_scrape.return_value = pending(2)
        scraper = MagicMock()
        scraper.scrape_with_delay.side_effect = [
            ScrapeResult(success=True, content="Nike text", status="success"),
            ScrapeResult(success=False, status="failed", error="Content too short or empty"),
        ]

        collector_with(database, scraper).collect_daily_news()

        kwargs = database.complete_collection_run.call_args.kwargs
        assert kwargs["articles_scraped"] == 1
        assert kwargs["articles_scrape_failed"] == 1
        assert kwargs["status"] == "success"  # a failed scrape records no error

    def test_a_scrape_phase_that_raises_keeps_the_api_counts(self):
        database = saving_database()
        database.get_articles_pending_scrape.return_value = pending(2)
        scraper = MagicMock()
        scraper.scrape_with_delay.side_effect = [
            ScrapeResult(success=True, content="Nike text", status="success"),
            RuntimeError("scraper bug"),
        ]

        with pytest.raises(RuntimeError):
            collector_with(database, scraper).collect_daily_news()

        kwargs = database.complete_collection_run.call_args.kwargs
        assert kwargs["status"] == "failed"
        assert kwargs["metrics"].succeeded > 0
        assert kwargs["articles_fetched"] == 1
        # the session holding the one successful update rolled back, so it is not counted
        assert kwargs["articles_scraped"] == 0
        assert kwargs["articles_scrape_failed"] == 0

    def test_scrapes_whose_session_did_not_commit_are_not_counted(self):
        database = saving_database()
        database.get_articles_pending_scrape.return_value = pending(3)
        scraper = MagicMock()
        scraper.scrape_with_delay.return_value = ScrapeResult(success=True, content="Nike text", status="success")

        @contextmanager
        def get_session():
            # The commit of the session in which articles were scraped fails
            scrapes_before = scraper.scrape_with_delay.call_count
            yield MagicMock()
            if scraper.scrape_with_delay.call_count > scrapes_before:
                raise RuntimeError("commit failed")

        database.get_session.side_effect = get_session

        with pytest.raises(RuntimeError):
            collector_with(database, scraper).collect_daily_news()

        kwargs = database.complete_collection_run.call_args.kwargs
        assert scraper.scrape_with_delay.call_count == 3
        assert kwargs["status"] == "failed"
        assert kwargs["articles_scraped"] == 0
