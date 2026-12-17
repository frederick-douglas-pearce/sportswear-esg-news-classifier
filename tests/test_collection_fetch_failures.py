"""Failed collection calls are counted by class, and a source whose every call failed fails the run (#387, D072).

Both clients run for real against an httpx MockTransport; nothing reaches the network.
"""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from scripts import collect_news
from src.data_collection.api_client import NEWSDATA_LATEST_URL, NewsDataClient
from src.data_collection.collector import CollectionStats, NewsCollector, error_message_for
from src.data_collection.fetch_failures import FetchFailure, failure_for_request_error
from src.data_collection.gdelt_client import GDELTClient

API_KEY = "test-secret-key-387"

GDELT_ARTICLE = {
    "url": "https://news.example.com/nike-1",
    "title": "Nike opens a recycling plant",
    "seendate": "20261215T100000Z",
    "domain": "news.example.com",
}
NEWSDATA_ARTICLE = {
    "article_id": "nd-1",
    "title": "Nike opens a recycling plant",
    "link": "https://news.example.com/nike-1",
    "description": "Nike said on Monday.",
    "pubDate": "2026-12-15 10:00:00",
    "source_url": "https://news.example.com",
}


def ok_body(source, items):
    if source == "gdelt":
        return {"articles": items}
    return {"status": "success", "results": items, "nextPage": None}


def article(source):
    return GDELT_ARTICLE if source == "gdelt" else NEWSDATA_ARTICLE


class Recorder:
    """A MockTransport handler that answers every request from one function and records them."""

    def __init__(self, respond):
        self.respond = respond
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request, len(self.requests))


def make_client(source, respond, sleeps=None):
    recorder = Recorder(respond)
    http_client = httpx.Client(transport=httpx.MockTransport(recorder))
    if source == "gdelt":
        client = GDELTClient(http_client=http_client)
    else:
        client = NewsDataClient(
            api_key=API_KEY,
            http_client=http_client,
            retry_delay=7,
            sleep=(sleeps.append if sleeps is not None else (lambda _s: None)),
        )
    return client, recorder


def make_collector(source, client, database=None):
    return NewsCollector(
        database=database or MagicMock(),
        api_client=client,
        scraper=MagicMock(),
        source=source,
    )


# The five cases the first acceptance criterion names, as a transport answers them
def rate_limited(request, n):
    return httpx.Response(429, text="Please limit requests to one every 5 seconds")


def forbidden(request, n):
    return httpx.Response(403, json={"status": "error", "results": {"code": "Unauthorized", "message": "bad key"}})


def timeout(request, n):
    raise httpx.ReadTimeout("timed out", request=request)


def connection_error(request, n):
    raise httpx.ConnectError("connection refused", request=request)


def unparseable_body(request, n):
    return httpx.Response(200, text="<html>not json</html>")


FAILURE_CASES = [
    (rate_limited, FetchFailure.RATE_LIMITED),
    (forbidden, FetchFailure.HTTP_ERROR),
    (timeout, FetchFailure.TRANSPORT),
    (connection_error, FetchFailure.TRANSPORT),
    (unparseable_body, FetchFailure.PARSE),
]
SOURCES = ["gdelt", "newsdata"]


class TestEachFailureCountedByClass:
    """AC1: each failure is counted under its class in the run's stats, for each client."""

    @pytest.mark.parametrize("source", SOURCES)
    @pytest.mark.parametrize("respond,expected", FAILURE_CASES, ids=lambda v: getattr(v, "__name__", str(v)))
    def test_counted_in_run_stats(self, source, respond, expected):
        client, _ = make_client(source, respond)
        collector = make_collector(source, client)
        queries = len(client.generate_search_queries())

        stats = collector.collect_from_api(dry_run=True)

        assert stats.fetch_failures == {expected.value: queries}
        assert stats.api_calls == queries
        assert stats.articles_fetched == 0

    @pytest.mark.parametrize("source", SOURCES)
    def test_items_that_do_not_parse_are_counted(self, source):
        bad = {"title": "Nike item with no link or url"}
        client, _ = make_client(source, lambda r, n: httpx.Response(200, json=ok_body(source, [article(source), bad])))

        result = client.search_news("Nike")

        assert result.failure is None
        assert len(result.articles) == 1
        assert result.unparseable == 1

    @pytest.mark.parametrize("source", SOURCES)
    def test_a_fetch_whose_every_item_fails_to_parse_is_a_parse_failure(self, source):
        bad = {"title": "Nike item with no link or url"}
        client, _ = make_client(source, lambda r, n: httpx.Response(200, json=ok_body(source, [bad, "not an object"])))

        result = client.search_news("Nike")

        assert result.failure is FetchFailure.PARSE
        assert result.unparseable == 2

    def test_gdelt_body_without_articles_key_is_an_empty_success(self):
        client, _ = make_client("gdelt", lambda r, n: httpx.Response(200, json={}))

        result = client.search_news("Nike")

        assert result.failure is None
        assert result.articles == []

    @pytest.mark.parametrize(
        "body",
        [{"articles": "none"}, ["a", "list"]],
        ids=["articles-not-a-list", "body-not-an-object"],
    )
    def test_gdelt_wrong_shape_is_parse(self, body):
        client, _ = make_client("gdelt", lambda r, n: httpx.Response(200, json=body))

        assert client.search_news("Nike").failure is FetchFailure.PARSE

    def test_newsdata_error_status_in_a_200_body_is_http_error(self):
        body = {"status": "error", "results": {"code": "UnsupportedFilter", "message": "bad filter"}}
        client, _ = make_client("newsdata", lambda r, n: httpx.Response(200, json=body))

        result = client.search_news("Nike")

        assert result.failure is FetchFailure.HTTP_ERROR
        assert "UnsupportedFilter" in result.detail

    def test_newsdata_body_not_an_object_is_parse(self):
        client, _ = make_client("newsdata", lambda r, n: httpx.Response(200, json=["a", "list"]))

        assert client.search_news("Nike").failure is FetchFailure.PARSE

    def test_newsdata_results_not_a_list_is_parse(self):
        client, _ = make_client("newsdata", lambda r, n: httpx.Response(200, json={"status": "success", "results": None}))

        assert client.search_news("Nike").failure is FetchFailure.PARSE

    def test_an_undecodable_body_is_parse_and_other_request_errors_transport(self):
        request = httpx.Request("GET", "https://example.com")

        assert failure_for_request_error(httpx.DecodingError("bad gzip", request=request)) is FetchFailure.PARSE
        assert failure_for_request_error(httpx.RemoteProtocolError("disconnected", request=request)) is FetchFailure.TRANSPORT

    @pytest.mark.parametrize("source", SOURCES)
    def test_an_error_that_is_not_a_request_error_propagates(self, source):
        def boom(request, n):
            raise RuntimeError("a bug, not a fetch failure")

        client, _ = make_client(source, boom)

        with pytest.raises(RuntimeError):
            client.search_news("Nike")


class TestNewsDataRequest:
    """What NewsData is asked, and when it is asked again."""

    def test_request_targets_latest_with_the_sdk_parameters(self):
        client, recorder = make_client("newsdata", lambda r, n: httpx.Response(200, json=ok_body("newsdata", [])))

        client.search_news("Nike OR Adidas")

        (request,) = recorder.requests
        assert str(request.url).split("?")[0] == NEWSDATA_LATEST_URL
        assert dict(request.url.params) == {"apikey": API_KEY, "q": "Nike OR Adidas", "language": "en"}

    def test_spaces_in_the_query_are_encoded_as_percent_20(self):
        """As the newsdataapi SDK sent them (urlencode with quote); httpx's params= writes +."""
        client, recorder = make_client("newsdata", lambda r, n: httpx.Response(200, json=ok_body("newsdata", [])))

        client.search_news('"Under Armour" OR Nike')

        raw_query = recorder.requests[0].url.query.decode()
        assert "q=%22Under%20Armour%22%20OR%20Nike" in raw_query
        assert "+" not in raw_query

    def test_category_and_page_are_sent_only_when_given(self):
        client, recorder = make_client("newsdata", lambda r, n: httpx.Response(200, json=ok_body("newsdata", [])))

        client.search_news("Nike", category="business", page="p2")

        params = dict(recorder.requests[0].url.params)
        assert params["category"] == "business"
        assert params["page"] == "p2"

    def test_next_page_token_is_returned(self):
        body = {"status": "success", "results": [NEWSDATA_ARTICLE], "nextPage": "tok-2"}
        client, _ = make_client("newsdata", lambda r, n: httpx.Response(200, json=body))

        assert client.search_news("Nike").next_page == "tok-2"

    @pytest.mark.parametrize("respond", [timeout, connection_error], ids=["timeout", "connection"])
    def test_transport_failure_is_retried_once(self, respond):
        sleeps = []
        client, recorder = make_client("newsdata", respond, sleeps)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 2
        assert sleeps == [7]
        assert result.failure is FetchFailure.TRANSPORT
        assert client.api_calls_made == 1

    def test_server_error_is_retried_once_and_can_recover(self):
        def flaky(request, n):
            if n == 1:
                return httpx.Response(503)
            return httpx.Response(200, json=ok_body("newsdata", [NEWSDATA_ARTICLE]))

        sleeps = []
        client, recorder = make_client("newsdata", flaky, sleeps)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 2
        assert sleeps == [7]
        assert result.failure is None
        assert len(result.articles) == 1

    @pytest.mark.parametrize("status", [500, 599])
    def test_a_persistent_server_error_is_retried_once(self, status):
        sleeps = []
        client, recorder = make_client("newsdata", lambda r, n: httpx.Response(status), sleeps)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 2
        assert sleeps == [7]
        assert result.failure is FetchFailure.HTTP_ERROR
        assert result.status_code == status
        assert client.api_calls_made == 1

    @pytest.mark.parametrize("respond", [timeout, lambda r, n: httpx.Response(503)], ids=["timeout", "503"])
    def test_gdelt_does_not_retry(self, respond):
        client, recorder = make_client("gdelt", respond)

        client.search_news("Nike")

        assert len(recorder.requests) == 1

    @pytest.mark.parametrize("respond", [rate_limited, forbidden, unparseable_body], ids=["429", "403", "parse"])
    def test_other_failures_are_not_retried(self, respond):
        sleeps = []
        client, recorder = make_client("newsdata", respond, sleeps)

        client.search_news("Nike")

        assert len(recorder.requests) == 1
        assert sleeps == []

    def test_a_transport_error_carrying_the_url_keeps_the_key_out_of_the_result(self):
        def leaky(request, n):
            raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

        client, _ = make_client("newsdata", leaky)

        result = client.search_news("Nike")

        assert result.failure is FetchFailure.TRANSPORT
        assert API_KEY not in result.detail


def run_main(source, respond, argv_extra=(), database=None):
    """Run collect_news.main() with the source's real client on a fake transport and a mock DB."""
    client, _ = make_client(source, respond)
    database = database or MagicMock()
    collector = make_collector(source, client, database)
    argv = ["collect_news.py", "--source", source, *argv_extra]
    # A stand-in for the frozen settings object, so no test reads or echoes the real key
    settings = SimpleNamespace(newsdata_api_key=API_KEY, max_api_calls_per_day=200)
    with (
        patch.object(sys, "argv", argv),
        patch.object(collect_news, "NewsCollector", lambda source: collector),
        patch.object(collect_news, "settings", settings),
    ):
        code = collect_news.main()
    return code, database


def recorded_run(database):
    """The status and error message collect_daily_news wrote to collection_runs."""
    call = database.complete_collection_run.call_args
    return call.kwargs["status"], call.kwargs.get("error_message")


@pytest.fixture(autouse=True)
def _restore_httpx_log_levels():
    """collect_news.main() raises the httpx loggers' level to WARNING; put it back for other tests."""
    levels = {name: logging.getLogger(name).level for name in ("httpx", "httpcore")}
    yield
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


class TestRunOutcome:
    """AC2-AC4: exit codes and the collection_runs row."""

    @pytest.mark.parametrize("source", SOURCES)
    def test_every_call_failed_exits_2_and_is_not_success(self, source):
        code, database = run_main(source, rate_limited)

        status, error_message = recorded_run(database)
        assert code == 2
        assert status == "partial"
        assert error_message.startswith(f"{source}: all ")
        assert "rate_limited=" in error_message

    @pytest.mark.parametrize("source", SOURCES)
    def test_some_calls_failed_exits_0_with_counts(self, source):
        def first_fails(request, n):
            if n == 1:
                return rate_limited(request, n)
            return httpx.Response(200, json=ok_body(source, []))

        stats_seen = []
        real = NewsCollector.collect_daily_news

        def spy(self, *a, **kw):
            stats = real(self, *a, **kw)
            stats_seen.append(stats)
            return stats

        with patch.object(NewsCollector, "collect_daily_news", spy):
            code, database = run_main(source, first_fails)

        status, error_message = recorded_run(database)
        assert code == 0
        assert status == "success"
        assert error_message is None
        assert stats_seen[0].fetch_failures == {"rate_limited": 1}

    @pytest.mark.parametrize("source", SOURCES)
    def test_a_save_failure_still_exits_2(self, source):
        database = MagicMock()
        database.upsert_article.side_effect = RuntimeError("database refused the row")

        code, database = run_main(
            source, lambda r, n: httpx.Response(200, json=ok_body(source, [article(source)])), database=database
        )

        status, error_message = recorded_run(database)
        assert code == 2
        assert status == "partial"
        assert "Failed to save article" in error_message

    def test_an_unexpected_error_fails_the_run_with_exit_1(self):
        def boom(request, n):
            raise RuntimeError("a bug, not a fetch failure")

        code, database = run_main("gdelt", boom)

        status, _ = recorded_run(database)
        assert code == 1
        assert status == "failed"

    def test_every_call_failed_in_a_dry_run_exits_2(self):
        code, _ = run_main("gdelt", connection_error, argv_extra=["--dry-run"])

        assert code == 2

    def test_summary_names_the_failures_by_class(self, caplog):
        caplog.set_level(logging.INFO)

        run_main("gdelt", rate_limited)

        queries = len(GDELTClient().generate_search_queries())
        assert f"Failed calls: {queries} (rate_limited={queries})" in caplog.text
        assert "gdelt fetch failed: rate_limited (HTTP 429)" in caplog.text


class TestApiKeyStaysOutOfLogs:
    """The key travels in NewsData's query string, and httpx logs each request's URL at INFO.

    These run through collect_news.main(), so its setup_logging decides the httpx logger's level;
    the test sets no logger level of its own besides the root's.
    """

    @pytest.mark.parametrize(
        "respond",
        [
            lambda r, n: httpx.Response(200, json=ok_body("newsdata", [NEWSDATA_ARTICLE])),
            lambda r, n: httpx.Response(503),
            lambda r, n: httpx.Response(
                401, json={"status": "error", "results": {"code": "Unauthorized", "message": f"key {API_KEY} invalid"}}
            ),
            lambda r, n: (_ for _ in ()).throw(httpx.ConnectError(f"cannot reach {r.url}", request=r)),
        ],
        ids=["200", "retried-503", "401-echoes-key", "connect-error-with-url"],
    )
    def test_no_log_line_holds_the_key(self, caplog, respond):
        caplog.set_level(logging.DEBUG)

        run_main("newsdata", respond)

        assert "Collection complete" in caplog.text
        assert API_KEY not in caplog.text


class TestZeroCalls:
    def test_a_run_that_made_no_call_warns_without_an_error(self, caplog):
        client, recorder = make_client("gdelt", rate_limited)
        client.api_calls_made = 5  # already at the cap, as a reused client can be
        collector = make_collector("gdelt", client)

        stats = collector.collect_from_api(max_calls=5, dry_run=True)

        assert recorder.requests == []
        assert stats.errors == []
        assert "no API call was made" in caplog.text


class TestClientReuse:
    def test_the_all_failed_rule_counts_only_this_runs_calls(self):
        """A client reused across runs (as gdelt_backfill.py does) has a cumulative api_calls_made."""
        queries = len(GDELTClient().generate_search_queries())

        def succeeds_then_fails(request, n):
            if n <= queries:
                return httpx.Response(200, json={})
            return httpx.Response(429)

        client, _ = make_client("gdelt", succeeds_then_fails)
        collector = make_collector("gdelt", client)

        first = collector.collect_from_api(dry_run=True)
        second = collector.collect_from_api(dry_run=True)

        assert first.errors == []
        assert second.errors == [f"gdelt: all {queries} calls failed (rate_limited={queries})"]
        # api_calls counts this run's calls (D075 §5), not the client's cumulative api_calls_made
        assert second.api_calls == queries
        assert client.api_calls_made == 2 * queries


class TestCombinedStats:
    def test_collect_daily_news_keeps_every_api_phase_field(self):
        def blocked_and_failing(request, n):
            if n == 1:
                return httpx.Response(429)
            item = dict(GDELT_ARTICLE, url=f"https://blocked.example/{n}", title=f"Nike story {n}")
            return httpx.Response(200, json={"articles": [item, {"title": "no url"}]})

        client, _ = make_client("gdelt", blocked_and_failing)
        collector = make_collector("gdelt", client)

        with patch("src.data_collection.collector.BLOCKED_DOMAINS", ["blocked.example"]):
            stats = collector.collect_daily_news(dry_run=True)

        assert stats.fetch_failures == {"rate_limited": 1}
        assert stats.articles_blocked_domain == 3
        assert stats.articles_unparseable == 3


class TestErrorMessage:
    def test_none_without_errors(self):
        assert error_message_for([]) is None

    @pytest.mark.parametrize("n", [1, 5])
    def test_up_to_the_cap_lists_every_error_with_no_count(self, n):
        errors = [f"e{i}" for i in range(n)]

        assert error_message_for(errors) == "; ".join(errors)

    def test_capped_with_a_count_of_the_rest(self):
        message = error_message_for([f"e{i}" for i in range(7)])

        assert message == "e0; e1; e2; e3; e4 (+2 more)"

    def test_default_stats_have_no_failures(self):
        stats = CollectionStats()

        assert stats.fetch_failures == {}
        assert stats.articles_unparseable == 0
