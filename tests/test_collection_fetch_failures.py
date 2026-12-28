"""Failed collection calls are counted by class, and a source whose every call failed fails the run (#387, D072).

The NewsData client runs for real against an httpx MockTransport; nothing reaches the network.
The GDELT DOC client these tests also covered was deleted in #393 (D077).
"""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from scripts import collect_news
from src.data_collection.api_client import NEWSDATA_KEY_HEADER, NEWSDATA_LATEST_URL, NewsDataClient
from src.data_collection.collector import CollectionStats, NewsCollector, error_message_for
from src.data_collection.fetch_failures import FetchFailure, failure_for_request_error

API_KEY = "test-secret-key-387"

NEWSDATA_ARTICLE = {
    "article_id": "nd-1",
    "title": "Nike opens a recycling plant",
    "link": "https://news.example.com/nike-1",
    "description": "Nike said on Monday.",
    "pubDate": "2026-12-15 10:00:00",
    "source_url": "https://news.example.com",
}


def ok_body(items):
    return {"status": "success", "results": items, "nextPage": None}


class Recorder:
    """A MockTransport handler that answers every request from one function and records them."""

    def __init__(self, respond):
        self.respond = respond
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request, len(self.requests))


def make_client(respond, sleeps=None):
    recorder = Recorder(respond)
    http_client = httpx.Client(transport=httpx.MockTransport(recorder))
    client = NewsDataClient(
        api_key=API_KEY,
        http_client=http_client,
        retry_delay=7,
        sleep=(sleeps.append if sleeps is not None else (lambda _s: None)),
    )
    return client, recorder


def make_collector(client, database=None):
    return NewsCollector(database=database or MagicMock(), api_client=client, scraper=MagicMock())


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


class TestEachFailureCountedByClass:
    """AC1: each failure is counted under its class in the run's stats, for each client."""

    @pytest.mark.parametrize("respond,expected", FAILURE_CASES, ids=lambda v: getattr(v, "__name__", str(v)))
    def test_counted_in_run_stats(self, respond, expected):
        client, _ = make_client(respond)
        collector = make_collector(client)
        queries = len(client.generate_search_queries())

        stats = collector.collect_from_api(dry_run=True)

        assert stats.fetch_failures == {expected.value: queries}
        assert stats.api_calls == queries
        assert stats.articles_fetched == 0

    def test_items_that_do_not_parse_are_counted(self):
        bad = {"title": "Nike item with no link or url"}
        client, _ = make_client(lambda r, n: httpx.Response(200, json=ok_body([NEWSDATA_ARTICLE, bad])))

        result = client.search_news("Nike")

        assert result.failure is None
        assert len(result.articles) == 1
        assert result.unparseable == 1

    def test_a_fetch_whose_every_item_fails_to_parse_is_a_parse_failure(self):
        bad = {"title": "Nike item with no link or url"}
        client, _ = make_client(lambda r, n: httpx.Response(200, json=ok_body([bad, "not an object"])))

        result = client.search_news("Nike")

        assert result.failure is FetchFailure.PARSE
        assert result.unparseable == 2

    def test_newsdata_error_status_in_a_200_body_is_http_error(self):
        body = {"status": "error", "results": {"code": "UnsupportedFilter", "message": "bad filter"}}
        client, _ = make_client(lambda r, n: httpx.Response(200, json=body))

        result = client.search_news("Nike")

        assert result.failure is FetchFailure.HTTP_ERROR
        assert "UnsupportedFilter" in result.detail

    def test_newsdata_body_not_an_object_is_parse(self):
        client, _ = make_client(lambda r, n: httpx.Response(200, json=["a", "list"]))

        assert client.search_news("Nike").failure is FetchFailure.PARSE

    def test_newsdata_results_not_a_list_is_parse(self):
        client, _ = make_client(lambda r, n: httpx.Response(200, json={"status": "success", "results": None}))

        assert client.search_news("Nike").failure is FetchFailure.PARSE

    def test_an_undecodable_body_is_parse_and_other_request_errors_transport(self):
        request = httpx.Request("GET", "https://example.com")

        assert failure_for_request_error(httpx.DecodingError("bad gzip", request=request)) is FetchFailure.PARSE
        assert failure_for_request_error(httpx.RemoteProtocolError("disconnected", request=request)) is FetchFailure.TRANSPORT

    def test_an_error_that_is_not_a_request_error_propagates(self):
        def boom(request, n):
            raise RuntimeError("a bug, not a fetch failure")

        client, _ = make_client(boom)

        with pytest.raises(RuntimeError):
            client.search_news("Nike")


class TestNewsDataRequest:
    """What NewsData is asked, and when it is asked again."""

    def test_request_targets_latest_with_the_sdk_parameters(self):
        client, recorder = make_client(lambda r, n: httpx.Response(200, json=ok_body([])))

        client.search_news("Nike OR Adidas")

        (request,) = recorder.requests
        assert str(request.url).split("?")[0] == NEWSDATA_LATEST_URL
        assert dict(request.url.params) == {"q": "Nike OR Adidas", "language": "en"}

    @pytest.mark.parametrize(
        "respond",
        [lambda r, n: httpx.Response(200, json=ok_body([])), lambda r, n: httpx.Response(503)],
        ids=["200", "retried-503"],
    )
    def test_the_key_is_in_the_header_and_in_no_url(self, respond):
        """#402: NewsData's X-ACCESS-KEY header, on the retry too; no request URL holds it."""
        client, recorder = make_client(respond)

        client.search_news("Nike", category="business", page="p2")

        assert recorder.requests
        for request in recorder.requests:
            assert request.headers[NEWSDATA_KEY_HEADER] == API_KEY
            assert "apikey" not in request.url.params
            assert API_KEY not in str(request.url)

    def test_spaces_in_the_query_are_encoded_as_percent_20(self):
        """As the newsdataapi SDK sent them (urlencode with quote); httpx's params= writes +."""
        client, recorder = make_client(lambda r, n: httpx.Response(200, json=ok_body([])))

        client.search_news('"Under Armour" OR Nike')

        raw_query = recorder.requests[0].url.query.decode()
        assert "q=%22Under%20Armour%22%20OR%20Nike" in raw_query
        assert "+" not in raw_query

    def test_category_and_page_are_sent_only_when_given(self):
        client, recorder = make_client(lambda r, n: httpx.Response(200, json=ok_body([])))

        client.search_news("Nike", category="business", page="p2")

        params = dict(recorder.requests[0].url.params)
        assert params["category"] == "business"
        assert params["page"] == "p2"

    def test_next_page_token_is_returned(self):
        body = {"status": "success", "results": [NEWSDATA_ARTICLE], "nextPage": "tok-2"}
        client, _ = make_client(lambda r, n: httpx.Response(200, json=body))

        assert client.search_news("Nike").next_page == "tok-2"

    @pytest.mark.parametrize("respond", [timeout, connection_error], ids=["timeout", "connection"])
    def test_transport_failure_is_retried_once(self, respond):
        sleeps = []
        client, recorder = make_client(respond, sleeps)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 2
        assert sleeps == [7]
        assert result.failure is FetchFailure.TRANSPORT
        assert client.api_calls_made == 1

    def test_server_error_is_retried_once_and_can_recover(self):
        def flaky(request, n):
            if n == 1:
                return httpx.Response(503)
            return httpx.Response(200, json=ok_body([NEWSDATA_ARTICLE]))

        sleeps = []
        client, recorder = make_client(flaky, sleeps)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 2
        assert sleeps == [7]
        assert result.failure is None
        assert len(result.articles) == 1

    @pytest.mark.parametrize("status", [500, 599])
    def test_a_persistent_server_error_is_retried_once(self, status):
        sleeps = []
        client, recorder = make_client(lambda r, n: httpx.Response(status), sleeps)

        result = client.search_news("Nike")

        assert len(recorder.requests) == 2
        assert sleeps == [7]
        assert result.failure is FetchFailure.HTTP_ERROR
        assert result.status_code == status
        assert client.api_calls_made == 1

    @pytest.mark.parametrize("respond", [rate_limited, forbidden, unparseable_body], ids=["429", "403", "parse"])
    def test_other_failures_are_not_retried(self, respond):
        sleeps = []
        client, recorder = make_client(respond, sleeps)

        client.search_news("Nike")

        assert len(recorder.requests) == 1
        assert sleeps == []

    def test_a_transport_error_carrying_the_url_keeps_the_key_out_of_the_result(self):
        def leaky(request, n):
            raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

        client, _ = make_client(leaky)

        result = client.search_news("Nike")

        assert result.failure is FetchFailure.TRANSPORT
        assert API_KEY not in result.detail


def run_main(respond, argv_extra=(), database=None):
    """Run collect_news.main() with the real NewsData client on a fake transport and a mock DB."""
    client, _ = make_client(respond)
    database = database or MagicMock()
    collector = make_collector(client, database)
    argv = ["collect_news.py", "--source", "newsdata", *argv_extra]
    # A stand-in for the frozen settings object, so no test reads or echoes the real key
    settings = SimpleNamespace(newsdata_api_key=API_KEY, max_api_calls_per_day=200)
    with (
        patch.object(sys, "argv", argv),
        patch.object(collect_news, "NewsCollector", lambda: collector),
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

    def test_every_call_failed_exits_2_and_is_not_success(self):
        code, database = run_main(rate_limited)

        status, error_message = recorded_run(database)
        assert code == 2
        assert status == "partial"
        assert error_message.startswith("newsdata: all ")
        assert "rate_limited=" in error_message

    def test_some_calls_failed_exits_0_with_counts(self):
        def first_fails(request, n):
            if n == 1:
                return rate_limited(request, n)
            return httpx.Response(200, json=ok_body([]))

        stats_seen = []
        real = NewsCollector.collect_daily_news

        def spy(self, *a, **kw):
            stats = real(self, *a, **kw)
            stats_seen.append(stats)
            return stats

        with patch.object(NewsCollector, "collect_daily_news", spy):
            code, database = run_main(first_fails)

        status, error_message = recorded_run(database)
        assert code == 0
        assert status == "success"
        assert error_message is None
        assert stats_seen[0].fetch_failures == {"rate_limited": 1}

    def test_a_save_failure_still_exits_2(self):
        database = MagicMock()
        database.upsert_article.side_effect = RuntimeError("database refused the row")

        code, database = run_main(
            lambda r, n: httpx.Response(200, json=ok_body([NEWSDATA_ARTICLE])), database=database
        )

        status, error_message = recorded_run(database)
        assert code == 2
        assert status == "partial"
        assert "Failed to save article" in error_message

    def test_an_unexpected_error_fails_the_run_with_exit_1(self):
        def boom(request, n):
            raise RuntimeError("a bug, not a fetch failure")

        code, database = run_main(boom)

        status, _ = recorded_run(database)
        assert code == 1
        assert status == "failed"

    def test_every_call_failed_in_a_dry_run_exits_2(self):
        code, _ = run_main(connection_error, argv_extra=["--dry-run"])

        assert code == 2

    def test_summary_names_the_failures_by_class(self, caplog):
        caplog.set_level(logging.INFO)

        run_main(rate_limited)

        queries = len(make_client(rate_limited)[0].generate_search_queries())
        assert f"Failed calls: {queries} (rate_limited={queries})" in caplog.text
        assert "newsdata fetch failed: rate_limited" in caplog.text


class TestApiKeyStaysOutOfLogs:
    """The key travels in a header (#402), and httpx logs each request's URL, not its headers.

    These run through collect_news.main(), so its setup_logging decides the httpx logger's level;
    the test sets no logger level of its own besides the root's.
    """

    @pytest.mark.parametrize(
        "respond",
        [
            lambda r, n: httpx.Response(200, json=ok_body([NEWSDATA_ARTICLE])),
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

        run_main(respond)

        assert "Collection complete" in caplog.text
        assert API_KEY not in caplog.text

    def test_a_client_outside_collect_news_logs_no_key_with_httpx_at_debug(self, caplog):
        """#402: a caller without setup_logging (a notebook, an agent workflow) leaks no key.

        MockTransport bypasses httpcore, whose DEBUG trace prints only the request's method; this
        pins httpx's own INFO request line, which holds the full URL.
        """
        caplog.set_level(logging.DEBUG)
        caplog.set_level(logging.DEBUG, logger="httpx")
        client, _ = make_client(lambda r, n: httpx.Response(200, json=ok_body([NEWSDATA_ARTICLE])))

        client.search_news("Nike OR Adidas")

        assert "HTTP Request: GET" in caplog.text
        assert API_KEY not in caplog.text


class TestZeroCalls:
    def test_a_run_that_made_no_call_warns_without_an_error(self, caplog):
        client, recorder = make_client(rate_limited)
        client.api_calls_made = 5  # already at the cap, as a reused client can be
        collector = make_collector(client)

        stats = collector.collect_from_api(max_calls=5, dry_run=True)

        assert recorder.requests == []
        assert stats.errors == []
        assert "no API call was made" in caplog.text


class TestClientReuse:
    def test_the_all_failed_rule_counts_only_this_runs_calls(self):
        """A client reused across runs has a cumulative api_calls_made."""
        queries = len(make_client(rate_limited)[0].generate_search_queries())

        def succeeds_then_fails(request, n):
            if n <= queries:
                return httpx.Response(200, json=ok_body([]))
            return httpx.Response(429)

        client, _ = make_client(succeeds_then_fails)
        collector = make_collector(client)

        first = collector.collect_from_api(dry_run=True)
        second = collector.collect_from_api(dry_run=True)

        assert first.errors == []
        assert second.errors == [f"newsdata: all {queries} calls failed (rate_limited={queries})"]
        # api_calls counts this run's calls (D075 §5), not the client's cumulative api_calls_made
        assert second.api_calls == queries
        assert client.api_calls_made == 2 * queries


class TestCombinedStats:
    def test_collect_daily_news_keeps_every_api_phase_field(self):
        def blocked_and_failing(request, n):
            if n == 1:
                return httpx.Response(429)
            item = dict(NEWSDATA_ARTICLE, article_id=f"nd-{n}", link=f"https://blocked.example/{n}",
                        source_url="https://blocked.example", title=f"Nike story {n}")
            return httpx.Response(200, json=ok_body([item, {"title": "no link"}]))

        client, _ = make_client(blocked_and_failing)
        collector = make_collector(client)

        with patch("src.data_collection.collector.BLOCKED_DOMAINS", ["blocked.example"]):
            stats = collector.collect_daily_news(dry_run=True)

        succeeded = len(client.generate_search_queries()) - 1
        assert stats.fetch_failures == {"rate_limited": 1}
        assert stats.articles_blocked_domain == succeeded
        assert stats.articles_unparseable == succeeded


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
