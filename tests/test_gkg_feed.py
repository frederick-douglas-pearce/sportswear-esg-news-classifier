"""GDELT's GKG file list and file downloads (#392, D076 §4).

`FakeGdelt` serves lastupdate.txt, masterfilelist.txt (honoring a Range request for its tail) and
GKG zips built in the test through an httpx MockTransport; tests/test_gkg_collector*.py reuse it.
"""

import hashlib
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from src.data_collection.fetch_failures import FetchFailure
from src.data_collection.gkg_feed import (
    GKG_HOST,
    LASTUPDATE_URL,
    MASTERFILELIST_URL,
    BACKFILL_REACH_DAYS,
    BACKFILL_TAIL_MAX_BYTES,
    TAIL_BYTES_PER_DAY,
    TAIL_MAX_BYTES,
    TAIL_START_BYTES,
    GkgFeed,
    GkgListing,
    ListingError,
    merge_listings,
    parse_listing_line,
    stamp_at,
    stamp_day,
    stamp_time,
)
from tests.test_gkg_parser import gkg_zip, row


def streamed(response: httpx.Response) -> httpx.Response:
    """`response` with its body as an unread stream, as a real transport returns it (iter_raw reads it)."""
    return httpx.Response(response.status_code, headers=response.headers, stream=httpx.ByteStream(response.content))


def mock_client(handler) -> httpx.Client:
    """A client whose transport answers every request from `handler`, bodies streamed."""
    return httpx.Client(transport=httpx.MockTransport(lambda request: streamed(handler(request))), follow_redirects=False)


def stamps_from(first: str, n: int) -> list[str]:
    """`n` consecutive 15-minute stamps starting at `first`."""
    start = stamp_time(first)
    return [(start + timedelta(minutes=15 * i)).strftime("%Y%m%d%H%M%S") for i in range(n)]


def gkg_file(stamp: str, *titles: str) -> bytes:
    """A GKG zip for `stamp` holding one web row per title (default: one Nike story)."""
    titles = titles or (f"Nike story {stamp}",)
    rows = [
        row(url=f"https://news.example.com/{stamp}/{i}", title=title, date=stamp, record_id=f"{stamp}-{i}")
        for i, title in enumerate(titles)
    ]
    return gkg_zip(*rows, member=f"{stamp}.gkg.csv")


class FakeGdelt:
    """GDELT's file host, faked: listings and files built in the test.

    `files` maps a stamp to its zip bytes; `listed_md5` overrides a stamp's listed md5 (an md5
    mismatch); `responses` maps a stamp to a list of handlers tried in turn before the file is
    served (a 503, a transport error); `filler` lines pad the master list ahead of the GKG lines.
    """

    def __init__(self, files: dict[str, bytes], filler: int = 0):
        self.files = dict(files)
        self.listed_md5: dict[str, str] = {}
        self.listed_size: dict[str, int] = {}
        self.responses: dict[str, list] = {}
        self.filler = filler
        self.requests: list[httpx.Request] = []
        self.lastupdate_status = 200
        self.master_status = 206

    def line(self, stamp: str) -> str:
        data = self.files[stamp]
        md5 = self.listed_md5.get(stamp, hashlib.md5(data).hexdigest())
        size = self.listed_size.get(stamp, len(data))
        return f"{size} {md5} http://{GKG_HOST}/gdeltv2/{stamp}.gkg.csv.zip"

    def other_lines(self, stamp: str) -> list[str]:
        return [
            f"100 {'a' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.export.CSV.zip",
            f"100 {'b' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.mentions.CSV.zip",
        ]

    def master_text(self) -> bytes:
        lines = [f"100 {'c' * 32} http://{GKG_HOST}/gdeltv2/20150218230000.export.CSV.zip"] * self.filler
        for stamp in sorted(self.files):
            lines += self.other_lines(stamp) + [self.line(stamp)]
        return ("\n".join(lines) + "\n").encode()

    def lastupdate_text(self) -> bytes:
        newest = max(self.files)
        return ("\n".join(self.other_lines(newest) + [self.line(newest)]) + "\n").encode()

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url == LASTUPDATE_URL:
            return httpx.Response(self.lastupdate_status, content=self.lastupdate_text())
        if url == MASTERFILELIST_URL:
            body = self.master_text()
            if self.master_status != 206:
                return httpx.Response(self.master_status, content=body)
            want = int(request.headers["range"].removeprefix("bytes=-"))
            start = max(len(body) - want, 0)
            return httpx.Response(
                206, content=body[start:], headers={"content-range": f"bytes {start}-{len(body) - 1}/{len(body)}"}
            )
        stamp = url.rsplit("/", 1)[1][:14]
        queued = self.responses.get(stamp)
        if queued:
            return queued.pop(0)(request)
        if stamp in self.files and url == f"https://{GKG_HOST}/gdeltv2/{stamp}.gkg.csv.zip":
            return httpx.Response(200, content=self.files[stamp])
        return httpx.Response(404)

    def feed(self) -> GkgFeed:
        return GkgFeed(http_client=mock_client(self.handler), retry_delay=0, sleep=lambda _: None)

    def file_requests(self, stamp: str) -> int:
        return sum(1 for r in self.requests if str(r.url).endswith(f"/{stamp}.gkg.csv.zip"))


def unavailable(request):
    return httpx.Response(503)


def connection_refused(request):
    raise httpx.ConnectError("refused", request=request)


STAMPS = stamps_from("20261218000000", 4)


# Stamps


def test_stamp_helpers():
    assert stamp_time("20261218081500") == datetime(2026, 12, 18, 8, 15, tzinfo=timezone.utc)
    assert stamp_day("20261218234500").isoformat() == "2026-12-18"
    assert stamp_at(datetime(2026, 12, 18, 8, 29, 59, tzinfo=timezone.utc)) == "20261218081500"
    with pytest.raises(ValueError):
        stamp_time("2026121808150")


# Listing lines


def test_a_listing_line_is_rewritten_to_https():
    listing = parse_listing_line(f"3818869 EE6DA6195FC4F01C434EDA0D517B4D17 http://{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip")
    assert listing == GkgListing(
        stamp="20261218083000",
        size=3818869,
        md5="ee6da6195fc4f01c434eda0d517b4d17",
        url=f"https://{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip",
    )


def test_lines_naming_other_files_are_not_listings():
    assert parse_listing_line(f"79464 {'c' * 32} http://{GKG_HOST}/gdeltv2/20261218083000.export.CSV.zip") is None
    assert parse_listing_line("") is None


@pytest.mark.parametrize(
    "url",
    [
        "http://evil.example.com/gdeltv2/20261218083000.gkg.csv.zip",
        f"http://{GKG_HOST}.evil.example.com/gdeltv2/20261218083000.gkg.csv.zip",
        f"http://{GKG_HOST}:8080/gdeltv2/20261218083000.gkg.csv.zip",
        f"ftp://{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip",
        f"http://{GKG_HOST}/other/20261218083000.gkg.csv.zip",
        f"http://{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip?x=.gkg.csv.zip",
        f"http://user@evil.example.com/gdeltv2/20261218083000.gkg.csv.zip",
    ],
)
def test_a_gkg_line_off_the_pinned_host_or_path_is_refused(url):
    with pytest.raises(ListingError) as refused:
        parse_listing_line(f"100 {'a' * 32} {url}")
    assert refused.value.failure is FetchFailure.PARSE


@pytest.mark.parametrize(
    "size, md5", [("12x", "a" * 32), ("100", "a" * 31), ("100", "g" * 32), ("\u00b2", "a" * 32), ("\u0663\u0663", "a" * 32)]
)
def test_a_gkg_line_with_an_unreadable_size_or_md5_is_refused(size, md5):
    with pytest.raises(ListingError) as refused:
        parse_listing_line(f"{size} {md5} http://{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip")
    assert refused.value.failure is FetchFailure.PARSE


@pytest.mark.parametrize(
    "line",
    [
        f"100 {'a' * 32} http://{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip extra",
        f"100 http://{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip",
        f"100 {'a' * 32} http://{GKG_HOST}/gdeltv2/20261399000000.gkg.csv.zip",
        f"100 {'a' * 32} http://[::1/gdeltv2/20261218083000.gkg.csv.zip",
        f"100 {'a' * 32} http://{GKG_HOST}:abc/gdeltv2/20261218083000.gkg.csv.zip",
        f"100 {'a' * 32} http://user@{GKG_HOST}/gdeltv2/20261218083000.gkg.csv.zip",
    ],
    ids=["four-fields", "no-md5", "impossible-date", "bad-netloc", "bad-port", "userinfo"],
)
def test_a_malformed_gkg_line_is_a_listing_error_never_skipped(line):
    with pytest.raises(ListingError) as refused:
        parse_listing_line(line)
    assert refused.value.failure is FetchFailure.PARSE


def test_the_largest_tail_covers_the_largest_ceiling():
    """MAX_CATCHUP_DAYS of listings, at GDELT's real line lengths with headroom, fit in TAIL_MAX_BYTES."""
    from src.data_collection.gkg_feed import MAX_CATCHUP_DAYS

    stamp = "20261218083000"
    slot = (
        f"99999999 {'a' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.export.CSV.zip\n"
        f"99999999 {'a' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.mentions.CSV.zip\n"
        f"99999999 {'a' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.gkg.csv.zip\n"
    )
    assert len(slot.encode()) * 96 * (MAX_CATCHUP_DAYS + 1) < TAIL_MAX_BYTES
    assert len(slot.encode()) * 96 * 4 < TAIL_START_BYTES  # the default ceiling, and a day before it


def test_a_stamp_listed_twice_differently_is_refused():
    one = GkgListing("20261218083000", 10, "a" * 32, "https://x")
    other = GkgListing("20261218083000", 10, "b" * 32, "https://x")
    assert merge_listings([one], [one]) == [one]
    with pytest.raises(ListingError, match="listed twice"):
        merge_listings([one], [other])


# lastupdate.txt


def test_latest_is_the_gkg_line_of_lastupdate():
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    assert fake.feed().latest().stamp == STAMPS[-1]


@pytest.mark.parametrize("status, failure", [(503, FetchFailure.HTTP_ERROR), (429, FetchFailure.RATE_LIMITED), (302, FetchFailure.HTTP_ERROR)])
def test_a_lastupdate_that_does_not_answer_200_is_a_listing_error(status, failure):
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    fake.lastupdate_status = status
    with pytest.raises(ListingError) as refused:
        fake.feed().latest()
    assert refused.value.failure is failure


def test_a_lastupdate_that_cannot_be_reached_is_a_transport_listing_error():
    feed = GkgFeed(http_client=mock_client(connection_refused))
    with pytest.raises(ListingError) as refused:
        feed.latest()
    assert refused.value.failure is FetchFailure.TRANSPORT


def test_the_feed_follows_no_redirect_and_verifies_tls(monkeypatch):
    built = {}

    class Recorder:
        def __init__(self, **kwargs):
            built.update(kwargs)

    monkeypatch.setattr(httpx, "Client", Recorder)
    GkgFeed()
    assert built["follow_redirects"] is False and built["verify"] is True
    assert LASTUPDATE_URL.startswith("https://") and MASTERFILELIST_URL.startswith("https://")


def test_every_request_asks_for_the_body_as_stored():
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    feed = fake.feed()
    feed.download(feed.latest())
    feed.since(STAMPS[0])
    assert fake.requests and all(r.headers["accept-encoding"] == "identity" for r in fake.requests)


class Tripwire(httpx.SyncByteStream):
    """A body that records how many chunks were read, and raises if read past `limit` chunks."""

    def __init__(self, chunks, limit=None, raise_after=None):
        self.chunks = chunks
        self.limit = limit
        self.raise_after = raise_after
        self.read = 0

    def __iter__(self):
        for chunk in self.chunks:
            if self.raise_after is not None and self.read == self.raise_after:
                raise httpx.DecodingError("bad stream")
            self.read += 1
            if self.limit is not None and self.read > self.limit:
                raise AssertionError(f"read {self.read} chunks")
            yield chunk


def raw_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_a_200_for_a_range_request_is_refused_before_its_body_is_read():
    body = Tripwire([b"x" * 1000] * 5, limit=0)
    feed = GkgFeed(http_client=raw_client(lambda request: httpx.Response(200, stream=body)))
    with pytest.raises(ListingError, match="expected 206"):
        feed.since("20261218000000")
    assert body.read == 0


def test_a_content_coded_reply_is_refused_before_its_body_is_read():
    body = Tripwire([b"x" * 1000] * 5, limit=0)
    feed = GkgFeed(
        http_client=raw_client(lambda request: httpx.Response(200, headers={"content-encoding": "gzip"}, stream=body))
    )
    download = feed.download(GkgListing("20261218000000", 5000, "a" * 32, f"https://{GKG_HOST}/gdeltv2/20261218000000.gkg.csv.zip"))
    assert download.failure.failure is FetchFailure.HTTP_ERROR and "Content-Encoding" in download.failure.detail
    assert body.read == 0
    with pytest.raises(ListingError, match="Content-Encoding"):
        feed.latest()


def test_a_download_stops_reading_past_the_listed_size():
    body = Tripwire([b"x" * 100] * 50, limit=3)
    feed = GkgFeed(http_client=raw_client(lambda request: httpx.Response(200, stream=body)))
    download = feed.download(GkgListing("20261218000000", 250, "a" * 32, f"https://{GKG_HOST}/gdeltv2/20261218000000.gkg.csv.zip"))
    assert download.failure.failure is FetchFailure.HTTP_ERROR and body.read == 3


def test_a_decoding_error_mid_download_is_transport_and_retried():
    bodies = [Tripwire([b"x" * 10] * 3, raise_after=1), Tripwire([b"x" * 10] * 3)]
    feed = GkgFeed(http_client=raw_client(lambda request: httpx.Response(200, stream=bodies.pop(0))), retry_delay=0, sleep=lambda _: None)
    download = feed.download(GkgListing("20261218000000", 30, "a" * 32, f"https://{GKG_HOST}/gdeltv2/20261218000000.gkg.csv.zip"))
    assert download.data == b"x" * 30 and download.retried


def test_a_decoding_error_on_both_tries_is_transport_never_parse():
    bodies = [Tripwire([b"x"] * 3, raise_after=1), Tripwire([b"x"] * 3, raise_after=1)]
    feed = GkgFeed(http_client=raw_client(lambda request: httpx.Response(200, stream=bodies.pop(0))), retry_delay=0, sleep=lambda _: None)
    download = feed.download(GkgListing("20261218000000", 3, "a" * 32, f"https://{GKG_HOST}/gdeltv2/20261218000000.gkg.csv.zip"))
    assert download.failure.failure is FetchFailure.TRANSPORT


def test_a_download_past_its_deadline_is_transport():
    ticks = iter(range(0, 1000, 100))
    feed = GkgFeed(
        http_client=raw_client(lambda request: httpx.Response(200, stream=Tripwire([b"x"] * 10))),
        clock=lambda: next(ticks),
        read_deadline=250,
        retry_delay=0,
        sleep=lambda _: None,
    )
    download = feed.download(GkgListing("20261218000000", 10, "a" * 32, f"https://{GKG_HOST}/gdeltv2/20261218000000.gkg.csv.zip"))
    assert download.failure.failure is FetchFailure.TRANSPORT and "not read within" in download.failure.detail


def test_a_listing_read_past_its_deadline_is_a_transport_listing_error():
    ticks = iter(range(0, 1000, 100))
    feed = GkgFeed(
        http_client=raw_client(lambda request: httpx.Response(200, stream=Tripwire([b"x"] * 10))),
        clock=lambda: next(ticks),
        read_deadline=250,
    )
    with pytest.raises(ListingError) as refused:
        feed.latest()
    assert refused.value.failure is FetchFailure.TRANSPORT


def test_a_lastupdate_longer_than_its_cap_is_refused():
    from src.data_collection.gkg_feed import LASTUPDATE_MAX_BYTES

    feed = GkgFeed(http_client=mock_client(lambda request: httpx.Response(200, content=b"x" * (LASTUPDATE_MAX_BYTES + 1))))
    with pytest.raises(ListingError, match="longer than"):
        feed.latest()


def test_a_range_body_not_the_length_its_content_range_states_is_refused():
    def short(request):
        want = int(request.headers["range"].removeprefix("bytes=-"))
        return httpx.Response(206, content=b"x" * 10, headers={"content-range": f"bytes 0-99/100"} if want >= 100 else {})

    feed = GkgFeed(http_client=mock_client(short))
    with pytest.raises(ListingError, match="not what Content-Range says"):
        feed.since("20261218000000")


def test_the_partial_first_line_of_a_tail_is_dropped(monkeypatch):
    from src.data_collection import gkg_feed

    stamps = stamps_from("20261218000000", 20)
    fake = FakeGdelt({s: gkg_file(s) for s in stamps})
    body = fake.master_text()
    cut_line = fake.line(stamps[10]).encode()
    cut = body.index(cut_line) + len(cut_line.split(b" ")[0]) + 5  # inside the md5: a two-field line remains
    monkeypatch.setattr(gkg_feed, "TAIL_START_BYTES", len(body) - cut)
    listings = fake.feed().since(stamps[11])
    assert [listing.stamp for listing in listings] == stamps[12:]


# masterfilelist.txt's tail


def test_since_lists_the_files_after_a_stamp_oldest_first():
    stamps = stamps_from("20261218000000", 10)
    fake = FakeGdelt({s: gkg_file(s) for s in stamps})
    assert [listing.stamp for listing in fake.feed().since(stamps[5])] == stamps[6:]


def test_since_widens_the_range_until_it_reaches_the_stamp():
    stamps = stamps_from("20261210000000", 900)  # about 9 days of slots: more than the first tail holds
    fake = FakeGdelt({s: b"x" for s in stamps})
    listings = fake.feed().since(stamps[10])
    assert [listing.stamp for listing in listings] == stamps[11:]
    ranges = [r.headers["range"] for r in fake.requests if str(r.url) == MASTERFILELIST_URL]
    assert ranges[0] == f"bytes=-{TAIL_START_BYTES}"
    assert ranges[1] == f"bytes=-{TAIL_START_BYTES * 2}"


def test_since_refuses_a_tail_that_never_reaches_the_stamp():
    # More listings after the stamp than the largest tail holds (FakeGdelt's three lines a slot,
    # about 310 bytes with 1-byte files, are over the 250 the stamp count assumes)
    stamps = stamps_from("20261001000000", TAIL_MAX_BYTES // 250)
    fake = FakeGdelt({s: b"x" for s in stamps}, filler=10)
    with pytest.raises(ListingError, match="do not reach"):
        fake.feed().since("20260901000000")
    ranges = [r.headers["range"] for r in fake.requests if str(r.url) == MASTERFILELIST_URL]
    assert ranges[-1] == f"bytes=-{TAIL_MAX_BYTES}"


def test_the_backfill_tail_covers_the_backfill_reach():
    """BACKFILL_REACH_DAYS of listings, at GDELT's real line lengths with headroom, fit in the backfill's cap (#394)."""
    stamp = "20261218083000"
    slot = (
        f"99999999 {'a' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.export.CSV.zip\n"
        f"99999999 {'a' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.mentions.CSV.zip\n"
        f"99999999 {'a' * 32} http://{GKG_HOST}/gdeltv2/{stamp}.gkg.csv.zip\n"
    )
    assert len(slot.encode()) * 96 * (BACKFILL_REACH_DAYS + 1) < BACKFILL_TAIL_MAX_BYTES
    assert len(slot.encode()) * 96 <= TAIL_BYTES_PER_DAY  # a day's start size is never short of a day


def test_since_reads_past_the_live_cap_when_given_a_larger_one():
    """The backfill's cap (#394): a tail the live cap refuses is read whole under a larger one."""
    stamps = stamps_from("20261001000000", TAIL_MAX_BYTES // 250)
    fake = FakeGdelt({s: b"x" for s in stamps}, filler=10)
    listings = fake.feed().since("20260901000000", max_bytes=4 * TAIL_MAX_BYTES)
    assert [listing.stamp for listing in listings] == stamps
    ranges = [r.headers["range"] for r in fake.requests if str(r.url) == MASTERFILELIST_URL]
    assert int(ranges[-1].removeprefix("bytes=-")) > TAIL_MAX_BYTES


def test_since_refuses_past_the_cap_it_is_given():
    stamps = stamps_from("20261210000000", 900)
    fake = FakeGdelt({s: b"x" for s in stamps})
    with pytest.raises(ListingError, match="do not reach"):
        fake.feed().since(stamps[10], max_bytes=TAIL_START_BYTES)
    ranges = [r.headers["range"] for r in fake.requests if str(r.url) == MASTERFILELIST_URL]
    assert ranges == [f"bytes=-{TAIL_START_BYTES}"]


def test_since_starts_at_the_size_it_is_given():
    stamps = stamps_from("20261210000000", 900)
    fake = FakeGdelt({s: b"x" for s in stamps})
    listings = fake.feed().since(stamps[10], start_bytes=TAIL_START_BYTES * 4, max_bytes=BACKFILL_TAIL_MAX_BYTES)
    assert [listing.stamp for listing in listings] == stamps[11:]
    ranges = [r.headers["range"] for r in fake.requests if str(r.url) == MASTERFILELIST_URL]
    assert ranges == [f"bytes=-{TAIL_START_BYTES * 4}"]


def test_since_refuses_a_200_for_a_range_request():
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    fake.master_status = 200
    with pytest.raises(ListingError, match="expected 206"):
        fake.feed().since(STAMPS[0])


@pytest.mark.parametrize("content_range", ["bytes 0-9/100", "bytes 50-98/100", "bytes 90-99/100", "", "items 1-2/3"])
def test_since_refuses_a_206_for_another_range(content_range):
    def handler(request):
        return httpx.Response(206, content=b"x" * 10, headers={"content-range": content_range})

    feed = GkgFeed(http_client=mock_client(handler))
    with pytest.raises(ListingError) as refused:
        feed.since("20261218000000")
    assert refused.value.failure is FetchFailure.PARSE


def test_since_refuses_a_stamp_the_tail_lists_twice_differently():
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    original = fake.master_text

    def doubled():
        return original() + fake.line(STAMPS[1]).replace(fake.line(STAMPS[1]).split()[1], "f" * 32).encode() + b"\n"

    fake.master_text = doubled
    with pytest.raises(ListingError, match="listed twice"):
        fake.feed().since(STAMPS[0])


# Downloads


def test_a_download_returns_the_listed_bytes():
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    listing = fake.feed().latest()
    download = fake.feed().download(listing)
    assert download.data == fake.files[STAMPS[-1]] and download.failure is None and not download.retried


@pytest.mark.parametrize("delta", [-1, 1])
def test_a_body_that_is_not_the_listed_size_is_an_http_error(delta):
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    fake.listed_size[STAMPS[-1]] = len(fake.files[STAMPS[-1]]) + delta
    feed = fake.feed()
    download = feed.download(feed.latest())
    assert download.data is None
    assert download.failure.failure is FetchFailure.HTTP_ERROR
    assert "listed as" in download.failure.detail


def test_a_5xx_is_retried_once_and_recovers():
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    fake.responses[STAMPS[-1]] = [unavailable]
    feed = fake.feed()
    download = feed.download(feed.latest())
    assert download.data == fake.files[STAMPS[-1]] and download.retried
    assert fake.file_requests(STAMPS[-1]) == 2


def test_a_transport_failure_retried_and_failing_again_is_a_failure():
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    fake.responses[STAMPS[-1]] = [connection_refused, connection_refused]
    feed = fake.feed()
    download = feed.download(feed.latest())
    assert download.failure.failure is FetchFailure.TRANSPORT and download.retried
    assert fake.file_requests(STAMPS[-1]) == 2


@pytest.mark.parametrize(
    "status, failure", [(404, FetchFailure.HTTP_ERROR), (429, FetchFailure.RATE_LIMITED), (302, FetchFailure.HTTP_ERROR)]
)
def test_a_non_5xx_status_is_not_retried(status, failure):
    fake = FakeGdelt({s: gkg_file(s) for s in STAMPS})
    fake.responses[STAMPS[-1]] = [lambda request: httpx.Response(status, headers={"location": "https://evil.example.com/"})]
    feed = fake.feed()
    download = feed.download(feed.latest())
    assert download.failure.failure is failure and not download.retried
    assert fake.file_requests(STAMPS[-1]) == 1
    assert not any("evil" in str(r.url) for r in fake.requests)
