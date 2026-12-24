"""GDELT's list of GKG files, and downloading one file into memory (#392, D076).

GDELT publishes a GKG file every 15 minutes and lists it in two text files: ``lastupdate.txt``
(the latest export, mentions and GKG files) and ``masterfilelist.txt`` (every file since 2015,
about 130 MB). Each line is ``<size> <md5> <url>``. The parser (``gkg_parser.parse_gkg_file``)
trusts a file on its md5 against this listing, so the listing is the integrity anchor (D074 §4)
and is read under these rules (D076 §4):

- HTTPS only, no HTTP fallback, no redirects, TLS verified (``verify=True``). Listed URLs
  (GDELT writes ``http://``) are rewritten to HTTPS and refused unless their host is exactly
  ``data.gdeltproject.org``.
- Catch-up reads the master list's tail with HTTP Range requests, widening the range until it
  reaches the stamp it needs. A reply must be a 206 whose ``Content-Range`` matches what was
  asked; a 200 (a server ignoring the range) is refused before its body is read.
- Any line naming a ``.gkg.csv.zip`` must be a well-formed listing, or the listing is refused, so
  no GKG file can drop out of the list unnoticed. A stamp listed twice with a different size or
  md5 is refused.
- Every body is requested and read as sent (``Accept-Encoding: identity``; a reply with another
  ``Content-Encoding`` is refused before its body is read), so each byte cap bounds memory, and
  every body must be read within ``READ_DEADLINE_SECONDS`` of the start of its read. Nothing
  bounds the request phase as a whole (D076 amendment §4's accepted residual; a run-level wall
  clock is #393's).

A listing that cannot be read raises ``ListingError`` with a failure class; it is a run error,
never a file fetch (D072: a poll is not a fetch). ``download`` returns a file's bytes or a
``FetchResult`` failure (``rate_limited`` on a 429, ``http_error`` on another status or a body not
the listed size, ``transport`` when the transfer did not complete; never ``parse``, so a download
fault is never taken for a file the parser refused), stops reading past the listed size, and
retries once on a transport failure or a 5xx (D072 §2's rule). Nothing is written to disk.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit

import httpx

from .fetch_failures import FetchFailure, FetchResult, failure_for_request_error, failure_for_status

logger = logging.getLogger(__name__)

GKG_HOST = "data.gdeltproject.org"
LASTUPDATE_URL = f"https://{GKG_HOST}/gdeltv2/lastupdate.txt"
MASTERFILELIST_URL = f"https://{GKG_HOST}/gdeltv2/masterfilelist.txt"

# GDELT's interval between files
SLOT = timedelta(minutes=15)

GKG_TIMEOUT_SECONDS = 60.0
GKG_RETRY_DELAY_SECONDS = 10.0

# The master list's tail is read from this many bytes and doubled until it reaches the stamp
# asked for. A day of listings is about 31 KB (three lines a slot, about 330 bytes with 8-digit
# sizes), so the start covers about four days, past the default catch-up ceiling of 3, and the cap
# about sixty-five, past the largest ceiling settings allow (MAX_CATCHUP_DAYS, tested in
# tests/test_gkg_feed.py::test_the_largest_tail_covers_the_largest_ceiling)
TAIL_START_BYTES = 128 * 1024
TAIL_MAX_BYTES = 2 * 1024 * 1024
MAX_CATCHUP_DAYS = 30

# A backfill (#394) reads the tail back to its start date, at most BACKFILL_REACH_DAYS before now:
# about 31 KB a day, so the cap covers about 260 days, past the reach
# (tests/test_gkg_feed.py::test_the_backfill_tail_covers_the_backfill_reach checks that the reach
# and a day fit, at GDELT's line lengths with headroom). It starts the read near
# the size its reach needs (TAIL_BYTES_PER_DAY a day, a little over the real size) rather than at
# TAIL_START_BYTES, so it does not double its way up.
BACKFILL_TAIL_MAX_BYTES = 8 * 1024 * 1024
BACKFILL_REACH_DAYS = 180
TAIL_BYTES_PER_DAY = 40 * 1024

# The longest a body may take to read, from the start of its read, checked as each chunk arrives
# (D076 amendment §4)
READ_DEADLINE_SECONDS = 300.0

# The longest listing file read whole (lastupdate.txt is three lines)
LASTUPDATE_MAX_BYTES = 64 * 1024

_STAMP = re.compile(r"[0-9]{14}")
_GKG_PATH = re.compile(r"/gdeltv2/([0-9]{14})\.gkg\.csv\.zip")
_MD5 = re.compile(r"[0-9a-f]{32}")
_DIGITS = re.compile(r"[0-9]+")
_CONTENT_RANGE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)")


class ListingError(Exception):
    """GDELT's file list could not be read or trusted."""

    def __init__(self, failure: FetchFailure, detail: str):
        super().__init__(f"{failure.value}: {detail}")
        self.failure = failure
        self.detail = detail


@dataclass(frozen=True)
class GkgListing:
    """One GKG file as GDELT lists it: its stamp, size, md5 and HTTPS URL."""

    stamp: str
    size: int
    md5: str
    url: str


@dataclass
class Download:
    """One file's bytes, or the failure that stopped its download; `retried` when it was retried."""

    data: bytes | None = None
    failure: FetchResult | None = None
    retried: bool = False


def stamp_time(stamp: str) -> datetime:
    """A stamp's UTC time; a ValueError for anything but 14 digits naming a time."""
    if not _STAMP.fullmatch(stamp):
        raise ValueError(f"not a GKG stamp: {stamp!r}")
    return datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def stamp_day(stamp: str) -> date:
    """The UTC day a stamp falls on."""
    return stamp_time(stamp).date()


def stamp_at(moment: datetime) -> str:
    """The stamp of the slot `moment` (aware) falls in."""
    moment = moment.astimezone(timezone.utc)
    floored = moment.replace(minute=moment.minute - moment.minute % 15, second=0, microsecond=0)
    return floored.strftime("%Y%m%d%H%M%S")


def parse_listing_line(line: str) -> GkgListing | None:
    """A GKG line of a GDELT list as a listing; None for a line naming no GKG file.

    Any line naming a ``.gkg.csv.zip`` is a GKG line, and one that is not exactly a size, an md5
    and a URL on the pinned host and path raises ListingError (`parse`), so a malformed GKG line
    is never skipped as another kind of file.
    """
    if ".gkg.csv.zip" not in line:
        return None
    parts = line.split()
    if len(parts) != 3:
        raise ListingError(FetchFailure.PARSE, f"GKG line without exactly a size, an md5 and a URL: {line[:160]!r}")
    size_text, md5, url = parts
    try:
        split = urlsplit(url)
        if split.scheme not in ("http", "https") or split.netloc != GKG_HOST:
            raise ListingError(FetchFailure.PARSE, f"listed GKG file on an unexpected host: {url[:120]!r}")
        match = _GKG_PATH.fullmatch(split.path)
        if match is None or split.query or split.fragment:
            raise ListingError(FetchFailure.PARSE, f"listed GKG file with an unexpected path: {url[:120]!r}")
        if not _DIGITS.fullmatch(size_text) or not _MD5.fullmatch(md5.lower()):
            raise ListingError(FetchFailure.PARSE, f"listed GKG file with an unreadable size or md5: {line[:160]!r}")
        stamp = match.group(1)
        stamp_time(stamp)
    except ValueError as e:
        raise ListingError(FetchFailure.PARSE, f"unreadable GKG line ({e}): {line[:160]!r}") from None
    return GkgListing(stamp=stamp, size=int(size_text), md5=md5.lower(), url=f"https://{GKG_HOST}{split.path}")


def merge_listings(*groups: Iterable[GkgListing]) -> list[GkgListing]:
    """The listings of every group by stamp, oldest first; a stamp listed twice differently is refused."""
    by_stamp: dict[str, GkgListing] = {}
    for group in groups:
        for listing in group:
            seen = by_stamp.get(listing.stamp)
            if seen is not None and seen != listing:
                raise ListingError(
                    FetchFailure.PARSE,
                    f"stamp {listing.stamp} listed twice: size {seen.size} md5 {seen.md5} and size {listing.size} md5 {listing.md5}",
                )
            by_stamp[listing.stamp] = listing
    return [by_stamp[stamp] for stamp in sorted(by_stamp)]


class GkgFeed:
    """GDELT's GKG file list and file downloads, over HTTPS (module docstring)."""

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        retry_delay: float = GKG_RETRY_DELAY_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        read_deadline: float = READ_DEADLINE_SECONDS,
    ):
        # follow_redirects=False: a redirect is an http_error, never followed off the pinned host
        self.client = http_client or httpx.Client(timeout=GKG_TIMEOUT_SECONDS, follow_redirects=False, verify=True)
        self.retry_delay = retry_delay
        self._sleep = sleep
        self._clock = clock
        self.read_deadline = read_deadline

    def latest(self) -> GkgListing:
        """The newest GKG file, from lastupdate.txt."""
        text = self._get_text(LASTUPDATE_URL, headers={}, expect=200, max_bytes=LASTUPDATE_MAX_BYTES)[0]
        listings = [listing for line in text.splitlines() if (listing := parse_listing_line(line))]
        if len(listings) != 1:
            raise ListingError(FetchFailure.PARSE, f"lastupdate.txt lists {len(listings)} GKG files, not 1")
        return listings[0]

    def since(
        self, after_stamp: str, *, max_bytes: int = TAIL_MAX_BYTES, start_bytes: int = TAIL_START_BYTES
    ) -> list[GkgListing]:
        """The GKG files listed after `after_stamp`, oldest first, from the master list's tail.

        Reads the tail with Range requests from `start_bytes` (at most `max_bytes`), doubling it
        until its first whole line is at or before `after_stamp`, or the whole list has been read;
        refused past `max_bytes`. A live run uses the defaults; a backfill passes
        BACKFILL_TAIL_MAX_BYTES (#394).
        """
        want = min(max(start_bytes, 1), max_bytes)
        while True:
            text, start = self._get_text(
                MASTERFILELIST_URL, headers={"Range": f"bytes=-{want}"}, expect=206, max_bytes=want
            )
            lines = text.splitlines()
            if start > 0:
                lines = lines[1:]  # the first line of a tail that does not start the file is partial
            listings = merge_listings(listing for line in lines if (listing := parse_listing_line(line)))
            reached = start == 0 or (listings and listings[0].stamp <= after_stamp)
            if reached:
                return [listing for listing in listings if listing.stamp > after_stamp]
            if want >= max_bytes:
                raise ListingError(
                    FetchFailure.PARSE,
                    f"masterfilelist.txt's last {want} bytes do not reach stamp {after_stamp}",
                )
            want = min(want * 2, max_bytes)

    def download(self, listing: GkgListing) -> Download:
        """One file's bytes, read no further than its listed size; retried once on transport or 5xx."""
        result = self._download_once(listing)
        if result.failure is not None and self._retryable(result.failure):
            logger.warning(
                f"gdelt_gkg download of {listing.stamp} failed: {result.failure.failure} "
                f"({result.failure.detail}); retrying once in {self.retry_delay:g}s"
            )
            self._sleep(self.retry_delay)
            result = self._download_once(listing)
            result.retried = True
        return result

    @staticmethod
    def _retryable(failure: FetchResult) -> bool:
        if failure.failure is FetchFailure.TRANSPORT:
            return True
        return failure.status_code is not None and 500 <= failure.status_code < 600

    def _download_once(self, listing: GkgListing) -> Download:
        try:
            with self.client.stream("GET", listing.url, headers=IDENTITY) as response:
                if response.status_code != 200:
                    return Download(
                        failure=FetchResult(
                            failure=failure_for_status(response.status_code),
                            detail=f"HTTP {response.status_code} for {listing.stamp}",
                            status_code=response.status_code,
                        )
                    )
                encoding = _content_encoding(response)
                if encoding is not None:
                    return Download(
                        failure=FetchResult(
                            failure=FetchFailure.HTTP_ERROR,
                            detail=f"{listing.stamp} sent with Content-Encoding {encoding!r}, not identity",
                        )
                    )
                body = bytearray()
                for chunk in self._chunks(response):
                    body.extend(chunk)
                    if len(body) > listing.size:
                        return Download(failure=_size_failure(listing, f"more than {listing.size}"))
        except _DeadlinePassed:
            return Download(
                failure=FetchResult(
                    failure=FetchFailure.TRANSPORT,
                    detail=f"{listing.stamp} not read within {self.read_deadline:g}s",
                )
            )
        except httpx.RequestError as e:
            # Every transfer fault is transport, a decoding error included: a download never
            # returns parse, which the collector reads as the parser refusing the file
            return Download(failure=FetchResult(failure=FetchFailure.TRANSPORT, detail=type(e).__name__))
        if len(body) != listing.size:
            return Download(failure=_size_failure(listing, str(len(body))))
        return Download(data=bytes(body))

    def _chunks(self, response: httpx.Response) -> Iterator[bytes]:
        """The body's bytes as sent, refused once the read deadline has passed."""
        deadline = self._clock() + self.read_deadline
        for chunk in response.iter_raw():
            if self._clock() > deadline:
                raise _DeadlinePassed
            yield chunk

    def _get_text(self, url: str, *, headers: dict[str, str], expect: int, max_bytes: int) -> tuple[str, int]:
        """A listing file's text (or a range of it) and the offset it starts at.

        Refuses any status but `expect` before reading the body, a 206 whose Content-Range is
        not the file's last `max_bytes` (or the whole file when shorter), and a body longer than
        `max_bytes`.
        """
        name = url.rsplit("/", 1)[1]
        try:
            with self.client.stream("GET", url, headers={**IDENTITY, **headers}) as response:
                if response.status_code != expect:
                    failure = failure_for_status(response.status_code)
                    raise ListingError(failure, f"HTTP {response.status_code} for {name}, expected {expect}")
                encoding = _content_encoding(response)
                if encoding is not None:
                    raise ListingError(FetchFailure.HTTP_ERROR, f"{name} sent with Content-Encoding {encoding!r}, not identity")
                start = 0
                if expect == 206:
                    start = _checked_range(response.headers.get("content-range"), max_bytes, name)
                body = bytearray()
                for chunk in self._chunks(response):
                    body.extend(chunk)
                    if len(body) > max_bytes:
                        raise ListingError(FetchFailure.PARSE, f"{name} is longer than {max_bytes} bytes")
        except _DeadlinePassed:
            raise ListingError(FetchFailure.TRANSPORT, f"{name} not read within {self.read_deadline:g}s") from None
        except httpx.RequestError as e:
            raise ListingError(failure_for_request_error(e), f"{type(e).__name__} reading {name}") from None
        if expect == 206 and len(body) != _range_length(response.headers.get("content-range")):
            raise ListingError(FetchFailure.PARSE, f"{name} range body is {len(body)} bytes, not what Content-Range says")
        try:
            return body.decode("utf-8"), start
        except UnicodeDecodeError:
            raise ListingError(FetchFailure.PARSE, f"{name} is not UTF-8") from None


# Every request asks for the body as stored, so a byte count is a count of what is held in memory
IDENTITY = {"Accept-Encoding": "identity"}


class _DeadlinePassed(Exception):
    """A read ran past READ_DEADLINE_SECONDS."""


def _content_encoding(response: httpx.Response) -> str | None:
    """A reply's Content-Encoding when it is anything but absent or identity."""
    encoding = response.headers.get("content-encoding", "").strip().lower()
    return encoding if encoding not in ("", "identity") else None


def _size_failure(listing: GkgListing, got: str) -> FetchResult:
    return FetchResult(
        failure=FetchFailure.HTTP_ERROR,
        detail=f"{listing.stamp} body is {got} bytes, listed as {listing.size}",
    )


def _checked_range(content_range: str | None, asked: int, name: str) -> int:
    """The start of a 206's range, refused unless it is the file's last `asked` bytes."""
    match = _CONTENT_RANGE.fullmatch((content_range or "").strip())
    if match is None:
        raise ListingError(FetchFailure.PARSE, f"{name} 206 with an unreadable Content-Range {content_range!r}")
    start, end, total = (int(group) for group in match.groups())
    if end != total - 1 or start != max(total - asked, 0) or start > end:
        raise ListingError(FetchFailure.PARSE, f"{name} 206 for bytes {start}-{end}/{total}, not the last {asked}")
    return start


def _range_length(content_range: str | None) -> int:
    start, end, _ = (int(group) for group in _CONTENT_RANGE.fullmatch((content_range or "").strip()).groups())
    return end - start + 1
