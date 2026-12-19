"""Turn one GDELT GKG 2.1 file into article records (#390, D074).

GDELT publishes a Global Knowledge Graph file every 15 minutes: a zip holding one tab-separated
member, ``<YYYYMMDDHHMMSS>.gkg.csv``, one row per article it processed, 27 fields a row (#389's
spike measured the layout). ``parse_gkg_file`` reads one such file from bytes already in memory
and returns a ``FetchResult``: the brand-matched web articles as ``ArticleData``, or the failure
that refused the whole file. It makes no network call and touches no database; fetching, state
and saving are #392's.

Nothing in the bytes makes it raise:

- an md5 that is not the one GDELT lists: ``checksum``;
- a zip that cannot be read, more or fewer than one member, a member not named like a GKG file,
  a member compressed other than stored or deflate, or a member that declares more bytes unzipped
  than ``settings.gkg_max_uncompressed_bytes``: ``parse``;
- a row without 27 fields, a web row whose URL or title cannot be stored, or a web row whose
  record cannot be built (anything that raises), is counted in ``unparseable`` and skipped; a file
  in which every row is such a row is ``parse``;
- a row that is not a web article, has no title, or names no tracked brand is left out and
  counted in ``dropped`` under ``non_web``, ``no_title`` or ``no_brand``.

So the rows a file held are ``len(articles) + unparseable + sum(dropped.values())``.

Brands come from three matchers, all using the collection patterns
(``brand_match.collection_brands_in_text``): the page title, and each entry of the organizations
(``V1ORGANIZATIONS``) and all-names (``V2.1ALLNAMES``) lists, matched one name at a time.
``raw_response`` records which matcher found which brand, for #398. On Running counts only with
"On" written "On" or "ON" (D073), so a lowercase organizations entry ("on running") does not name
it; an all-names entry in the source's casing does.
"""

from __future__ import annotations

import hashlib
import html
import io
import re
import unicodedata
import zipfile
import zlib
from datetime import datetime
from urllib.parse import urlsplit

from .api_client import ArticleData
from .brand_match import collection_brands_in_text
from .config import BRANDS, settings
# GKG_SOURCE is what a stored GKG row's raw_response["source"] says, and the bulk path's run
# source (D075); defined beside the run-source vocabulary and re-exported here
from .fetch_failures import GKG_SOURCE, FetchFailure, FetchResult

# Field indexes in a GKG 2.1 row (the documented order, as #389 found it)
FIELD_COUNT = 27
RECORD_ID = 0
DATE = 1
COLLECTION = 2
SOURCE_NAME = 3
URL = 4
ORGANIZATIONS = 13
SHARING_IMAGE = 18
ALL_NAMES = 23
EXTRAS_XML = 26

# V2SOURCECOLLECTIONIDENTIFIER of a web article
WEB_COLLECTION = "1"

MEMBER_NAME = re.compile(r"[0-9]{14}\.gkg\.csv")
_PAGE_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.S)
_WHITESPACE = re.compile(r"\s+")

# Column bounds of the articles table, so a parsed record is always storable: a value that fails
# an INSERT aborts the collector's shared session and the rest of its batch with it
MAX_URL_CHARS = 2048
MAX_SOURCE_NAME_CHARS = 255
# Title bytes (UTF-8) kept well below what one entry of the unique lower(title) btree index holds
MAX_TITLE_BYTES = 1000

# How many member names a refusal's detail lists
_DETAIL_MEMBERS = 3

# The compression methods a member may use. Reading bzip2 or LZMA decompresses without a size
# limit in CPython's zipfile, and a corrupt LZMA stream raises an error outside _ZIP_ERRORS.
_COMPRESSION_METHODS = {zipfile.ZIP_STORED: "stored", zipfile.ZIP_DEFLATED: "deflate"}

# What reading a zip can raise for bytes that are not a readable zip (a bad CRC is reported at
# the member's end as BadZipFile, an encrypted member as RuntimeError)
_ZIP_ERRORS = (
    zipfile.BadZipFile,
    NotImplementedError,
    RuntimeError,
    zlib.error,
    EOFError,
    OSError,
    ValueError,
)


class _Malformed(Exception):
    """A row that cannot become a storable record."""


class _Refused(Exception):
    """The file as a whole cannot be read."""


def article_id_for_url(url: str) -> str:
    """An article's id: the md5 hex of its URL, the rule of the DOC client (deleted in #393), so a
    URL stored by the DOC path collides with its GKG row."""
    return hashlib.md5(url.encode()).hexdigest()


def parse_gkg_file(data: bytes, expected_md5: str, *, max_uncompressed_bytes: int | None = None) -> FetchResult:
    """The brand-matched web articles of one GKG zip, or the failure that refused it (module docstring)."""
    cap = settings.gkg_max_uncompressed_bytes if max_uncompressed_bytes is None else max_uncompressed_bytes

    actual_md5 = hashlib.md5(data).hexdigest()
    if actual_md5 != expected_md5.strip().lower():
        return FetchResult(
            failure=FetchFailure.CHECKSUM,
            detail=f"md5 {actual_md5} is not the listed {expected_md5.strip()[:32]!r}",
        )

    try:
        member = _read_member(data, cap)
    except _Refused as refused:
        return FetchResult(failure=FetchFailure.PARSE, detail=str(refused))

    return _parse_rows(member)


def _read_member(data: bytes, cap: int) -> bytes:
    """The zip's one member's bytes, refused if it declares more than ``cap`` bytes unzipped."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(infos) != 1:
                raise _Refused(f"zip holds {len(infos)} members, not 1: {names[:_DETAIL_MEMBERS]!r}")
            info = infos[0]
            if not MEMBER_NAME.fullmatch(info.filename):
                raise _Refused(f"unexpected member name {info.filename[:80]!r}")
            if info.compress_type not in _COMPRESSION_METHODS:
                raise _Refused(f"member compression method {info.compress_type} is not stored or deflate")
            if info.file_size > cap:
                raise _Refused(f"member declares {info.file_size} bytes unzipped, over the cap of {cap}")
            # Ask for one byte past the declared size: zipfile passes the size asked for to zlib as
            # its output limit, so memory stays near the declared size (within the cap) however far
            # the data would expand, where a plain read() decompresses up to 1 GiB before trimming.
            # zipfile returns no more than the declared size and checks the CRC over what it
            # returns; the extra byte makes it read, and so check, even when the declared size is
            # 0 (read(0) returns b"" unchecked). A header that understates the size with a CRC of
            # the shorter content reads as that prefix: an accepted residual, since the md5 against
            # GDELT's listing is what the file is trusted on (D074 §4).
            with archive.open(info) as member:
                return member.read(info.file_size + 1)
    except _Refused:
        raise
    except _ZIP_ERRORS as e:
        raise _Refused(f"unreadable zip: {type(e).__name__}: {e}") from e


def _parse_rows(content: bytes) -> FetchResult:
    """The records of a member's rows, with what was left out counted."""
    articles: list[ArticleData] = []
    unparseable = 0
    dropped = {"non_web": 0, "no_title": 0, "no_brand": 0}
    for raw_line in content.split(b"\n"):
        line = raw_line.decode("utf-8", errors="replace").removesuffix("\r")
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) != FIELD_COUNT:
            unparseable += 1
            continue
        if fields[COLLECTION] != WEB_COLLECTION:
            dropped["non_web"] += 1
            continue
        try:
            outcome = _row_record(fields)
        except Exception:  # _Malformed, or anything else one bad row raises: never lose the file
            unparseable += 1
            continue
        if isinstance(outcome, str):
            dropped[outcome] += 1
        else:
            articles.append(outcome)

    dropped = {reason: n for reason, n in dropped.items() if n}
    if unparseable and not articles and not dropped:
        return FetchResult(
            failure=FetchFailure.PARSE,
            detail=f"all {unparseable} rows unparseable",
            unparseable=unparseable,
        )
    return FetchResult(articles=articles, unparseable=unparseable, dropped=dropped)


def _row_record(fields: list[str]) -> ArticleData | str:
    """A web row's record, or the ``dropped`` reason that leaves it out; raises ``_Malformed``."""
    url = fields[URL]
    if not _is_storable_url(url):
        raise _Malformed("url")

    title = _title(fields[EXTRAS_XML])
    if not title:
        return "no_title"
    if _has_control(title) or len(title.encode("utf-8")) > MAX_TITLE_BYTES:
        raise _Malformed("title")

    matched_by = {
        "title": collection_brands_in_text(title, BRANDS),
        "organizations": _names_brands(_split_names(fields[ORGANIZATIONS])),
        "all_names": _names_brands(_split_names(fields[ALL_NAMES], strip_offsets=True)),
    }
    found = {brand for brands in matched_by.values() for brand in brands}
    if not found:
        return "no_brand"

    source_name = _storable_name(fields[SOURCE_NAME])
    image_url = fields[SHARING_IMAGE] if _is_storable_url(fields[SHARING_IMAGE]) else None
    return ArticleData(
        article_id=article_id_for_url(url),
        title=title,
        url=url,
        image_url=image_url,
        published_at=_date(fields[DATE]),
        source_name=source_name,
        source_url=f"https://{source_name}" if source_name else None,
        language="en",
        country=[],
        brands_mentioned=[brand for brand in BRANDS if brand in found],
        raw_response={
            "source": GKG_SOURCE,
            "gkg_record_id": fields[RECORD_ID],
            "gkg_date": fields[DATE],
            "matched_by": matched_by,
        },
    )


def _title(extras_xml: str) -> str:
    """The page title from ``V2EXTRASXML``, entities unescaped and whitespace collapsed; "" if none."""
    match = _PAGE_TITLE.search(extras_xml)
    if not match:
        return ""
    return _WHITESPACE.sub(" ", html.unescape(match.group(1))).strip()


def _split_names(field: str, strip_offsets: bool = False) -> list[str]:
    """The entries of a ``;``-separated names field; all-names entries end in ``,<offset>``."""
    names = [entry.rsplit(",", 1)[0] if strip_offsets else entry for entry in field.split(";")]
    return [name for name in names if name.strip()]


def _names_brands(names: list[str]) -> list[str]:
    """The brands any one of ``names`` names on its own, in ``BRANDS`` order.

    Matching the names joined first finds every brand one of them names (a pattern that matches
    within one name matches it within the joined text), so only those are checked name by name,
    and no brand is found by a pattern spanning two names.
    """
    candidates = collection_brands_in_text("\n".join(names), BRANDS)
    return [brand for brand in candidates if any(collection_brands_in_text(name, [brand]) for name in names)]


def _date(value: str) -> datetime | None:
    """``V2.1DATE``, the file's processing time in UTC, naive like the deleted DOC path's ``seendate``."""
    try:
        return datetime.strptime(value, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def _has_control(text: str) -> bool:
    """Whether ``text`` holds a control character (NUL, C0 or C1)."""
    return any(unicodedata.category(ch) == "Cc" for ch in text)


def _is_storable_url(url: str) -> bool:
    """An http(s) URL with a host, no whitespace or control characters, that fits ``articles.url``."""
    if not url or len(url) > MAX_URL_CHARS or _has_control(url) or any(ch.isspace() for ch in url):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme.lower() in ("http", "https") and bool(parts.hostname)


def _storable_name(name: str) -> str | None:
    """``V2SOURCECOMMONNAME`` when it fits ``articles.source_name`` as one clean token, else None."""
    name = name.strip()
    if not name or len(name) > MAX_SOURCE_NAME_CHARS or _has_control(name) or any(ch.isspace() for ch in name):
        return None
    return name
