"""Tests for the GKG file parser (#390, D074). Every file is a synthetic zip built here; no network."""

import hashlib
import io
import random
import zipfile
from datetime import datetime

import pytest

from src.data_collection.fetch_failures import FetchFailure
from src.data_collection.gdelt_client import GDELTClient
from src.data_collection.gkg_parser import (
    FIELD_COUNT,
    GKG_SOURCE,
    MAX_TITLE_BYTES,
    MAX_URL_CHARS,
    article_id_for_url,
    parse_gkg_file,
)

MEMBER = "20261214151500.gkg.csv"


def row(
    url="https://www.example.com/news/nike-story",
    title="Nike cuts jobs at its Oregon headquarters",
    collection="1",
    date="20261214151500",
    source="example.com",
    image="https://www.example.com/img.jpg",
    organizations="",
    all_names="",
    record_id="20261214151500-42",
    extras=None,
):
    """One GKG 2.1 row: 27 tab-separated fields, the ones the parser reads filled in."""
    fields = [""] * FIELD_COUNT
    fields[0] = record_id
    fields[1] = date
    fields[2] = collection
    fields[3] = source
    fields[4] = url
    fields[13] = organizations
    fields[18] = image
    fields[23] = all_names
    fields[26] = extras if extras is not None else (f"<PAGE_TITLE>{title}</PAGE_TITLE>" if title is not None else "")
    return "\t".join(fields)


def gkg_zip(*lines, member=MEMBER, extra_members=()):
    """A zip holding ``member`` with ``lines`` joined by newlines, plus any extra members."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, "\n".join(lines) + "\n")
        for name in extra_members:
            archive.writestr(name, "x")
    return buffer.getvalue()


def md5(data):
    return hashlib.md5(data).hexdigest()


def parse(data, **kwargs):
    return parse_gkg_file(data, md5(data), **kwargs)


def rows_total(result):
    return len(result.articles) + result.unparseable + sum(result.dropped.values())


# Field mapping


def test_full_row_maps_every_field():
    result = parse(gkg_zip(row(all_names="Nike,12;Phil Knight,80", organizations="nike inc")))
    assert result.failure is None
    [article] = result.articles
    url = "https://www.example.com/news/nike-story"
    assert article.article_id == hashlib.md5(url.encode()).hexdigest()
    assert article.url == url
    assert article.title == "Nike cuts jobs at its Oregon headquarters"
    assert article.published_at == datetime(2026, 12, 14, 15, 15, 0)
    assert article.source_name == "example.com"
    assert article.source_url == "https://example.com"
    assert article.image_url == "https://www.example.com/img.jpg"
    assert article.language == "en"
    assert article.country == []
    assert article.description is None and article.content is None
    assert article.brands_mentioned == ["Nike"]
    assert article.raw_response == {
        "source": GKG_SOURCE,
        "gkg_record_id": "20261214151500-42",
        "gkg_date": "20261214151500",
        "matched_by": {"title": ["Nike"], "organizations": ["Nike"], "all_names": ["Nike"]},
    }


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Nike &amp; Adidas settle", "Nike & Adidas settle"),
        ("Nike&#39;s new plant", "Nike's new plant"),
        ("Nike &quot;Move to Zero&quot; report", 'Nike "Move to Zero" report'),
        ("  Nike   opens a store  ", "Nike opens a store"),
    ],
)
def test_title_is_unescaped_and_whitespace_collapsed(raw, expected):
    [article] = parse(gkg_zip(row(title=raw))).articles
    assert article.title == expected


def test_unparseable_date_is_none():
    [article] = parse(gkg_zip(row(date="not-a-date"))).articles
    assert article.published_at is None


@pytest.mark.parametrize("image", ["", "not a url", "ftp://example.com/a.jpg", "https://x.com/" + "a" * MAX_URL_CHARS])
def test_unstorable_image_is_none(image):
    [article] = parse(gkg_zip(row(image=image))).articles
    assert article.image_url is None


@pytest.mark.parametrize("source", ["", "a" * 256, "exa mple.com", "example\x00.com"])
def test_unstorable_source_name_is_none(source):
    [article] = parse(gkg_zip(row(source=source))).articles
    assert article.source_name is None and article.source_url is None


def test_brands_in_brand_list_order_without_repeats():
    result = parse(gkg_zip(row(title="Adidas and Nike race", all_names="Nike,1;Puma,9")))
    assert result.articles[0].brands_mentioned == ["Nike", "Adidas", "Puma"]


# Dropped and counted


def test_non_web_no_title_and_no_brand_rows_are_dropped_and_counted():
    result = parse(
        gkg_zip(
            row(collection="2"),
            row(collection="2"),
            row(title=None),
            row(title="   "),
            row(extras="<PAGE_PRECISEPUBTIMESTAMP>1</PAGE_PRECISEPUBTIMESTAMP>"),
            row(title="Local council approves budget"),
            row(),
        )
    )
    assert result.failure is None
    assert len(result.articles) == 1
    assert result.dropped == {"non_web": 2, "no_title": 3, "no_brand": 1}
    assert rows_total(result) == 7


def test_a_file_with_no_brand_match_is_an_empty_success():
    result = parse(gkg_zip(row(title="Weather report"), row(collection="2")))
    assert result.failure is None
    assert result.articles == []
    assert result.dropped == {"no_brand": 1, "non_web": 1}


def test_empty_lines_and_crlf_are_not_rows():
    data = gkg_zip(row() + "\r", "", row(url="https://example.com/b") + "\r")
    result = parse(data)
    assert len(result.articles) == 2
    assert result.articles[0].raw_response["gkg_date"] == "20261214151500"
    assert rows_total(result) == 2


# Matchers and matched_by (#398)


@pytest.mark.parametrize(
    "title, organizations, all_names, expected",
    [
        ("Nike story", "", "", {"title": ["Nike"], "organizations": [], "all_names": []}),
        ("Shoe story", "adidas ag", "", {"title": [], "organizations": ["Adidas"], "all_names": []}),
        ("Shoe story", "", "Puma,40", {"title": [], "organizations": [], "all_names": ["Puma"]}),
        (
            "Nike story",
            "nike inc;adidas ag",
            "Adidas,3",
            {"title": ["Nike"], "organizations": ["Nike", "Adidas"], "all_names": ["Adidas"]},
        ),
    ],
)
def test_matched_by_records_each_matcher(title, organizations, all_names, expected):
    [article] = parse(gkg_zip(row(title=title, organizations=organizations, all_names=all_names))).articles
    assert article.raw_response["matched_by"] == expected


def test_all_names_offsets_are_stripped_and_names_with_commas_kept():
    names = "Under Armour, Inc.,120;Brooks Running,7"
    [article] = parse(gkg_zip(row(title="Shoe story", all_names=names))).articles
    assert article.raw_response["matched_by"]["all_names"] == ["Under Armour", "Brooks Running"]


def test_a_brand_spanning_two_names_is_not_matched():
    # "Under" ends one name and "Armour" starts the next: no single name names the brand
    result = parse(gkg_zip(row(title="Shoe story", organizations="over and under;armour plating")))
    assert result.articles == []
    assert result.dropped == {"no_brand": 1}


def test_an_offset_is_not_read_as_part_of_a_name():
    # "361,..." would make "361 Degrees" span the offset if offsets were kept
    result = parse(gkg_zip(row(title="Shoe story", all_names="Degrees North,361;Nothing,5")))
    assert result.dropped == {"no_brand": 1}


@pytest.mark.parametrize(
    "title",
    [
        "Brake lining recall announced",  # Li-Ning (#397)
        "Data stored on cloud servers",  # On Running (#397)
        "Columbia County approves budget",  # bare Columbia (#389)
        "Garth Brooks adds tour dates",  # bare Brooks (#389)
    ],
)
def test_collection_false_positives_do_not_match(title):
    result = parse(gkg_zip(row(title=title, organizations=title.lower(), all_names=f"{title},1")))
    assert result.articles == []
    assert result.dropped == {"no_brand": 1}


@pytest.mark.parametrize(
    "title, brand",
    [
        ("Columbia Sportswear raises guidance", "Columbia Sportswear"),
        ("Brooks Running opens a factory", "Brooks Running"),
        ("Li-Ning sales rise", "Li-Ning"),
        ("On Running shares jump", "On Running"),
        ("Altra unveils a trail shoe", "Altra Running"),
    ],
)
def test_collection_brand_forms_match(title, brand):
    [article] = parse(gkg_zip(row(title=title))).articles
    assert article.brands_mentioned == [brand]


def test_lowercase_organizations_entry_does_not_name_on_running_but_all_names_does():
    lower = parse(gkg_zip(row(title="Shoe story", organizations="on running")))
    assert lower.articles == []
    [article] = parse(gkg_zip(row(title="Shoe story", organizations="on running", all_names="On Running,4"))).articles
    assert article.raw_response["matched_by"] == {"title": [], "organizations": [], "all_names": ["On Running"]}


# Malformed rows


@pytest.mark.parametrize(
    "line",
    [
        "\t".join([""] * (FIELD_COUNT - 1)),
        row() + "\textra",
        "just some text",
        row(url=""),
        row(url="example.com/no-scheme"),
        row(url="javascript:alert(1)"),
        row(url="https:///no-host"),
        row(url="https://example.com/a b"),
        row(url="https://example.com/\x00"),
        row(url="https://example.com/" + "a" * MAX_URL_CHARS),
        row(title="Nike\x00 story"),
        row(title="Nike \x9d story"),
        row(title="Nike " + "a" * MAX_TITLE_BYTES),
    ],
)
def test_malformed_row_is_counted_and_the_rest_kept(line):
    result = parse(gkg_zip(line, row(url="https://example.com/good")))
    assert result.failure is None
    assert result.unparseable == 1
    assert [a.url for a in result.articles] == ["https://example.com/good"]
    assert rows_total(result) == 2


def test_every_row_malformed_is_a_parse_failure():
    result = parse(gkg_zip("bad", row(url="nope")))
    assert result.failure == FetchFailure.PARSE
    assert result.unparseable == 2
    assert result.articles == []


def test_a_row_whose_mapping_raises_is_counted(monkeypatch):
    import src.data_collection.gkg_parser as gkg_parser

    def boom(text, brands):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(gkg_parser, "collection_brands_in_text", boom)
    result = parse(gkg_zip(row(), row(url="https://example.com/b")))
    assert result.failure == FetchFailure.PARSE
    assert result.unparseable == 2


# Whole-file refusals


def test_md5_mismatch_is_a_checksum_failure():
    data = gkg_zip(row())
    result = parse_gkg_file(data, "0" * 32)
    assert result.failure == FetchFailure.CHECKSUM
    assert result.articles == []


def test_md5_is_compared_ignoring_case_and_surrounding_space():
    data = gkg_zip(row())
    assert parse_gkg_file(data, f" {md5(data).upper()}\n").failure is None


def test_two_members_are_refused():
    result = parse(gkg_zip(row(), extra_members=["20261214153000.gkg.csv"]))
    assert result.failure == FetchFailure.PARSE
    assert "2 members" in result.detail


def test_an_empty_zip_is_refused():
    buffer = io.BytesIO()
    zipfile.ZipFile(buffer, "w").close()
    result = parse(buffer.getvalue())
    assert result.failure == FetchFailure.PARSE


@pytest.mark.parametrize("member", ["20261214151500.export.CSV", "../20261214151500.gkg.csv", "gkg.csv", "20261214151500.gkg.csv.txt"])
def test_unexpected_member_name_is_refused(member):
    result = parse(gkg_zip(row(), member=member))
    assert result.failure == FetchFailure.PARSE
    assert "unexpected member name" in result.detail


def test_declared_size_over_the_cap_is_refused():
    data = gkg_zip(row())
    result = parse(data, max_uncompressed_bytes=10)
    assert result.failure == FetchFailure.PARSE
    assert "declares" in result.detail and "cap of 10" in result.detail


def test_a_member_whose_header_understates_its_size_is_refused():
    # Write a member, then rewrite its declared sizes in both headers to a lie under the cap
    content = (row() + "\n") * 50
    data = bytearray(gkg_zip(content.rstrip("\n")))
    real = len((content.rstrip("\n") + "\n").encode())
    lie = 100
    assert real > 1000
    for sig, offset in ((b"PK\x03\x04", 22), (b"PK\x01\x02", 24)):
        at = data.find(sig)
        assert int.from_bytes(data[at + offset : at + offset + 4], "little") == real
        data[at + offset : at + offset + 4] = lie.to_bytes(4, "little")
    result = parse(bytes(data), max_uncompressed_bytes=1000)
    assert result.failure == FetchFailure.PARSE
    assert "unreadable zip" in result.detail


def test_the_default_cap_comes_from_settings(monkeypatch):
    import src.data_collection.gkg_parser as gkg_parser

    monkeypatch.setattr(gkg_parser, "settings", type("S", (), {"gkg_max_uncompressed_bytes": 10})())
    result = parse(gkg_zip(row()))
    assert result.failure == FetchFailure.PARSE
    assert "cap of 10" in result.detail


@pytest.mark.parametrize("data", [b"", b"not a zip", b"PK\x03\x04" + b"\x00" * 40])
def test_bytes_that_are_not_a_zip_are_refused(data):
    result = parse(data)
    assert result.failure == FetchFailure.PARSE


def test_a_corrupt_member_is_refused():
    data = bytearray(gkg_zip(*(row(url=f"https://example.com/{i}") for i in range(20))))
    at = data.find(b"PK\x03\x04")
    name_len = int.from_bytes(data[at + 26 : at + 28], "little")
    start = at + 30 + name_len
    for i in range(start + 5, start + 25):
        data[i] ^= 0xFF
    result = parse(bytes(data))
    assert result.failure == FetchFailure.PARSE
    assert "unreadable zip" in result.detail


def test_random_bytes_never_raise():
    rng = random.Random(390)
    valid = gkg_zip(row(), row(url="https://example.com/b"))
    for _ in range(300):
        data = bytearray(valid)
        for _ in range(rng.randint(1, 8)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        result = parse(bytes(data))
        assert result.failure in (None, FetchFailure.PARSE)
    for _ in range(100):
        parse(bytes(rng.randrange(256) for _ in range(rng.randint(0, 200))))


# article_id


def test_article_id_matches_the_doc_client():
    url = "https://www.example.com/news/nike-story?id=7"
    assert article_id_for_url(url) == GDELTClient()._generate_article_id(url)


def test_article_id_is_the_md5_of_the_url():
    # Pinned literally so it survives the DOC client's deletion (#393)
    assert article_id_for_url("https://example.com/a") == "cd69b81ea00cc2798797293cbc92d643"
