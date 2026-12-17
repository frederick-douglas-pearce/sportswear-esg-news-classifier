"""The scraper's brand test, which now fails a scrape (#227, D044), and leaves out a cookie notice
(#273, D047)."""

import re

import pytest

from src.data_collection.api_client import NewsDataClient
from src.data_collection.brand_match import (
    BRAND_PATTERNS,
    COLLECTION_PATTERNS,
    CONSENT_NOTICE_MARKERS,
    brand_mentions,
    brand_span,
    brands_in_article_text,
    brands_in_text,
    collection_brands_in_text,
    is_consent_notice_paragraph,
    without_consent_notice,
)
from src.data_collection.config import BRANDS
from src.data_collection.gdelt_client import GDELTClient

# The collection-time extractors read no client state; called unbound so no API key is needed
EXTRACTORS = [
    pytest.param(lambda text: NewsDataClient._extract_brands(None, text), id="newsdata"),
    pytest.param(lambda text: GDELTClient._extract_brands(None, text), id="gdelt"),
]


# Brands whose first word counts only in the brand's casing or all caps (D073, amending D044): with
# that word in any other casing the name is an English phrase, not a mention, and the patterns
# reject it, although the collection extractors, which lowercase the text, extract it. For these
# brands the agreement tests below check every sample form except the lowercase one.
FIRST_WORD_CASED = {
    "On Running": '"on running" is a phrase ("82 per cent spent on running the Government", #287)',
}


def _agreement_texts(brand):
    """The texts the agreement tests check a brand on: its name as written, all caps and possessive,
    and lowercase unless the brand is in FIRST_WORD_CASED."""
    texts = [f"Report: {brand} said", f"REPORT: {brand.upper()} SAID", f"{brand}'s results"]
    if brand not in FIRST_WORD_CASED:
        texts.append(f"report: {brand.lower()} said")
    return texts


@pytest.mark.parametrize("brand", BRANDS)
def test_agreement_texts_exempt_only_the_lowercase_name_of_listed_brands(brand):
    """The exemption's scope: every brand is checked as written, all caps and possessive, and every
    brand not in FIRST_WORD_CASED is also checked lowercase."""
    texts = _agreement_texts(brand)
    assert f"Report: {brand} said" in texts
    assert f"REPORT: {brand.upper()} SAID" in texts
    assert f"{brand}'s results" in texts
    assert (f"report: {brand.lower()} said" in texts) == (brand not in FIRST_WORD_CASED)


# The scraper's test and the pattern matcher must both be at least as wide as collection on text
# with no cookie notice
BRAND_TESTS = [
    pytest.param(brands_in_text, id="brands_in_text"),
    pytest.param(brands_in_article_text, id="brands_in_article_text"),
]


@pytest.mark.parametrize("brand_test", BRAND_TESTS)
@pytest.mark.parametrize("extract", EXTRACTORS)
@pytest.mark.parametrize("brand", BRANDS)
def test_matches_whatever_collection_extracted(extract, brand, brand_test):
    """Differential: every brand a collection extractor finds in a text, the brand test under test
    finds in the same text. The gate skips an article whose content names none of its extracted
    brands, so a narrower test would skip an article that names its own brand. The texts are
    _agreement_texts'."""
    for text in _agreement_texts(brand):
        extracted = extract(text)
        assert brand in extracted
        assert set(extracted) <= set(brand_test(text, BRANDS))


@pytest.mark.parametrize("brand_test", BRAND_TESTS)
@pytest.mark.parametrize("brand", BRANDS)
def test_never_narrower_than_collection_extraction(brand, brand_test):
    """Collection extracts a brand by its name, case-insensitively, at word boundaries
    (api_client._extract_brands). Text containing that string must pass, or the gate would skip
    an article that names its own brand. The texts are _agreement_texts'."""
    for text in _agreement_texts(brand):
        assert brand_test(text, [brand]) == [brand]


@pytest.mark.parametrize("brand", sorted(FIRST_WORD_CASED))
def test_listed_brands_are_tracked_and_reject_their_first_word_in_other_casings(brand):
    """The exemption list stays current: each entry is a tracked brand, and with its first word
    lowercased or mixed case the patterns reject it. An entry whose patterns come to accept those
    forms again fails here, so it is taken off the list rather than left exempting nothing."""
    assert brand in BRANDS
    first, rest = brand.split(" ", 1)
    for word in (first.lower(), first[0].lower() + first[1:].upper()):
        assert brands_in_text(f"report: {word} {rest} said", [brand]) == []
        assert brands_in_text(f"report: {word} {rest.lower()} said", [brand]) == []


@pytest.mark.parametrize("extract", EXTRACTORS)
@pytest.mark.parametrize("brand", sorted(FIRST_WORD_CASED))
def test_collection_still_extracts_what_the_listed_brands_reject(extract, brand):
    """The deliberate split D073 records: the extractors, unchanged, still extract the lowercase
    name, and the brand test rejects it."""
    text = f"report: {brand.lower()} said"
    assert brand in extract(text)
    assert brands_in_article_text(text, [brand]) == []


# The bulk GDELT path's matcher (#390, D074). Not in EXTRACTORS: those extract lowercase
# "on running", which COLLECTION_PATTERNS reject as BRAND_PATTERNS do (D073).
@pytest.mark.parametrize("brand", BRANDS)
def test_collection_patterns_are_each_one_of_the_brands_patterns(brand):
    """Strict is a subset of lenient by construction: every collection pattern is one of the
    brand's BRAND_PATTERNS, so the scraped-text test never rejects what the bulk path collected."""
    assert set(COLLECTION_PATTERNS[brand]) <= set(BRAND_PATTERNS[brand])
    assert COLLECTION_PATTERNS[brand]


def test_collection_patterns_narrow_only_columbia_and_brooks():
    narrowed = {brand for brand in BRANDS if COLLECTION_PATTERNS[brand] != BRAND_PATTERNS[brand]}
    assert narrowed == {"Columbia Sportswear", "Brooks Running"}


@pytest.mark.parametrize("brand_test", BRAND_TESTS)
@pytest.mark.parametrize("brand", BRANDS)
def test_matches_whatever_the_bulk_path_collected(brand, brand_test):
    """Differential: every brand the bulk path's matcher finds in a text, the scraped-text test
    finds in the same text."""
    for text in _agreement_texts(brand):
        collected = collection_brands_in_text(text, BRANDS)
        assert brand in collected
        assert set(collected) <= set(brand_test(text, BRANDS))


@pytest.mark.parametrize(
    "text, brand",
    [
        ("Columbia County approves budget", "Columbia Sportswear"),
        ("Columbia University study", "Columbia Sportswear"),
        ("Garth Brooks adds tour dates", "Brooks Running"),
        ("Brake lining recall", "Li-Ning"),
        ("Data stored on cloud servers", "On Running"),
    ],
)
def test_collection_rejects_what_brand_patterns_reject_and_bare_columbia_and_brooks(text, brand):
    assert collection_brands_in_text(text, [brand]) == []


@pytest.mark.parametrize(
    "text, brand",
    [
        ("Columbia County approves budget", "Columbia Sportswear"),
        ("Garth Brooks adds tour dates", "Brooks Running"),
    ],
)
def test_scraped_text_test_keeps_bare_columbia_and_brooks(text, brand):
    assert brands_in_text(text, [brand]) == [brand]


@pytest.mark.parametrize(
    "text, brand",
    [
        ("Columbia Sportswear raises guidance", "Columbia Sportswear"),
        ("COLUMBIA  SPORTSWEAR cuts jobs", "Columbia Sportswear"),
        ("Brooks Running opens a plant", "Brooks Running"),
        ("Altra unveils a trail shoe", "Altra Running"),
        ("Arc’teryx store opens", "Arc'teryx"),
    ],
)
def test_collection_brand_forms_match(text, brand):
    assert collection_brands_in_text(text, [brand]) == [brand]


def test_collection_brands_in_given_order_and_empty_text():
    assert collection_brands_in_text("Puma and Nike", ["Nike", "Puma"]) == ["Nike", "Puma"]
    assert collection_brands_in_text("", BRANDS) == []
    assert collection_brands_in_text(None, BRANDS) == []


def test_every_tracked_brand_has_patterns():
    assert set(BRANDS) <= set(BRAND_PATTERNS)


@pytest.mark.parametrize(
    "text, brand",
    [
        ("A new Arc’teryx jacket", "Arc'teryx"),
        ("A new Arcteryx jacket", "Arc'teryx"),
        ("Li–Ning reported results", "Li-Ning"),
        ("Li Ning reported results", "Li-Ning"),
        ("K‑Swiss sneakers", "K-Swiss"),
        ("On Holding AG raised guidance", "On Running"),
        ("The On Cloud 6 review", "On Running"),
        ("Brooks released a shoe", "Brooks Running"),
        ("The North Face store", "The North Face"),
        ("Columbia reported earnings", "Columbia Sportswear"),
        ("Anta and 361° results", "361 Degrees"),
    ],
)
def test_known_forms(text, brand):
    assert brands_in_text(text, [brand]) == [brand]


@pytest.mark.parametrize(
    "text, brand",
    [
        ("The punishing workout was tough.", "Puma"),
        ("She will keep going until 2028.", "On Running"),
        ("A Santa parade downtown.", "Anta"),
        ("Basic income rose.", "ASICS"),
    ],
)
def test_no_match(text, brand):
    assert brands_in_text(text, [brand]) == []


# #397: Li-Ning needs a separator, or the run-together form in its own casing; On Running's "On"
# keeps its casing (or all caps) while the word after it takes any case. The cases pin both halves:
# a pattern case-sensitive throughout would reject "On CLOUD", and one ignoring case throughout would
# accept "oN Cloud" and "on Running Iron Ranch".
BRAND_FORMS = [
    ("Li Ning reported results", "Li-Ning"),
    ("Li-Ning reported results", "Li-Ning"),
    ("LI-NING reported results", "Li-Ning"),
    ("li-ning sneakers", "Li-Ning"),
    ("LI NING results", "Li-Ning"),
    ("Li\u00a0Ning results", "Li-Ning"),
    ("Li  Ning results", "Li-Ning"),
    ("LiNing badminton rackets", "Li-Ning"),
    ("On Cloud 6 review", "On Running"),
    ("On cloud 6 review", "On Running"),
    ("On Running raised guidance", "On Running"),
    ("On Holding AG results", "On Running"),
    ("On running shoes sale: Cloudrunner 2", "On Running"),
    ("ON RUNNING RAISES GUIDANCE", "On Running"),
    ("On CLOUD 6", "On Running"),
    ("On HOLDING results", "On Running"),
    ("On holding AG results", "On Running"),
]

ORDINARY_ENGLISH = [
    ("Candidates already lining up for Houston mayor race", "Li-Ning"),
    ("Lining up for tickets", "Li-Ning"),
    ("The crew is relining the pipe", "Li-Ning"),
    ("LINING UP FOR THE PARADE", "Li-Ning"),
    ("A liNing typo", "Li-Ning"),
    ("Kazakhstan and AWS to strengthen cooperation on cloud infrastructure", "On Running"),
    ("He will pass on running for president", "On Running"),
    ("A vote on holding rates", "On Running"),
    ("Mining on Running Iron Ranch", "On Running"),
    ("Focus on Running the Ball", "On Running"),
    ("oN Cloud nine", "On Running"),
]


@pytest.mark.parametrize("text, brand", BRAND_FORMS)
def test_brand_forms_match(text, brand):
    assert brands_in_text(text, [brand]) == [brand]


@pytest.mark.parametrize("text, brand", ORDINARY_ENGLISH)
def test_ordinary_english_does_not_match(text, brand):
    assert brands_in_text(text, [brand]) == []


@pytest.mark.parametrize("text, brand", BRAND_FORMS + ORDINARY_ENGLISH)
def test_span_and_mentions_agree(text, brand):
    """brand_span and brand_mentions read the same patterns, so they agree on every case."""
    span = brand_span(text, brand)
    mentions = brand_mentions(text, brand)
    assert (span is None) == (mentions == [])
    if span is not None:
        assert span in {text[a:b] for a, b in mentions}


@pytest.mark.parametrize("text, brand", BRAND_FORMS + ORDINARY_ENGLISH)
def test_patterns_mean_the_same_joined(text, brand):
    """Each pattern scopes its own case-sensitive part, so a brand's patterns joined into one
    alternation under re.IGNORECASE decide as brand_span does (a title matcher may join them, #390)."""
    joined = re.search("|".join(BRAND_PATTERNS[brand]), text, re.IGNORECASE)
    assert (joined is not None) == (brand_span(text, brand) is not None)


def test_accepted_residual_sentence_initial_on():
    """Accepted residual (D073): a sentence-initial or title-case "On Running/Cloud/Holding" still
    matches. A change here is a decision, not a fix."""
    assert brands_in_text("On running days I rest.", ["On Running"]) == ["On Running"]
    assert brands_in_text("Amazon Doubles Down On Cloud", ["On Running"]) == ["On Running"]


def test_returns_found_brands_in_given_order():
    assert brands_in_text("Adidas and Nike", ["Nike", "Puma", "Adidas"]) == ["Nike", "Adidas"]


def test_untracked_brand_matches_its_own_name():
    assert brands_in_text("Acme Sports grew", ["Acme Sports"]) == ["Acme Sports"]
    assert brands_in_text("Acme grew", ["Acme Sports"]) == []


@pytest.mark.parametrize("text", [None, ""])
def test_empty_text(text):
    assert brands_in_text(text, ["Nike"]) == []


# reebok.com's cookie notice, transcribed for #273 from a stored reebok.com row (eadb57c8)
REEBOK_NOTICE = (
    "Your Privacy Choices\n\nOn this website, we use cookies and similar tracking technologies, and "
    "allow our advertising partners to use such technologies, so we can, among other things, show "
    "you ads promoting Reebok on other sites and services. These activities may be considered "
    "\u201csales,\u201d \u201csharing,\u201d or \u201ctargeted advertising\u201d under certain "
    "privacy laws.\n\nTo opt out, slide the toggle below to \u201coff\u201d and then click "
    "\u201cConfirm My Choices.\u201d Note that you will need to renew this opt-out choice if you "
    "visit our website from another device or browser or if you clear your cookies. You can also "
    "opt out by visiting our website with a legally-recognized opt-out preference signal, such as "
    "the Global Privacy Control."
)
ARTICLE = "Reebok opened a new store in Boston on Monday."


def test_brand_named_only_in_a_cookie_notice_does_not_count():
    assert brands_in_text(REEBOK_NOTICE, ["Reebok"]) == ["Reebok"]
    assert brands_in_article_text(REEBOK_NOTICE, ["Reebok"]) == []


@pytest.mark.parametrize(
    "text",
    [
        ARTICLE + "\n\n" + REEBOK_NOTICE,
        REEBOK_NOTICE + "\n\n" + ARTICLE,
        REEBOK_NOTICE + "\n \n" + ARTICLE,  # a blank line holding whitespace
    ],
)
def test_article_beside_a_notice_keeps_its_brand(text):
    assert brands_in_article_text(text, ["Reebok"]) == ["Reebok"]


def test_a_blank_line_holding_whitespace_separates_paragraphs():
    """The notice paragraph right before the whitespace line is dropped alone; split only on a bare
    blank line, it would run into the article and take the article with it."""
    notice = "We use cookies to show you ads for Reebok."
    assert brands_in_article_text(notice + "\n \n" + ARTICLE, ["Reebok"]) == ["Reebok"]
    assert brands_in_article_text(notice + "\n\t\n" + ARTICLE, ["Reebok"]) == ["Reebok"]


def test_text_with_no_blank_line_is_one_paragraph():
    """An article run together with a notice in one block is one paragraph, dropped whole."""
    block = ARTICLE + " We use cookies on this website."
    assert not is_consent_notice_paragraph(ARTICLE)
    assert is_consent_notice_paragraph(block)
    assert brands_in_article_text(block, ["Reebok"]) == []
    assert brands_in_article_text(ARTICLE + "\n" + "We use cookies on this website.", ["Reebok"]) == []


@pytest.mark.parametrize("marker", CONSENT_NOTICE_MARKERS)
def test_every_marker_makes_a_notice(marker):
    paragraph = f"{marker.capitalize()} to show you ads for Reebok."
    assert is_consent_notice_paragraph(paragraph)
    assert is_consent_notice_paragraph(paragraph.upper())
    assert brands_in_article_text(paragraph, ["Reebok"]) == []


@pytest.mark.parametrize(
    "paragraph",
    [
        "On this website we use Cookies.",
        "THIS SITE USES COOKIES.",
        "This website uses cookies to give you the best experience on Reebok.com.",
        "By clicking Accept All Cookies you agree to the storing of cookies on your device.",
    ],
)
def test_notice_paragraphs(paragraph):
    """Notice wordings written out, so a marker taken off the list fails here (the parametrized
    test above reads the list, so it cannot notice a marker missing from it)."""
    assert is_consent_notice_paragraph(paragraph)


@pytest.mark.parametrize(
    "paragraph, brand",
    [
        # news about cookies (ESG Digital), which a notice test must not take for a notice
        ("Nike was fined after regulators found tracking cookies were set without consent.", "Nike"),
        ("Lululemon faces a lawsuit claiming its website shared shoppers' data via cookies; the "
         "complaint says users who tried to opt out were still tracked.", "Lululemon"),
        ("The suit says Adidas changed its cookie policy and ignored users' cookie settings on "
         "our website, the plaintiffs' lawyers said.", "Adidas"),
        # a colorway named for cookies, in a post that speaks as the site does
        ("The Nike Dunk Low 'Cookies and Cream' drops Friday for $115; we use affiliate links, so "
         "this site may earn a commission.", "Nike"),
        # phrases a notice uses, without the site stating its cookie use
        ("Our site relies on cookie-based ad targeting, Puma said.", "Puma"),
        ("Click Accept All to allow cookies, Puma's banner says.", "Puma"),
        ("Manage your Cookie Settings on the Puma app.", "Puma"),
        # the site's voice, no cookie
        ("On this website you can opt out of marketing emails from Nike.", "Nike"),
    ],
)
def test_paragraphs_that_are_not_a_notice(paragraph, brand):
    assert not is_consent_notice_paragraph(paragraph)
    assert without_consent_notice(paragraph) == paragraph
    assert brands_in_article_text(paragraph + "\n\nSizes run true.", [brand]) == [brand]


def test_a_heading_alone_is_not_a_notice():
    assert not is_consent_notice_paragraph("Your Privacy Choices")


def test_a_two_brand_notice_counts_for_neither():
    notice = "On this website we use cookies to show you ads for Vans and Converse."
    assert brands_in_text(notice, ["Vans", "Converse"]) == ["Vans", "Converse"]
    assert brands_in_article_text(notice, ["Vans", "Converse"]) == []
    assert brands_in_article_text(notice + "\n\nVans sales rose.", ["Vans", "Converse"]) == ["Vans"]


@pytest.mark.parametrize("text", [None, ""])
def test_article_text_of_empty_text(text):
    assert without_consent_notice(text) == ""
    assert brands_in_article_text(text, ["Reebok"]) == []
