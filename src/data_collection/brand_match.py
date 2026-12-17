"""Whether a text names a tracked brand, in any form the scraper knows (#227, D044).

The scraper fails a scrape whose content names none of the article's brands, and
``scripts/triage_no_brand_content.py`` selects stored rows by the same test, so both use this
module. It imports no scraping library, so the triage and its tests load none. The test is
``brands_in_article_text``: a brand named only in a site's cookie notice does not count (#273,
D047), since a page whose text is only that notice carries nothing to label the brand from.
``brands_in_text`` matches the patterns over the whole text and is not the test.

A brand's patterns must match at least what collection-time extraction matched: the brand name
itself, case-insensitively, at word boundaries (``api_client._extract_brands``). Otherwise an
article's own brand string could fail the check. ``tests/test_brand_match.py`` checks this for every
brand in ``BRANDS``, with one exception (D073, amending D044): On Running counts only with "On"
written "On" or "ON". In any other casing ("on running", "on Running") it is an English
phrase, not a mention, so its patterns reject it although collection extracts it.

The bulk GDELT path (#390, D074) matches brands in GKG titles and extracted names with
``collection_brands_in_text``, which reads ``COLLECTION_PATTERNS``: ``BRAND_PATTERNS`` with the
bare "Columbia" and "Brooks" fallbacks left out, since in a title they also match places and
people ("Columbia County", "Garth Brooks", #389). Each collection pattern is one of the brand's ``BRAND_PATTERNS``, so the
scraped-text test is never narrower than what that path collected.
"""

import re

# A paragraph is a cookie notice when it says "cookie" and one of these phrases (any case), each a
# phrase in which a site states its own cookie use. They err narrow (D047): a news paragraph read as
# a notice is dropped, and its article with it when no other paragraph names the brand, while a
# missed notice costs one LLM call. reebok.com store pages are stored with such a notice as their
# text, and it names the brand (#273).
CONSENT_NOTICE_MARKERS = (
    "we use cookies",
    "this website uses cookies",
    "this site uses cookies",
    "accept all cookies",
)

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")

# Hyphen forms a source may use where the brand name has an ASCII hyphen.
_HYPHEN = "[-‐‑–]"

# Canonical brand name -> regex patterns, matched case-insensitively. A brand not listed matches
# its own name at word boundaries. A pattern that needs a case-sensitive part scopes it inside the
# pattern with ``(?-i:...)``, so each pattern means the same alone or joined into one alternation.
BRAND_PATTERNS: dict[str, list[str]] = {
    "Nike": [r"\bNike\b"],
    "Adidas": [r"\bAdidas\b"],
    "Puma": [r"\bPuma\b"],
    "Under Armour": [r"\bUnder\s+Armour\b", r"\bUnderArmour\b"],
    "Lululemon": [r"\bLululemon\b"],
    "Patagonia": [r"\bPatagonia\b"],
    "Columbia Sportswear": [r"\bColumbia\s+Sportswear\b", r"\bColumbia\b"],
    "New Balance": [r"\bNew\s+Balance\b"],
    "ASICS": [r"\bASICS\b"],
    "Reebok": [r"\bReebok\b"],
    "Skechers": [r"\bSkechers\b"],
    "Fila": [r"\bFila\b"],
    "The North Face": [r"\bThe\s+North\s+Face\b", r"\bNorth\s+Face\b"],
    "Vans": [r"\bVans\b"],
    "Converse": [r"\bConverse\b"],
    "Salomon": [r"\bSalomon\b"],
    "Mammut": [r"\bMammut\b"],
    "Umbro": [r"\bUmbro\b"],
    "Anta": [r"\bAnta\s+Sports\b", r"\bAnta\b"],
    # A separator, or the run-together form in its own casing: "lining" is not the brand (#397).
    # The personal name "Li Ning" still matches.
    "Li-Ning": [rf"\bLi{_HYPHEN}Ning\b", r"\bLi\s+Ning\b", r"\b(?-i:LiNing)\b"],
    "Brooks Running": [r"\bBrooks\s+Running\b", r"\bBrooks\b"],
    "Decathlon": [r"\bDecathlon\b"],
    "Deckers": [r"\bDeckers\b"],
    "Yonex": [r"\bYonex\b"],
    "Mizuno": [r"\bMizuno\b"],
    "K-Swiss": [rf"\bK{_HYPHEN}Swiss\b"],
    "Altra Running": [r"\bAltra\s+Running\b", r"\bAltra\b"],
    "Hoka": [r"\bHoka\b"],
    "Saucony": [r"\bSaucony\b"],
    "Merrell": [r"\bMerrell\b"],
    "Timberland": [r"\bTimberland\b"],
    "Spyder": [r"\bSpyder\b"],
    # "On" in the brand's casing or all caps; the word after it in any case. Lowercase "on running",
    # "on cloud" and "on holding" are English phrases (#287, #397). Still matched, and accepted: a
    # sentence-initial, all-caps or title-case phrase ("On running days", "Doubles Down On Cloud").
    "On Running": [
        r"\b(?-i:On|ON)\s+Running\b",
        r"\b(?-i:On|ON)\s+Cloud\b",
        r"\b(?-i:On|ON)\s+Holding\b",
    ],
    "Allbirds": [r"\bAllbirds\b"],
    "Gymshark": [r"\bGymshark\b"],
    "Everlast": [r"\bEverlast\b"],
    # normalize_text keeps curly quotes, so a body may write the apostrophe either way
    "Arc'teryx": [r"\bArc['’]teryx\b", r"\bArcteryx\b"],
    "Jack Wolfskin": [r"\bJack\s+Wolfskin\b"],
    "Athleta": [r"\bAthleta\b"],
    "Vuori": [r"\bVuori\b"],
    "Cotopaxi": [r"\bCotopaxi\b"],
    "Prana": [r"\bPrana\b"],
    "Eddie Bauer": [r"\bEddie\s+Bauer\b"],
    "361 Degrees": [r"\b361\s*Degrees\b", r"\b361°"],
    "Xtep": [r"\bXtep\b"],
    "Peak Sport": [r"\bPeak\s+Sport\b"],
    "Mountain Hardwear": [r"\bMountain\s+Hardwear\b"],
    "Black Diamond": [r"\bBlack\s+Diamond\b"],
    "Outdoor Voices": [r"\bOutdoor\s+Voices\b"],
    "Diadora": [r"\bDiadora\b"],
}


# The bulk GDELT path's patterns (#390, D074): each brand's BRAND_PATTERNS, except that Columbia
# Sportswear and Brooks Running count only by their full names. Every entry is one of the brand's
# BRAND_PATTERNS (tests/test_brand_match.py), so collection is never wider than the scraped-text test.
_COLLECTION_FULL_NAME_ONLY: dict[str, list[str]] = {
    "Columbia Sportswear": [r"\bColumbia\s+Sportswear\b"],
    "Brooks Running": [r"\bBrooks\s+Running\b"],
}
COLLECTION_PATTERNS: dict[str, list[str]] = {**BRAND_PATTERNS, **_COLLECTION_FULL_NAME_ONLY}


def brands_in_text(text: str | None, brands: list[str]) -> list[str]:
    """The brands, of those given, that ``text`` names, in the order given.

    Pattern matching only, over the whole text. Whether scraped content names its brands is
    ``brands_in_article_text``, which leaves out a cookie notice (#273).
    """
    if not text:
        return []
    return [brand for brand in brands if brand_span(text, brand) is not None]


def brand_span(text: str | None, brand: str) -> str | None:
    """The first span of ``text`` that names ``brand`` by its patterns, or None (``brands_in_text``'s
    test for one brand, returning what matched so a reader can see a lenient match)."""
    return _span(text, brand, BRAND_PATTERNS)


def collection_brands_in_text(text: str | None, brands: list[str]) -> list[str]:
    """The brands, of those given, that ``text`` names by ``COLLECTION_PATTERNS``, in the order
    given: the bulk GDELT path's brand test for a title or an extracted name (#390, D074)."""
    if not text:
        return []
    return [brand for brand in brands if _span(text, brand, COLLECTION_PATTERNS) is not None]


def _span(text: str | None, brand: str, table: dict[str, list[str]]) -> str | None:
    """The first span of ``text`` that one of ``brand``'s patterns in ``table`` matches, or None.
    A brand ``table`` does not list matches its own name at word boundaries."""
    if not text:
        return None
    for pattern in table.get(brand, [rf"\b{re.escape(brand)}\b"]):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def brand_mentions(text: str | None, brand: str) -> list[tuple[int, int]]:
    """Every (start, end) in ``text`` where one of ``brand``'s patterns matches, in text order."""
    if not text:
        return []
    spans = {
        (m.start(), m.end())
        for pattern in BRAND_PATTERNS.get(brand, [rf"\b{re.escape(brand)}\b"])
        for m in re.finditer(pattern, text, re.IGNORECASE)
    }
    return sorted(spans)


def is_consent_notice_paragraph(paragraph: str) -> bool:
    """Whether ``paragraph`` is part of a site's cookie notice: it contains "cookie" and one of
    ``CONSENT_NOTICE_MARKERS``, both matched as substrings ignoring case."""
    lowered = paragraph.lower()
    return "cookie" in lowered and any(marker in lowered for marker in CONSENT_NOTICE_MARKERS)


def without_consent_notice(text: str | None) -> str:
    """``text`` without its cookie-notice paragraphs (``is_consent_notice_paragraph``).

    Paragraphs are split on blank lines (a line break, optional whitespace, a line break). Text
    with no blank line is one paragraph, kept or dropped whole, so an article run together with a
    notice in one block is dropped only if the block says "cookie" and a marker.
    """
    if not text:
        return ""
    return "\n\n".join(
        p for p in _PARAGRAPH_BREAK.split(text) if not is_consent_notice_paragraph(p)
    )


def brands_in_article_text(text: str | None, brands: list[str]) -> list[str]:
    """The brands, of those given, that scraped ``text`` names outside its cookie notice, in the
    order given: the scraper's brand test and the triage's (#227, #273)."""
    return brands_in_text(without_consent_notice(text), brands)
