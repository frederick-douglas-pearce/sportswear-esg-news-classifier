"""The digest draft's link and quote check (#313, D056): src/digest/claims.py."""

from src.digest.claims import (
    NOT_NAMING,
    OK,
    OTHER_ARTICLE,
    QUOTE_MIN_WORDS,
    SHORT,
    UNMATCHED,
    check_draft,
    excerpt_context,
    names_brand,
    normalize,
    render_context,
    render_report,
    strip_frontmatter_and_footer,
    units,
)

NIKE_URL = "https://example.com/nike-layoffs"
PUMA_URL = "https://example.com/anta-puma"
DUO_URL = "https://example.com/nike-adidas"
POSITIVE_URL = "https://example.com/older-positive"


def _article(article_id, url, brands):
    return {"id": article_id, "url": url, "title": "t", "source": "s", "brands": brands}


def _entry(*excerpts, sentiment="negative"):
    return {"excerpts": list(excerpts), "label_rows": 1, "sentiment": sentiment}


PACK = {
    "articles": [
        _article("n1", NIKE_URL, {"Nike": {"social": _entry(
            "Nike said it will cut 2% of its corporate workforce, about 1,000 jobs",
            "The sportswear company has also announced layoffs as part of its Pace strategy",
        )}}),
        _article("p1", PUMA_URL, {"Puma": {"governance": _entry(
            "completed the 1.51 billion euro ($1.69 billion) all-cash purchase of the stake",
            sentiment="neutral",
        )}}),
        _article("d1", DUO_URL, {
            "Nike": {"social": _entry("Adidas and Nike both signed the pledge on wages")},
            "Adidas": {"social": _entry("Adidas and Nike both signed the pledge on wages")},
        }),
    ],
    "positive_items": {"items": [{"article_id": "x", "brand": "Nike", "url": POSITIVE_URL}]},
}

FOOTER = (
    "---\n\n*Methods.* This issue covers articles. "
    "[Live feed](https://frederick-douglas-pearce.github.io/esg-news/) · "
    "[Source](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier)\n"
)


def _draft(body):
    return '---\ndigest_pack: "p.json"\n---\n\n' + body + "\n\n" + FOOTER


def _only(body):
    result = check_draft(_draft(body), PACK)
    assert len(result.quotes) == 1, result.quotes
    return result, result.quotes[0]


class TestNormalize:
    def test_case_quotes_dashes_space_and_edge_punctuation(self):
        assert normalize("  “Nike’s  plan” — ok. ") == normalize('"nike\'s plan" - ok')
        assert normalize("as part of its Pace strategy.") == "as part of its pace strategy"

    def test_names_brand_returns_the_matched_span(self):
        assert names_brand("Nike's plan", "Nike") == "Nike"
        assert names_brand("The sportswear company", "Nike") is None
        assert names_brand("ANTA Group pledged", "Anta") == "ANTA"


class TestStructure:
    def test_frontmatter_comments_and_footer_are_not_body(self):
        body = strip_frontmatter_and_footer(_draft("<!-- OWNER NOTE -->\n\nText."))
        assert "digest_pack" not in body and "OWNER" not in body and "Methods" not in body
        assert "Text." in body

    def test_footer_links_are_not_unknown(self):
        result = check_draft(_draft("No links here."), PACK)
        assert result.unknown_links == [] and result.clean

    def test_list_items_are_separate_units(self):
        assert len(units("Intro:\n- one\n- two\n\nNext para.")) == 4


class TestLinks:
    def test_a_link_outside_the_pack_is_a_finding(self):
        result = check_draft(_draft("[A](https://elsewhere.com/x) reported it."), PACK)
        assert result.unknown_links == ["https://elsewhere.com/x"]
        assert not result.clean

    def test_article_and_positive_item_links_are_known(self):
        result = check_draft(_draft(f"[A]({NIKE_URL}) and [B]({POSITIVE_URL})."), PACK)
        assert result.unknown_links == []


class TestQuotes:
    def test_a_quote_whose_excerpt_and_prose_name_the_brand_passes(self):
        result, quote = _only(f'[Reuters reported]({NIKE_URL}) that Nike "will cut 2% of its corporate workforce."')
        assert quote.status == OK and result.clean
        assert quote.matches[0].excerpt_names == "Nike"

    def test_an_excerpt_not_naming_the_brand_is_a_finding(self):
        result, quote = _only(
            f'[Reuters reported]({NIKE_URL}) that Nike "has also announced layoffs as part of its Pace strategy."'
        )
        assert quote.status == NOT_NAMING and not result.clean
        assert quote.matches[0].excerpt_names is None

    def test_the_prose_must_name_the_brand_too(self):
        _, quote = _only(f'[Reuters reported]({NIKE_URL}) that the company "will cut 2% of its corporate workforce."')
        assert quote.status == NOT_NAMING
        assert quote.matches[0].prose_names is None

    def test_curly_quotes_and_partial_excerpt_match(self):
        _, quote = _only(f"[Reuters]({NIKE_URL}): Nike “said it will cut 2%”.")
        assert quote.status == OK

    def test_ellipsis_segments_match_within_one_excerpt(self):
        _, quote = _only(f'[Reuters]({NIKE_URL}): Nike "said it will cut … about 1,000 jobs".')
        assert quote.status == OK

    def test_ellipsis_segments_from_two_excerpts_do_not_match(self):
        _, quote = _only(f'[Reuters]({NIKE_URL}): Nike "said it will cut ... as part of its Pace strategy".')
        assert quote.status == UNMATCHED

    def test_multi_brand_excerpt_passes_for_a_brand_it_names(self):
        _, quote = _only(f'[A]({DUO_URL}) reported that Adidas "and Nike both signed the pledge".')
        assert quote.status == OK
        assert {m.brand for m in quote.matches} == {"Nike", "Adidas"}

    def test_a_quote_found_only_in_an_unlinked_article_is_a_finding(self):
        _, quote = _only(f'[A]({NIKE_URL}) reported that Puma "completed the 1.51 billion euro".')
        assert quote.status == OTHER_ARTICLE and quote.is_finding

    def test_a_quote_in_a_paragraph_with_no_link_is_a_finding(self):
        _, quote = _only('Nike "will cut 2% of its corporate workforce."')
        assert quote.status == OTHER_ARTICLE

    def test_an_unmatched_long_quote_is_a_finding(self):
        _, quote = _only(f'[A]({NIKE_URL}) said Nike "plans to open four new stores in Ohio".')
        assert quote.status == UNMATCHED and quote.is_finding

    def test_an_unmatched_short_quote_is_listed_unchecked(self):
        _, quote = _only(f'[A]({NIKE_URL}) called it "a reset".')
        assert quote.words < QUOTE_MIN_WORDS
        assert quote.status == SHORT and not quote.is_finding

    def test_a_short_quote_that_matches_is_still_checked(self):
        _, quote = _only(f'[A]({NIKE_URL}) said Nike "announced layoffs".')
        assert quote.status == NOT_NAMING


class TestReport:
    def test_report_lists_findings_then_every_quote(self):
        result = check_draft(_draft(
            f'[A]({NIKE_URL}) said Nike "has also announced layoffs as part of its Pace strategy".\n\n'
            f'[B]({NIKE_URL}) said Nike "will cut 2% of its corporate workforce".'
        ), PACK)
        report = render_report(result)
        assert report.index("Findings: 0 unknown link(s), 1 quote finding(s)") < report.index("Every quote")
        assert "excerpt names brand: NO" in report and "excerpt names brand: Nike" in report


ARTICLE_TEXT = (
    "Intro about the season.\n\n"
    "The shoes were unveiled at the Nike Freestyle Gala in Portland. "
    "A total of $2.4 million was raised during the gala.\n\n"
    "Other news follows. Nike also said something later."
)


class TestExcerptContext:
    def test_locates_the_excerpt_and_the_nearest_brand_mention_in_its_paragraph(self):
        ctx = excerpt_context(ARTICLE_TEXT, "A total of $2.4 million was raised during the gala.", "Nike")
        assert ctx.found and "Freestyle Gala" in ctx.passage
        assert ctx.nearest == "Nike" and ctx.same_paragraph
        assert ctx.distance == ARTICLE_TEXT.index("A total") - (ARTICLE_TEXT.index("Nike") + 4)

    def test_a_mention_inside_the_excerpt_is_distance_0(self):
        ctx = excerpt_context(ARTICLE_TEXT, "unveiled at the Nike Freestyle Gala", "Nike")
        assert ctx.distance == 0 and ctx.same_paragraph

    def test_a_mention_only_in_another_paragraph_is_reported_as_such(self):
        text = "Nike is named here.\n\nThe sportswear company announced layoffs."
        ctx = excerpt_context(text, "The sportswear company announced layoffs.", "Nike")
        assert ctx.nearest == "Nike" and not ctx.same_paragraph

    def test_a_mention_in_the_excerpts_paragraph_beats_a_closer_one_outside_it(self):
        ctx = excerpt_context(ARTICLE_TEXT, "A total of $2.4 million was raised during the gala.", "Nike")
        assert ctx.same_paragraph and ctx.distance == len(" Freestyle Gala in Portland. ")

    def test_the_nearest_of_several_mentions_wins(self):
        text = "Nike first. " + "x " * 200 + "The excerpt here. Then Nike again."
        ctx = excerpt_context(text, "The excerpt here.", "Nike")
        assert ctx.distance == len(" Then ")

    def test_quote_dash_and_spacing_differences_still_locate(self):
        text = "Nike said “it’s  a reset” – today."
        ctx = excerpt_context(text, "said \"it's a reset\" - today", "Nike")
        assert ctx.found and ctx.distance == 1

    def test_an_excerpt_not_in_the_text_is_not_found(self):
        ctx = excerpt_context(ARTICLE_TEXT, "Words that never appear anywhere here", "Nike")
        assert not ctx.found and ctx.nearest is None

    def test_text_that_never_names_the_brand(self):
        ctx = excerpt_context("The company did a thing.", "did a thing", "Nike")
        assert ctx.found and ctx.nearest is None and ctx.distance is None

    def test_render_states_where_the_brand_is(self):
        result, quote = _only(f'[A]({NIKE_URL}) said Nike "has also announced layoffs as part of its Pace strategy".')
        match = quote.matches[0]
        text = "Nike cut jobs.\n\nThe sportswear company has also announced layoffs as part of its Pace strategy."
        block = render_context(quote, match, excerpt_context(text, match.excerpt, "Nike"))
        assert "another paragraph" in block and "| The sportswear company" in block
        assert "not available" in render_context(quote, match, None)
        assert "not found" in render_context(quote, match, excerpt_context("nothing", match.excerpt, "Nike"))
