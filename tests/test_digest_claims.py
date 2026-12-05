"""The digest draft's link and quote check (#313, D056): src/digest/claims.py."""

from src.digest.claims import (
    NOT_NAMING,
    OK,
    OTHER_ARTICLE,
    QUOTE_MIN_WORDS,
    SHORT,
    UNMATCHED,
    segments_match,
    tokens,
    check_draft,
    excerpt_context,
    jekyll_syntax,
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


FIGURES_URL = "https://example.com/nike-figures"

PACK = {
    "articles": [
        _article("f1", FIGURES_URL, {"Nike": {"social": _entry(
            'Nike expects about $2.5 billion in savings and 12,000 job cuts, its "Pace" plan says.',
        )}}),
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


def _unparsed(body):
    result = check_draft(_draft(body), PACK)
    assert not result.clean
    return result.unparsed


class TestFailsClosed:
    """Anything quote-like or link-like the extraction does not account for is a finding (D056 §5)."""

    NAMING = 'Nike [said]({url}) it "will cut 2% of its corporate workforce."'

    def test_the_baseline_paragraph_is_clean(self):
        assert check_draft(_draft(self.NAMING.format(url=NIKE_URL)), PACK).clean

    def test_a_stray_straight_quote_is_a_finding_not_a_shifted_pairing(self):
        body = f'Nike [said]({NIKE_URL}) on a 27" screen and "has also announced layoffs as part of its Pace strategy" today.'
        result = check_draft(_draft(body), PACK)
        assert len(result.unparsed) == 1 and "straight double quote" in result.unparsed[0].reason
        assert result.quotes == []

    def test_a_quote_wrapped_across_lines_is_checked(self):
        body = f'Nike [said]({NIKE_URL}) "has also announced layoffs\nas part of its Pace strategy" today.'
        result = check_draft(_draft(body), PACK)
        assert [q.status for q in result.quotes] == [NOT_NAMING]

    def test_an_unclosed_curly_quote_is_a_finding(self):
        assert _unparsed(f"Nike [said]({NIKE_URL}) “has also announced layoffs today.")

    def test_a_curly_single_quoted_span_is_a_finding(self):
        assert _unparsed(f"Nike [said]({NIKE_URL}) ‘has also announced layoffs’ today.")

    def test_a_curly_apostrophe_is_not(self):
        assert check_draft(_draft(f"Nike’s [report]({NIKE_URL}) said so."), PACK).clean

    def test_a_blockquote_line_is_a_finding(self):
        items = _unparsed(f"[Reuters]({NIKE_URL}) reported:\n\n> has also announced layoffs as part of its Pace strategy")
        assert items[0].text.startswith(">")

    def test_a_reference_link_is_a_finding(self):
        assert _unparsed("Nike [cut jobs][1] this year.\n\n[1]: https://evil.example/x")

    def test_an_autolink_is_a_finding(self):
        assert _unparsed("Nike cut jobs <https://evil.example/x> this year.")

    def test_a_bare_url_is_a_finding(self):
        assert _unparsed("Nike cut jobs, see https://evil.example/x for more.")

    def test_a_titled_link_is_a_finding(self):
        assert _unparsed(f'Nike [cut jobs]({NIKE_URL} "Nike story") this year.')

    def test_a_url_containing_a_parenthesis_is_a_finding(self):
        result = check_draft(_draft("[w](https://en.wikipedia.org/wiki/Foo_(bar)) is a page."), PACK)
        assert result.unparsed or result.unknown_links
        assert not result.clean

    def test_a_methods_footer_before_the_last_hides_nothing(self):
        body = (
            "Intro.\n\n---\n\n*Methods.* imitated by the model.\n\n"
            f'Nike [said]({NIKE_URL}) "has also announced layoffs as part of its Pace strategy".'
        )
        result = check_draft(_draft(body), PACK)
        assert [u.reason for u in result.unparsed] == ["a methods footer before the last one"]
        assert [q.status for q in result.quotes] == [NOT_NAMING]

    def test_crlf_frontmatter_and_footer_are_stripped(self):
        text = _draft(self.NAMING.format(url=NIKE_URL)).replace("\n", "\r\n")
        result = check_draft(text, PACK)
        assert result.clean and len(result.quotes) == 1


class TestWholeWords:
    def test_tokens_keep_currency_and_drop_edge_punctuation(self):
        assert tokens("about $2.5 billion, in “Pace”.") == ["about", "$2.5", "billion", "in", "pace"]

    def test_a_changed_figure_does_not_match(self):
        _, quote = _only(f'[A]({FIGURES_URL}) said Nike expects "$5 billion in savings and 12,000 job cuts".')
        assert quote.status == UNMATCHED

    def test_a_number_cut_mid_word_does_not_match(self):
        _, quote = _only(f'[A]({FIGURES_URL}) said Nike plans "000 job cuts, its" plan says.')
        assert quote.status == UNMATCHED

    def test_a_word_cut_mid_word_does_not_match(self):
        _, quote = _only(f'[A]({FIGURES_URL}) said Nike expects "illion in savings and 12,000 job cuts".')
        assert quote.status == UNMATCHED

    def test_a_tiny_quote_does_not_match_inside_a_word(self):
        _, quote = _only(f'[A]({NIKE_URL}) called Nike "ai".')
        assert quote.status == SHORT

    def test_the_exact_figure_matches(self):
        _, quote = _only(f'[A]({FIGURES_URL}) said Nike expects "about $2.5 billion in savings".')
        assert quote.status == OK

    def test_ellipsis_segments_must_be_in_order(self):
        assert segments_match([["12,000", "job", "cuts"], ["2.5", "billion"]], "x") is False
        excerpt = "Nike expects about $2.5 billion in savings and 12,000 job cuts"
        assert segments_match([tokens("about $2.5 billion"), tokens("12,000 job cuts")], excerpt)
        assert not segments_match([tokens("12,000 job cuts"), tokens("about $2.5 billion")], excerpt)

    def test_three_dot_ellipsis_splits(self):
        _, quote = _only(f'[Reuters]({NIKE_URL}): Nike "said it will cut ... about 1,000 jobs".')
        assert quote.status == OK

    def test_reordered_segments_around_an_ellipsis_do_not_match(self):
        _, quote = _only(f'[Reuters]({NIKE_URL}): Nike "about 1,000 jobs … said it will cut".')
        assert quote.status == UNMATCHED

    def test_inner_straight_quotes_inside_curly_quotes_still_check_the_outer_quote(self):
        result = check_draft(_draft(f'[A]({FIGURES_URL}) said Nike’s “its "Pace" plan says”.'), PACK)
        outer = [q for q in result.quotes if q.text.startswith("its")]
        assert outer and outer[0].status == OK


class TestTheRule:
    """The pass rule couples one brand B across the excerpt and the prose (D056 §1)."""

    def test_excerpt_naming_one_brand_and_prose_naming_another_fails(self):
        pack = {"articles": [_article("x", NIKE_URL, {"Nike": {"social": _entry("Adidas will cut five hundred jobs")}})]}
        result = check_draft(_draft(f'[A]({NIKE_URL}) said Adidas "will cut five hundred jobs".'), pack)
        assert [q.status for q in result.quotes] == [NOT_NAMING]

    def test_one_passing_match_beside_a_failing_one_passes(self):
        pack = {"articles": [_article("x", NIKE_URL, {
            "Nike": {"social": _entry("Nike and Adidas will cut jobs")},
            "Puma": {"social": _entry("Nike and Adidas will cut jobs")},
        })]}
        result = check_draft(_draft(f'[A]({NIKE_URL}) said Nike "and Adidas will cut jobs".'), pack)
        quote = result.quotes[0]
        assert quote.status == OK
        assert sorted(m.passes for m in quote.matches) == [False, True]

    def test_a_link_in_another_paragraph_does_not_license_a_quote(self):
        body = f'Nike [said]({NIKE_URL}) things.\n\nNike "will cut 2% of its corporate workforce."'
        result = check_draft(_draft(body), PACK)
        assert [q.status for q in result.quotes] == [OTHER_ARTICLE]

    def test_the_short_boundary_is_four_words(self):
        _, three = _only(f'[A]({NIKE_URL}) called Nike "a big reset".')
        _, four = _only(f'[A]({NIKE_URL}) called Nike "a big reset today".')
        assert (three.status, four.status) == (SHORT, UNMATCHED)

    def test_a_short_quote_matched_only_elsewhere_is_a_finding_not_short(self):
        _, quote = _only(f'[A]({NIKE_URL}) said Puma "completed the 1.51".')
        assert quote.words < QUOTE_MIN_WORDS and quote.status == OTHER_ARTICLE


class TestRoundTwo:
    """The round-2 review's inputs (D056 amendment 3): each was mishandled before the fix (a pass, an
    unchecked quote, or an unreported URL), or guards the fix against refusing a real quote."""

    def test_a_url_inside_a_quoted_span_is_seen(self):
        assert _unparsed(f'Nike <a href="https://evil.example/x">cut jobs</a>, [per]({NIKE_URL}).')
        assert _unparsed(f"Nike [said]({NIKE_URL}) “https://evil.example/x”.")
        assert _unparsed(f'Nike [said]({NIKE_URL}) "see https://evil.example/x now".')

    def test_even_stray_inch_marks_do_not_pair_around_a_quote(self):
        body = f'Nike [said]({NIKE_URL}) a 27" model "will cut 5,000 jobs at Nike HQ" and a 32" one.'
        result = check_draft(_draft(body), PACK)
        assert result.quotes == [] and result.unparsed

    def test_spaced_marks_that_do_not_read_as_quotes_are_refused(self):
        # The counterexample to pairing by digit adjacency: no mark touches a digit
        body = f'Nike [said]({NIKE_URL}) " so "will cut 5,000 jobs at HQ " and " more.'
        result = check_draft(_draft(body), PACK)
        assert result.quotes == [] and result.unparsed

    def test_a_quote_opening_on_a_figure_still_pairs(self):
        pack = {"articles": [_article("x", NIKE_URL, {"Nike": {"social": _entry(
            "100 percent of profits from the collection will benefit the hospital, Nike said")}})]}
        result = check_draft(_draft(f'[A]({NIKE_URL}) said Nike "100 percent of profits from the collection".'), pack)
        assert result.clean and [q.status for q in result.quotes] == [OK]

    def test_link_text_is_seen(self):
        assert _unparsed(f"Nike [‘will cut 5,000 jobs’]({NIKE_URL}) this year.")
        assert _unparsed(f"Nike [https://evil.example/x]({NIKE_URL}) this year.")

    def test_a_negative_figure_does_not_match_its_positive(self):
        pack = {"articles": [_article("x", NIKE_URL, {"Nike": {"social": _entry("Nike sales growth was -3% in China")}})]}
        bad = check_draft(_draft(f'[A]({NIKE_URL}) said Nike "sales growth was 3% in China".'), pack)
        good = check_draft(_draft(f'[A]({NIKE_URL}) said Nike "sales growth was -3% in China".'), pack)
        unicode_minus = check_draft(_draft(f'[A]({NIKE_URL}) said Nike "sales growth was \u22123% in China".'), pack)
        assert [q.status for q in bad.quotes] == [UNMATCHED]
        assert [q.status for q in good.quotes] == [OK] == [q.status for q in unicode_minus.quotes]

    def test_a_blockquote_in_a_list_item_is_seen(self):
        assert _unparsed(f"[A]({NIKE_URL}) reported:\n\n- > Nike will cut 5,000 jobs at its HQ")
        assert _unparsed(f"[A]({NIKE_URL}) reported:\n\n1. > Nike will cut 5,000 jobs at its HQ")

    def test_raw_html_is_seen_even_without_a_scheme(self):
        assert _unparsed("Nike cut jobs <a href=//evil.example/x>here</a>.")
        assert _unparsed("Nike cut jobs <img src=x onerror=alert(1)>.")

    def test_html_entities_and_other_quote_characters_are_seen(self):
        assert _unparsed("Nike said &ldquo;we will cut jobs&rdquo; today.")
        assert _unparsed("Nike &amp; Adidas cut jobs.")
        assert _unparsed("Nike said «we will cut jobs» today.")
        assert _unparsed("Nike said „we will cut jobs‟ today.")

    def test_an_odd_quote_count_still_reports_a_url(self):
        items = _unparsed('Nike on a 27" screen, see https://evil.example/x.')
        assert any("https://" in u.reason for u in items)


class TestRoundThree:
    """The round-3 review's inputs: each was mishandled before the fix."""

    def _status(self, excerpt, quote):
        pack = {"articles": [_article("x", NIKE_URL, {"Nike": {"social": _entry(excerpt)}})]}
        result = check_draft(_draft(f'[A]({NIKE_URL}) said Nike "{quote}".'), pack)
        return [q.status for q in result.quotes]

    def test_a_sign_before_a_currency_symbol_is_kept(self):
        assert self._status("Nike posted a loss of -$5 million this quarter", "a loss of $5 million this quarter") == [UNMATCHED]
        assert self._status("Nike posted a loss of -€3 million this quarter", "a loss of €3 million this quarter") == [UNMATCHED]
        assert self._status("Nike posted a loss of -$5 million this quarter", "a loss of -$5 million this quarter") == [OK]

    def test_a_leading_decimal_point_is_kept(self):
        assert self._status("Nike margins rose .5% in the quarter", "margins rose 5% in the quarter") == [UNMATCHED]
        assert self._status("Nike margins rose .5% in the quarter", "margins rose .5% in the quarter") == [OK]

    def test_a_dash_or_ellipsis_after_a_closing_quote_reads_as_closing(self):
        for after in ("—a reset", "–a reset", "… and more"):
            body = f'[A]({NIKE_URL}) said Nike "will cut 2% of its corporate workforce"{after}.'
            result = check_draft(_draft(body), PACK)
            assert result.unparsed == [] and [q.status for q in result.quotes] == [OK], after


class TestAcceptanceGuards:
    """Guards the acceptance gate's mutation pass found missing: each fails when its mechanism is
    broken, not only when an outcome changes."""

    def test_ellipsis_segments_may_not_reuse_the_same_words(self):
        excerpt = "Nike will cut jobs in Ohio this year"
        assert not segments_match([tokens("cut jobs"), tokens("jobs in Ohio")], excerpt)
        assert segments_match([tokens("cut jobs"), tokens("in Ohio")], excerpt)
        _, quote = _only(f'[A]({NIKE_URL}) said Nike "will cut 2% … 2% of its corporate workforce".')
        assert quote.status == UNMATCHED

    def test_a_quote_opened_after_a_bracket_dash_or_emphasis_pairs(self):
        for opening in ("(", "—", "*"):
            closing = {"(": ")", "—": "", "*": "*"}[opening]
            body = f'[A]({NIKE_URL}) said Nike {opening}"will cut 2% of its corporate workforce"{closing}.'
            result = check_draft(_draft(body), PACK)
            assert result.unparsed == [] and [q.status for q in result.quotes] == [OK], opening

    def test_a_mark_inside_a_word_reads_as_neither_and_is_refused(self):
        body = f'[A]({NIKE_URL}) said Nike "will cut x"y today.'
        result = check_draft(_draft(body), PACK)
        assert result.quotes == []
        assert [u.reason for u in result.unparsed] == [
            "a straight double quote that reads as neither opening nor closing (or both)"
        ]

    def test_reference_link_syntax_without_a_url_is_a_finding(self):
        assert _unparsed("Nike [cut jobs][1] this year.")
        assert _unparsed("Nike cut jobs.\n\n[1]: /relative/path")

    def test_brand_mentions_are_in_text_order(self):
        from src.data_collection.brand_match import brand_mentions

        text = "Anta Sports said. Then ANTA again, and anta once more, and Anta Sports last."
        spans = brand_mentions(text, "Anta")
        assert spans == sorted(spans) and len({s for s, _ in spans}) == 4
        assert spans[0] == (0, 4) and spans[-1][0] == text.rindex("Anta")


class TestJekyllSyntax:
    """Liquid and kramdown syntax in a digest body is a finding of its own, by file line (#337, D058)."""

    FORMS = [
        ("Revenue {{ site.title }} rose.", "{{", "Liquid output"),
        ("Revenue {{- page.x -}} rose.", "{{", "Liquid output"),
        ("Revenue {% include x.html %} rose.", "{%", "Liquid tag"),
        ("Revenue {%- raw -%} rose.", "{%", "Liquid tag"),
        ("Revenue rose.\n{: .class}", "{:", "kramdown attribute list"),
        ("Revenue rose.\n{: #id}", "{:", "kramdown attribute list"),
        ('{:ref: key="v"}', "{:", "kramdown attribute list"),
        ("{::nomarkdown}<b>x</b>{:/}", "{::", "kramdown extension"),
        ('{::options parse_block_html="true" /}', "{::", "kramdown extension"),
        ("{::comment}hidden{:/comment}", "{::", "kramdown extension"),
        ("The cost was $$x^2$$ today.", "$$", "kramdown math"),
    ]

    def test_each_form_is_a_finding(self):
        for body, token, construct in self.FORMS:
            hits = jekyll_syntax(_draft(body))
            assert hits, body
            assert (hits[0].token, hits[0].construct) == (token, construct), body
            result = check_draft(_draft(body), PACK)
            assert result.jekyll_syntax == hits and not result.clean, body

    def test_inside_a_quote_link_text_and_link_target(self):
        for body, token in (
            (f'Nike [said]({NIKE_URL}) "has also {{{{ x }}}} announced layoffs".', "{{"),
            (f"Nike [said {{% if x %}} so]({NIKE_URL}).", "{%"),
            ("Nike [said](https://example.com/{{y}}) so.", "{{"),
        ):
            assert [h.token for h in jekyll_syntax(_draft(body))] == [token], body

    def test_inside_an_html_comment_and_the_footer(self):
        assert [h.token for h in jekyll_syntax(_draft("<!-- {% include x %} -->\n\nText."))] == ["{%"]
        text = _draft("Text.").replace("*Methods.*", "*Methods.* {{ site.url }}")
        assert [h.token for h in jekyll_syntax(text)] == ["{{"]

    def test_the_frontmatter_is_not_scanned(self):
        text = '---\ntitle: "{{ x }}"\nnote: "{: y}"\n---\n\nText.\n'
        assert jekyll_syntax(text) == []

    def test_reports_the_file_line_under_a_multi_line_frontmatter(self):
        text = '---\nlayout: post\ntitle: "T"\ndigest_pack_sha256: "ab"\n---\n\nFirst.\n\nSecond {{ x }} and {% y %}.\n'
        hits = jekyll_syntax(text)
        assert [(h.line, h.token) for h in hits] == [(9, "{{"), (9, "{%")]
        assert hits[0].text == "Second {{ x }} and {% y %}."
        assert [(h.line, h.token) for h in jekyll_syntax(text.replace("\n", "\r\n"))] == [(9, "{{"), (9, "{%")]
        # Recognizing the CRLF frontmatter is what keeps its values out of the scan
        assert jekyll_syntax('---\r\ntitle: "{{ x }}"\r\n---\r\n\r\nText.\r\n') == []

    def test_an_empty_frontmatter_is_not_body(self):
        assert [h.line for h in jekyll_syntax("---\n---\n\n{{ x }}\n")] == [4]
        # Unrecognized, the empty block's opener would pair with the later "---" and hide the hit
        assert [(h.line, h.token) for h in jekyll_syntax("---\n---\n\n{{ a }}\n---\n")] == [(4, "{{")]
        assert strip_frontmatter_and_footer("---\n---\n\nText.\n").strip() == "Text."

    def test_the_reported_line_is_stripped(self):
        hits = jekyll_syntax("  Indented {{ x }} line.   \n\t{% y %}\n")
        assert [h.text for h in hits] == ["Indented {{ x }} line.", "{% y %}"]

    def test_hits_on_several_lines_are_all_reported(self):
        assert [(h.line, h.token) for h in jekyll_syntax("A {{ x }}.\n\nB {: y}.\n")] == [(1, "{{"), (3, "{:")]

    def test_check_draft_scans_comments_and_the_footer(self):
        # The only hits are in an HTML comment (line 5) and the methods footer (line 11), which the
        # quote and link check strips: check_draft must scan the text before stripping
        text = _draft("<!-- {% include x %} -->\n\nText.").replace("*Methods.*", "*Methods.* {{ site.url }}")
        result = check_draft(text, PACK)
        assert [(h.line, h.token) for h in result.jekyll_syntax] == [(5, "{%"), (11, "{{")]
        assert not result.unparsed and not result.quotes and not result.unknown_links
        assert not result.clean

    def test_no_frontmatter_counts_from_line_1(self):
        assert [h.line for h in jekyll_syntax("A.\n{% x %}\n")] == [2]

    def test_near_misses_are_clean(self):
        for body in ("A lone { brace.", "Braces {} here.", "Spaced { { x } }.", "Spaced { % x % }.",
                     "It cost $5 and then $6.", "Closing }} and %} alone."):
            assert jekyll_syntax(_draft(body)) == [], body

    def test_the_report_lists_it(self):
        result = check_draft(_draft("Revenue {{ x }} rose."), PACK)
        report = render_report(result)
        assert "0 unparsed, 1 Jekyll syntax" in report
        assert "SYNTAX (line 5) Liquid output {{: Revenue {{ x }} rose." in report
