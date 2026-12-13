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


# ---------------------------------------------------------------- #370, D070

import pytest  # noqa: E402

from src.digest import claims, refs  # noqa: E402
from src.digest.claims import COPY_MIN_WORDS, copy_sources, token_spans  # noqa: E402

COPY_URL = "https://example.com/nike-plant"
OTHER_URL = "https://example.com/adidas-verdict"
TITLE = "Nike opens a new recycling plant in Oregon this week"
DESCRIPTION = "Nike said the new plant will recycle old running shoes into fresh material"
LEDE = "The company expects the plant to process two million pairs a year starting next spring."
EXCERPT = "Workers at the plant will earn above the regional average wage for the industry"


def _copy_pack(**article_fields):
    article = {
        "id": "c1", "url": COPY_URL, "title": TITLE, "source": "s", "description": DESCRIPTION, "lede": LEDE,
        "brands": {"Nike": {"social": _entry(EXCERPT, sentiment="positive")}},
    }
    article.update(article_fields)
    return {"articles": [article], "positive_items": {"items": []}}


def _copies(body, pack=None):
    return check_draft(_draft(body), pack or _copy_pack()).copies


def _frozen_tokens(text):
    """``tokens`` as it read before #370 defined it through ``token_spans``: the reference the
    refactor must reproduce."""
    return [w for w in (claims._strip_edges(word) for word in normalize(text).split()) if w]


class TestTokenSpans:
    EDGE_CASES = [
        "about $2.5 billion, in “Pace”.",
        "-3% and -$5 million, .5% — and (5%)",
        "  “Nike’s  plan” — ok. ",
        "Straße STRASSE ﬁnal İstanbul ǅemal",
        "‘Move to Zero’ … and... “x”",
        "' - -3 #1 '' “” — –",
        "workers' rights, “the sportswear company”",
        "",
    ]

    @pytest.mark.parametrize("text", EDGE_CASES)
    def test_tokens_reproduces_the_rule_it_replaced(self, text):
        assert tokens(text) == _frozen_tokens(text)

    def test_tokens_reproduces_the_rule_on_every_fixture_text(self):
        from tests.digest_v4_fixture import v4_pack

        texts = []
        for pack in (PACK, _copy_pack(), v4_pack()):
            for article in pack["articles"]:
                texts += [article.get(f) or "" for f in ("title", "description", "lede")]
                texts += [e for cats in article["brands"].values() for entry in cats.values() for e in entry["excerpts"]]
        assert len(texts) > 20
        for text in texts:
            assert tokens(text) == _frozen_tokens(text), text

    def test_spans_hold_when_casefolding_changes_a_words_length(self):
        # "Straße" casefolds to six letters, "İ" to two: the spans are still the words as written
        text = "“Straße,” İstanbul’s ﬁnal."
        assert [text[s:e] for _w, s, e in token_spans(text)] == ["Straße", "İstanbul’s", "ﬁnal"]
        assert [w for w, _s, _e in token_spans(text)] == tokens(text)

    def test_each_span_is_the_word_as_written_without_edge_punctuation(self):
        text = "about $2.5 billion, in “Pace”. ‘Move’ (-3%)"
        assert [text[s:e] for _w, s, e in token_spans(text)] == ["about", "$2.5", "billion", "in", "Pace", "Move", "-3%"]
        assert [w for w, _s, _e in token_spans(text)] == tokens(text)


class TestUnquotedCopies:
    def test_the_threshold_is_the_owners(self):
        assert COPY_MIN_WORDS == 8

    def test_a_run_at_the_threshold_is_reported_and_one_below_it_is_not(self):
        # "the new plant will recycle old running shoes": 8 words of the description
        found = _copies("Reports say the new plant will recycle old running shoes, it seems.")
        assert [(c.words, c.text) for c in found] == [(8, "the new plant will recycle old running shoes")]
        assert _copies("Reports say the new plant will recycle old running boots, it seems.") == []

    @pytest.mark.parametrize(
        "field, prose",
        [
            ("title", "Last week Nike opens a new recycling plant in Oregon this week again."),
            ("description", "It said the new plant will recycle old running shoes into fresh material."),
            ("lede", "Nike expects the plant to process two million pairs a year starting next spring."),
            ("excerpt", "Workers at the plant will earn above the regional average wage."),
        ],
    )
    def test_each_source_field_is_named(self, field, prose):
        (run,) = _copies(prose)
        ((source, length),) = run.sources
        assert (source.article_id, source.url, source.key, source.field) == ("c1", COPY_URL, "a1", field)
        assert length == run.words >= COPY_MIN_WORDS

    def test_every_window_article_is_a_source_not_only_the_cited_one(self):
        pack = _copy_pack()
        pack["articles"].append({"id": "o1", "url": OTHER_URL, "title": "t", "source": "s", "brands": {}})
        (run,) = _copies(f"[Elsewhere]({OTHER_URL}) the new plant will recycle old running shoes.", pack)
        assert run.sources[0][0].article_id == "c1"

    def test_a_pack_with_no_description_or_lede_reads_titles_and_excerpts(self):
        pack = {"articles": [{"id": "c1", "url": COPY_URL, "title": TITLE, "source": "s",
                              "brands": {"Nike": {"social": _entry(EXCERPT)}}}]}
        assert [s.field for s, _w in copy_sources(pack).sources] == ["title", "excerpt"]
        assert _copies("It said the new plant will recycle old running shoes into fresh material.", pack) == []
        assert len(_copies("Workers at the plant will earn above the regional average wage.", pack)) == 1

    def test_a_positive_items_title_is_a_source_and_a_window_article_is_read_once(self):
        pack = _copy_pack()
        pack["positive_items"] = {"items": [
            {"article_id": "c1", "brand": "Nike", "category": "social", "title": TITLE, "url": COPY_URL},
            {"article_id": "old", "brand": "Nike", "category": "social", "url": "https://example.com/old",
             "title": "Nike donated ten thousand pairs of shoes to schools in Portland"},
        ]}
        fields = [(s.article_id, s.field, s.key) for s, _w in copy_sources(pack).sources]
        assert fields.count(("c1", "title", "a1")) == 1
        assert ("old", "title", "p1") in fields
        (run,) = _copies("In 2025 Nike donated ten thousand pairs of shoes to schools in Portland.", pack)
        assert run.sources[0][0].key == "p1"

    def test_a_text_stored_twice_is_one_source(self):
        pack = _copy_pack(brands={"Nike": {"social": _entry(EXCERPT)}, "Adidas": {"social": _entry(EXCERPT)}})
        (run,) = _copies("Workers at the plant will earn above the regional average wage.", pack)
        assert len(run.sources) == 1

    @pytest.mark.parametrize("quoted", [
        '"the new plant will recycle old running shoes into fresh material"',
        "“the new plant will recycle old running shoes into fresh material”",
    ])
    def test_a_run_inside_quotation_marks_is_not_reported(self, quoted):
        assert _copies(f"[Nike]({COPY_URL}) said {quoted}.") == []

    def test_words_either_side_of_a_quote_do_not_join(self):
        # Masked to spaces, the quote would leave "the new plant will recycle old running shoes"
        assert _copies('It said the new plant will "soon" recycle old running shoes.') == []
        assert len(_copies("It said the new plant will recycle old running shoes.")) == 1

    def test_words_either_side_of_a_citation_token_do_not_join(self):
        token = '<sup class="digest-ref"><a href="#digest-ref-a1">1</a></sup>'
        assert _copies(f"It said the new plant will{token} recycle old running shoes.") == []
        assert _copies(f"It said the new plant will{token} soon go.") == []

    def test_link_text_joins_the_words_around_it(self):
        # D070 section 4 (amended at #370's round 1): a reader sees no link target, so the run is
        # "Nike said the new plant will recycle old running shoes into fresh material", 13 words
        (run,) = _copies(f"Nike said [the new plant will recycle]({COPY_URL}) old running shoes into fresh material.")
        assert run.words == 13
        assert run.text == "Nike said the new plant will recycle old running shoes into fresh material"
        assert run.sentence == "Nike said the new plant will recycle old running shoes into fresh material."

    def test_link_text_is_prose(self):
        (run,) = _copies(f"See [Nike opens a new recycling plant in Oregon this week]({COPY_URL}).")
        assert run.sources[0][0].field == "title"

    def test_a_curly_quote_is_cut_when_straight_pairing_fails_and_the_rest_is_prose(self):
        body = 'A stray " mark; it said “the new plant will recycle old running shoes into fresh material”.'
        result = check_draft(_draft(body), _copy_pack())
        assert result.unparsed and result.copies == []
        # A straight pair in a unit whose pairing failed is read as prose (fail closed)
        body = 'A stray " mark; "the new plant will recycle old running shoes into fresh material".'
        assert len(check_draft(_draft(body), _copy_pack()).copies) == 1

    def test_each_sentence_is_listed_with_its_own_runs(self):
        found = _copies(
            "It said the new plant will recycle old running shoes. "
            "Workers at the plant will earn above the regional average wage."
        )
        assert [c.sentence for c in found] == [
            "It said the new plant will recycle old running shoes.",
            "Workers at the plant will earn above the regional average wage.",
        ]

    def test_a_sentence_ending_in_a_citation_token_ends_there(self):
        token = '<sup class="digest-ref"><a href="#digest-ref-a1">1</a></sup>'
        found = _copies(
            f"It said the new plant will recycle old running shoes.{token} "
            f"Workers at the plant will earn above the regional average wage.{token}"
        )
        assert [c.sentence for c in found] == [
            "It said the new plant will recycle old running shoes.",
            "Workers at the plant will earn above the regional average wage.",
        ]

    def test_a_run_across_a_sentence_end_is_found_once_under_its_first_words_sentence(self):
        # "expects the plant to process two million pairs a year starting next spring": 13 words
        (run,) = _copies("It expects the plant to process two million pairs. A year starting next spring is the aim.")
        assert run.words == 13
        assert run.sentence == "It expects the plant to process two million pairs."

    def test_runs_from_two_sources_that_overlap_are_one_finding(self):
        pack = _copy_pack(brands={"Nike": {"social": _entry("old running shoes into fresh material for the next season's line")}})
        (run,) = _copies(
            "It said the new plant will recycle old running shoes into fresh material for the next season's line.", pack
        )
        # "said the new plant ... fresh material" (description, 12) overlaps "old running shoes ...
        # season's line" (excerpt, 11): one run of 17 words
        assert run.words == 17
        assert sorted((s.field, k) for s, k in run.sources) == [("description", 12), ("excerpt", 11)]

    def test_two_runs_in_one_sentence_are_two_findings_under_it(self):
        found = _copies(
            "The new plant will recycle old running shoes, and above the regional average wage for the industry."
        )
        assert len(found) == 2 and found[0].sentence == found[1].sentence

    def test_the_report_and_the_result(self):
        result = check_draft(_draft("Reports say the new plant will recycle old running shoes, it seems."), _copy_pack())
        assert not result.clean
        report = render_report(result)
        assert "0 section, 1 copied" in report
        assert "  COPY sentence (para 1): Reports say the new plant will recycle old running shoes, it seems." in report
        assert (
            f'    COPY (para 1) 8 words from a1 description <{COPY_URL}>: "the new plant will recycle old running shoes"'
            in report
        )

    def test_a_shorter_run_in_one_source_says_its_length(self):
        pack = _copy_pack(brands={"Nike": {"social": _entry("old running shoes into fresh material for the next season's line")}})
        result = check_draft(_draft(
            "It said the new plant will recycle old running shoes into fresh material for the next season's line."), pack)
        assert (
            f"17 words from a1 description <{COPY_URL}> (12 words), a1 excerpt <{COPY_URL}> (11 words)"
            in render_report(result)
        )

    def test_a_long_sentence_is_shortened_in_the_report(self):
        sentence = "It said the new plant will recycle old running shoes, " + "and more " * 40 + "today."
        assert len(sentence) > 200
        lines = render_report(check_draft(_draft(sentence), _copy_pack())).splitlines()
        (line,) = [l for l in lines if l.startswith("  COPY sentence (para 1): ")]
        shown = line[len("  COPY sentence (para 1): "):]
        assert len(shown) == 200 and shown == sentence[:197] + "..."
        exact = "Reports say the new plant will recycle old running shoes" + " x" * 71 + "!."
        assert len(exact) == 200
        lines = render_report(check_draft(_draft(exact), _copy_pack())).splitlines()
        assert f"  COPY sentence (para 1): {exact}" in lines

    def test_copies_use_the_quote_checks_word_rule(self):
        # A curly apostrophe and an en dash in the source, a straight apostrophe and a hyphen in the
        # prose: the same words under ``tokens``
        pack = _copy_pack(description="Nike’s new plant will recycle old running shoes – fresh material")
        (run,) = _copies("It said Nike's new plant will recycle old running shoes - fresh material.", pack)
        assert run.words == 10 and run.sources[0][0].field == "description"

    def test_the_label_names_each_sources_url(self):
        (run,) = _copies("Reports say the new plant will recycle old running shoes, it seems.")
        assert claims.copy_label(run) == (
            f'COPY (para 1) 8 words from a1 description <{COPY_URL}>: "the new plant will recycle old running shoes"'
        )


SPEAKER_URL = "https://example.com/adidas-appeal"


def _speaker_pack(*excerpts, other=None):
    articles = [_article("s1", SPEAKER_URL, {"Adidas": {"governance": _entry(*excerpts)}})]
    if other:
        articles.append(_article("s2", OTHER_URL, {"Adidas": {"governance": _entry(*other)}}))
    return {"articles": articles, "positive_items": {"items": []}}


def _speaker_quote(quote, pack):
    result = check_draft(_draft(f"[Adidas]({SPEAKER_URL}) said {quote}."), pack)
    (found,) = result.quotes
    return result, found


class TestDroppedMarks:
    MARKED = 'The spokesperson said "Adidas will appeal the verdict" on Monday.'

    def test_a_quote_that_drops_its_excerpts_marks_is_reported(self):
        result, quote = _speaker_quote("“The spokesperson said Adidas will appeal the verdict on Monday”", _speaker_pack(self.MARKED))
        assert quote.status == OK and quote.dropped_marks and not quote.nested
        assert quote.is_finding and not result.clean
        assert "drops quotation marks its excerpt holds" in render_report(result)

    def test_the_speakers_words_with_the_marks_at_the_outer_edges_are_not(self):
        _result, quote = _speaker_quote("“Adidas will appeal the verdict”", _speaker_pack(self.MARKED))
        assert quote.status == OK and not quote.dropped_marks

    def test_a_mark_at_the_edge_of_an_inner_word_is_inside_the_span(self):
        pack = _speaker_pack("Adidas called it the ‘Move to Zero’ plan for the brand.")
        _result, quote = _speaker_quote("“Adidas called it the Move to Zero plan”", pack)
        assert quote.dropped_marks

    def test_marks_in_text_an_ellipsis_elided_are_not_read(self):
        pack = _speaker_pack('Adidas said "no comment" today and will appeal the verdict on Monday')
        _result, quote = _speaker_quote("“Adidas said … and will appeal the verdict”", pack)
        assert quote.status == OK and not quote.dropped_marks

    def test_another_matching_excerpt_without_marks_clears_it(self):
        pack = _speaker_pack(self.MARKED, "The spokesperson said Adidas will appeal the verdict on Monday.")
        _result, quote = _speaker_quote("“The spokesperson said Adidas will appeal the verdict on Monday”", pack)
        assert not quote.dropped_marks

    def test_a_quote_that_kept_its_marks_is_reported_as_nested_only(self):
        pack = _speaker_pack("Adidas called it the ‘Move to Zero’ plan for the brand.")
        _result, quote = _speaker_quote("“Adidas called it the ‘Move to Zero’ plan”", pack)
        assert quote.nested and not quote.dropped_marks

    def test_it_reads_the_excerpts_in_an_article_the_paragraph_does_not_link(self):
        pack = _speaker_pack("Unrelated text in the linked article here.", other=[self.MARKED])
        _result, quote = _speaker_quote("“The spokesperson said Adidas will appeal the verdict on Monday”", pack)
        assert quote.status == OTHER_ARTICLE and quote.dropped_marks

    def test_an_excerpt_holding_the_passage_clean_elsewhere_clears_it(self):
        pack = _speaker_pack('Adidas lawyers said "we will appeal" the ruling, and later: we will appeal the ruling quickly.')
        _result, quote = _speaker_quote("“we will appeal the ruling”", pack)
        assert quote.status == OK and not quote.dropped_marks
        assert claims.drops_marks([tokens("we will appeal the ruling")], 'She said "we will appeal" the ruling.')

    def test_a_nested_quote_matched_in_an_unlinked_article_is_nested_only(self):
        pack = _speaker_pack(
            "Unrelated text in the linked article here.", other=["Adidas called it the ‘Move to Zero’ plan for the brand."]
        )
        _result, quote = _speaker_quote("“Adidas called it the ‘Move to Zero’ plan”", pack)
        assert quote.status == OTHER_ARTICLE and quote.nested and not quote.dropped_marks

    def test_an_unmatched_quote_drops_nothing(self):
        _result, quote = _speaker_quote("“Adidas will never appeal any verdict at all”", _speaker_pack(self.MARKED))
        assert quote.status == UNMATCHED and not quote.dropped_marks


class TestRoundTwoFixes:
    """#377 round 2: what a COPY finding shows after a link, and drops_marks' search cost."""

    @pytest.mark.parametrize("after", [",", "."])
    def test_punctuation_after_a_link_shows_as_written(self, after):
        (run,) = _copies(f"See [Nike opens a new recycling plant in Oregon this week]({COPY_URL}){after} and more.")
        assert run.sentence.startswith(f"See Nike opens a new recycling plant in Oregon this week{after}")
        assert run.text == "Nike opens a new recycling plant in Oregon this week"

    def test_a_run_through_a_link_shows_no_markup(self):
        (run,) = _copies(f"Nike said [the new plant will recycle]({COPY_URL}). Old running shoes into fresh material.")
        assert run.text == "Nike said the new plant will recycle. Old running shoes into fresh material"

    def test_many_ellipsis_segments_over_a_repetitive_excerpt_finish(self):
        # Every placement of "we will appeal" holds marks. Without the memo the search tries
        # exponentially many placements of the one-word segments before it and does not finish
        excerpt = ' '.join(['we "will appeal" now'] * 60)
        segments = [["now"]] * 12 + [tokens("we will appeal")]
        assert claims.drops_marks(segments, excerpt)
        assert not claims.drops_marks(segments, excerpt + " now we will appeal")

    def test_links_that_touch_show_the_separate_words_detection_saw(self):
        # #377 round 3: markup between two letters shows as a space, not as nothing
        (run,) = _copies(f"See [Nike opens a new]({COPY_URL})[recycling plant in Oregon this week]({COPY_URL}).")
        assert run.text == "Nike opens a new recycling plant in Oregon this week"
        assert run.sentence == "See Nike opens a new recycling plant in Oregon this week."
        assert run.words == len(run.text.split()) == 10


class TestAcceptanceGuards370:
    """#370's acceptance gate (Class B): guards for mutations round 1 left alive."""

    HEADING = refs.brand_heading("Nike")

    def test_a_generated_heading_inside_a_unit_is_a_boundary_not_a_space(self):
        # "the new plant will" + heading + "recycle old running shoes": blanked to spaces, the
        # heading would let the two halves join into the description's 8-word run
        body = f"It said the new plant will\n{self.HEADING}\nrecycle old running shoes soon."
        assert _copies(body) == []
        assert len(_copies("It said the new plant will\nrecycle old running shoes soon.")) == 1

    def test_a_generated_heading_inside_a_unit_is_not_read_as_words(self):
        # A source holding the heading's own markup between the words: read as words, the heading
        # would complete a run of the source; cut, each side is under 8 words
        pack = _copy_pack(lede=f"the new plant will {self.HEADING} recycle old running shoes")
        body = f"It said the new plant will\n{self.HEADING}\nrecycle old running shoes soon."
        assert _copies(body, pack) == []

    def test_a_sources_longest_run_in_a_group_is_its_length(self):
        # The description holds 12 of the prose's words ("said ... material"), and later its last 9
        # after another word: both hits fall in one group, and the description's length is the
        # longer one
        pack = _copy_pack(description=(
            "it said the new plant will recycle old running shoes into fresh material "
            "and also new plant will recycle old running shoes into fresh material"
        ))
        (run,) = _copies("Nike said the new plant will recycle old running shoes into fresh material.", pack)
        lengths = {s.field: k for s, k in run.sources}
        assert lengths["description"] == 12 == run.words
        assert " words)" not in claims.copy_label(run)

    def test_a_positive_item_for_a_window_article_adds_no_source(self):
        # Its title is read from the window article; a differing title on the item is not a source
        pack = _copy_pack()
        pack["positive_items"] = {"items": [
            {"article_id": "c1", "brand": "Nike", "category": "social", "url": COPY_URL,
             "title": "Nike donated ten thousand pairs of shoes to schools in Portland"},
        ]}
        titles = [s for s, _w in copy_sources(pack).sources if s.field == "title"]
        assert [(s.article_id, s.key) for s in titles] == [("c1", "a1")]
        assert _copies("In 2025 Nike donated ten thousand pairs of shoes to schools in Portland.", pack) == []

    def test_an_unlinked_excerpt_without_marks_clears_a_quote_matched_only_elsewhere(self):
        clean = "The spokesperson said Adidas will appeal the verdict on Monday."
        pack = _speaker_pack("Unrelated text in the linked article here.", other=[TestDroppedMarks.MARKED, clean])
        _result, quote = _speaker_quote("“The spokesperson said Adidas will appeal the verdict on Monday”", pack)
        assert quote.status == OTHER_ARTICLE and len(quote.matches) == 2
        assert not quote.dropped_marks
