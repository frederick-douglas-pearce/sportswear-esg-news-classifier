"""The claim check's brand sections and nested quotes (#361, D067): ``refs.sections``,
``claims.check_draft``'s view-4 rules, ``charts.placement`` and ``postcheck.check_text``. No network.

Every case starts from the clean working copy the render step writes for the v4 fixture
(``tests/digest_v4_fixture.py``), with its charts filled and its placeholders removed, so a
finding is the edit's and not the fixture's. Assertions name the finding's wording.
"""

import copy
import re

import pytest

from src.digest import refs
from src.digest.charts import fill as fill_charts
from src.digest.charts import placement, render_blocks
from src.digest.claims import NOT_NAMING_SECTION, OK, check_draft
from src.digest.postcheck import check_text, tag_lines
from tests.digest_v4_fixture import ARTICLES, DAYS, v4_pack
from tests.test_digest_issue import digest_issue
from tests.test_digest_render import PROMPT, working_copy

ADIDAS_HEADING = refs.brand_heading("Adidas")
NIKE_HEADING = refs.brand_heading("Nike")
UA_HEADING = refs.brand_heading("Under Armour")
NIKE_PARA = "Nike funded community courts." + refs.token(["a4"], {"a4": 3})
UA_PARA_END = "The tool decides markdowns." + refs.token(["a3"], {"a3": 4})


def post(pack=None):
    """The fixture's working copy as a post body: charts filled, placeholders gone."""
    pack = pack or v4_pack()
    text = working_copy(pack)
    text, _ = fill_charts(text, render_blocks(pack, DAYS))
    return re.sub(r"<!-- (HEADLINE|OWNER NOTE).*?-->\n\n", "", text, flags=re.DOTALL)


def checked(text, pack=None):
    return check_text(text, pack or v4_pack(), DAYS, prompt=PROMPT, post=False)


def section_findings(text, pack=None):
    return checked(text, pack).result.sections


def edit(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def has(findings, needle):
    return any(needle in f for f in findings)


class TestCleanPost:
    def test_the_rendered_post_is_clean(self):
        result = checked(post())
        assert result.clean, (result.result.sections, result.charts, result.refs)

    def test_sections_cover_each_window_brand_in_order(self):
        text = post()
        found, findings = refs.sections(text, v4_pack(), DAYS)
        assert findings == []
        assert [s.brand for s in found] == ["Adidas", "Nike", "Under Armour"]
        lines = text.split("\n")
        nike = found[1]
        assert lines[nike.heading_line - 1] == NIKE_HEADING
        assert lines[nike.end_line] == UA_HEADING  # the line after the section is the next heading
        assert lines[found[2].end_line] == refs.SOURCES_HEADING
        assert refs.section_at(found, nike.heading_line + 2) == "Nike"
        assert refs.section_at(found, nike.heading_line) is None  # a heading line belongs to no section


class TestStructure:
    def test_an_added_heading_inside_a_section_is_reported_and_does_not_end_it(self):
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\n### An aside\n\nNike said nothing more.")
        findings = section_findings(text)
        assert has(findings, "a heading or rule inside the brand sections that is not a generated brand heading")
        # The text after the owner's heading is still Nike's, so it is still checked for a citation
        assert has(findings, "text in the Nike section cites no article: 'Nike said nothing more.'")

    @pytest.mark.parametrize("insert", ["Aside\n---", "Aside\n===", "***", "<h4>Aside</h4>", "## Other news"])
    def test_any_heading_form_is_reported(self, insert):
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\n" + insert)
        assert has(section_findings(text), "a heading or rule inside the brand sections")

    def test_text_before_the_first_brand_heading(self):
        text = edit(post(), "## What the news said\n\n", "## What the news said\n\nAn introduction.\n\n")
        assert has(section_findings(text), "text before the first brand heading")

    def test_a_heading_inside_a_comment_is_not_read(self):
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\n<!-- ### a note -->")
        assert section_findings(text) == []

    @pytest.mark.parametrize("heading", [refs.NEWS_HEADING, refs.SOURCES_HEADING])
    def test_a_missing_bounding_heading(self, heading):
        text = edit(post(), heading + "\n", "")
        found, findings = refs.sections(text, v4_pack(), DAYS)
        assert found == [] and has(findings, f"the {heading!r} heading appears 0 times")

    def test_a_repeated_bounding_heading(self):
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\n## Sources")
        assert has(section_findings(text), "'## Sources' heading appears 2 times")

    def test_sources_before_the_news(self):
        text = post()
        text = text.replace("## What the news said", "## PLACEHOLDER", 1).replace("## Sources", "## What the news said", 1)
        text = text.replace("## PLACEHOLDER", "## Sources", 1)
        assert has(refs.sections(text, v4_pack(), DAYS)[1], "comes before")

    def test_a_missing_brand_heading(self):
        text = edit(post(), NIKE_HEADING + "\n\n", "")
        assert has(section_findings(text), "are not the window brands in order")

    def test_brand_headings_out_of_order(self):
        text = post()
        text = text.replace(NIKE_HEADING, "@@", 1).replace(UA_HEADING, NIKE_HEADING, 1).replace("@@", UA_HEADING, 1)
        assert has(refs.sections(text, v4_pack(), DAYS)[1], "are not the window brands in order")

    def test_a_brand_heading_with_no_blank_line_before_it(self):
        text = edit(post(), "<!-- /digest-chart -->\n\n" + NIKE_HEADING, "<!-- /digest-chart -->\n\nAdidas closed.\n" + NIKE_HEADING)
        assert has(refs.sections(text, v4_pack(), DAYS)[1], "the Nike heading needs a blank line before and after it")

    def test_a_heading_for_a_brand_not_in_the_window(self):
        pack = v4_pack(brand_items={k: v for k, v in v4_pack()["trends"][str(DAYS)]["brand_items"].items() if k != "Nike"})
        text = post()  # rendered with Nike; this pack's window has no Nike
        assert has(refs.sections(text, pack, DAYS)[1], "a heading for Nike, which is not a window brand")

    @pytest.mark.parametrize("heading", [refs.NEWS_HEADING, refs.SOURCES_HEADING])
    def test_a_bounding_heading_needs_its_blank_lines(self, heading):
        text = edit(post(), "\n\n" + heading + "\n", "\nText above.\n" + heading + "\n")
        assert has(refs.sections(text, v4_pack(), DAYS)[1], f"the {heading!r} heading needs a blank line before and after it")

    def test_a_brand_heading_outside_the_sections(self):
        text = edit(post(), "## Sources\n", "## Sources\n\n" + NIKE_HEADING + "\n\nNike was fined.\n")
        assert has(section_findings(text), "a heading for Nike outside the brand sections")

    @pytest.mark.parametrize("item", ["- ## Nike scandal deepens", "1. ### Aside", "* - # x"])
    def test_a_heading_in_a_list_item(self, item):
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\n" + item + refs.token(["a4"], {"a4": 3}))
        assert has(section_findings(text), "a heading or rule inside the brand sections")

    def test_a_brand_heading_with_no_blank_line_after_it(self):
        text = edit(post(), NIKE_HEADING + "\n\n", NIKE_HEADING + "\n")
        assert has(section_findings(text), "the Nike heading needs a blank line before and after it")


class TestOneReader:
    """The claim check reads sections from refs.sections alone (#361 round 1: COR-1, FC1, FC2)."""

    def test_a_paragraph_above_sources_with_no_blank_line_is_the_last_sections(self):
        end = "<!-- /digest-chart -->\n\n## Sources"
        text = post().replace(end, "<!-- /digest-chart -->\n\nUnder Armour did a thing." + refs.token(["a1"], {"a1": 2})
                              + " And more uncited.\n## Sources", 1)
        findings = section_findings(text)
        assert has(findings, "'## Sources' heading needs a blank line before and after it")
        assert has(findings, "text in the Under Armour section cites no article: 'And more uncited.'")
        assert has(findings, "the Under Armour section cites a1, an article not labeled for Under Armour")

    def test_a_comment_hiding_a_brand_heading_changes_no_section(self):
        insert = ("<!-- -->" + ADIDAS_HEADING + "\n\n_Environmental · mixed, Social · negative, Governance · negative_\n\n"
                  "Nike was sued." + refs.token(["a1"], {"a1": 2}))
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\n" + insert)
        findings = section_findings(text)
        assert has(findings, "a comment shares the line with other text inside the brand sections")
        assert has(findings, "the Nike section cites a1, an article not labeled for Nike")
        assert has(findings, "text in the Nike section cites no article: '_Environmental")

    def test_a_comment_before_intro_text(self):
        text = edit(post(), "## What the news said\n\n", "## What the news said\n\n<!-- -->Uncited intro.\n\n")
        assert has(section_findings(text), "a comment shares the line with other text inside the brand sections")

    @pytest.mark.parametrize("separator", ["\u2028", "\x85", "\x0c", "\x1e"])
    def test_a_unicode_line_separator_is_not_a_line_break(self, separator):
        text = edit(post(), NIKE_PARA, NIKE_PARA + separator + "## Sources\n\nNike was sued." + refs.token(["a1"], {"a1": 2}))
        findings = section_findings(text)
        assert has(findings, "the Nike section cites a1, an article not labeled for Nike")
        assert has(findings, "text in the Nike section cites no article")

    def test_a_lone_carriage_return_is_a_line_break(self):
        text = edit(post(), NIKE_PARA, "Nike committed fraud, regulators said.\r\r" + NIKE_PARA)
        assert has(section_findings(text), "cites no article: 'Nike committed fraud, regulators said.'")

    def test_a_comment_hiding_a_brand_heading_outside_the_sections(self):
        # Round 2 (r2.recheck.1): the comment check reads every line after the frontmatter
        insert = "<!-- -->" + NIKE_HEADING + "\n\nNike committed fraud, regulators said.\n\n"
        text = edit(post(), "## What the news said\n", insert + "## What the news said\n")
        assert has(section_findings(text), "a comment shares the line with other text")

    def test_a_comment_on_its_own_line_outside_the_sections_is_not_reported(self):
        text = edit(post(), "## What the news said\n", "<!-- a note to self -->\n\n## What the news said\n")
        assert section_findings(text) == []

    @pytest.mark.parametrize("blank", ["\x0c", "\x0b", " \t\x0c "])
    def test_a_form_feed_or_vertical_tab_line_is_blank(self, blank):
        # kramdown's blank line is Ruby's \s: space, tab, \v, \f (round 2, r2.recheck.2)
        text = edit(post(), NIKE_PARA, "Nike was charged with fraud.\n" + blank + "\n" + NIKE_PARA)
        assert has(section_findings(text), "text in the Nike section cites no article: 'Nike was charged with fraud.'")

    def test_a_no_break_space_line_is_not_blank(self):
        text = edit(post(), NIKE_PARA, "Nike was charged with fraud.\n\xa0\n" + NIKE_PARA)
        assert not has(section_findings(text), "cites no article")

    def test_a_post_with_lone_carriage_returns_reads_as_the_same_post(self):
        # Class B survivor: every reader must see the same lines, so a post written with lone
        # carriage returns is exactly as clean as one written with newlines
        result = checked(post().replace("\n", "\r"))
        assert result.clean, (result.result.sections, result.charts, result.refs)

    def test_the_claim_check_reads_a_lone_carriage_return_itself(self):
        # Class B survivor: claims normalizes on its own, not only behind postcheck
        from src.digest.claims import jekyll_syntax, strip_frontmatter_and_footer

        text = "---\ra: 1\r---\rText {{ x }}\r"
        assert strip_frontmatter_and_footer(text) == "Text {{ x }}\n"
        assert [(hit.line, hit.token) for hit in jekyll_syntax(text)] == [(4, "{{")]

    def test_comments_keep_their_lines(self):
        from src.digest.claims import strip_frontmatter_and_footer

        body = strip_frontmatter_and_footer("---\na: 1\n---\nA\n<!-- x\ny -->\nB\n")
        assert body.split("\n").index("B") == 3  # frontmatter gone; the comment's two lines kept


class TestSectionRules:
    def test_the_tag_line_must_equal_the_packs_labels(self):
        text = edit(post(), "_Social · positive_", "_Social · negative_")
        assert has(section_findings(text), "the Nike tag line differs from the pack's labels")

    def test_another_brands_tag_line_is_not_this_brands(self):
        text = edit(post(), "_Social · positive_", "_Digital · neutral_")  # Under Armour's
        assert has(section_findings(text), "the Nike tag line differs from the pack's labels")

    def test_a_digit_only_tail_is_uncited(self):
        text = edit(post(), UA_PARA_END, UA_PARA_END + " 2024.")
        assert has(section_findings(text), "text in the Under Armour section cites no article: '2024.'")

    def test_punctuation_after_the_last_citation_is_not_text(self):
        text = edit(post(), UA_PARA_END, UA_PARA_END + ").")
        assert section_findings(text) == []

    def test_tag_lines_are_render_tags(self):
        assert tag_lines(v4_pack(), DAYS) == {
            "Adidas": "_Environmental · mixed, Social · negative, Governance · negative_",
            "Nike": "_Social · positive_",
            "Under Armour": "_Digital · neutral_",
        }

    def test_text_after_the_last_citation_is_reported(self):
        text = edit(post(), UA_PARA_END, UA_PARA_END + " The owner added this.")
        assert has(section_findings(text), "text in the Under Armour section cites no article: 'The owner added this.'")

    def test_a_paragraph_with_no_citation_is_reported(self):
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\nNike also opened a store.")
        assert has(section_findings(text), "text in the Nike section cites no article: 'Nike also opened a store.'")

    def test_a_list_item_is_its_own_unit(self):
        text = edit(post(), NIKE_PARA, NIKE_PARA + "\n\n- Courts opened." + refs.token(["a4"], {"a4": 3}) + "\n- Uncited item.")
        assert has(section_findings(text), "cites no article: '- Uncited item.'")

    def test_text_between_citations_counts_as_cited(self):
        # Only the tail is read: a sentence before a later token is that token's (the documented gap)
        text = edit(post(), UA_PARA_END, "Inserted before. " + UA_PARA_END)
        assert section_findings(text) == []

    def test_the_owner_note_is_not_held_to_citation_coverage(self):
        text = edit(post(), "## What the news said", "A note from the owner, uncited.\n\n## What the news said")
        assert section_findings(text) == []

    def test_a_citation_of_an_article_not_labeled_for_the_section(self):
        # a3 is labeled for Under Armour only
        text = edit(post(), NIKE_PARA, "Nike funded community courts." + refs.token(["a4", "a3"], {"a4": 3, "a3": 4}))
        assert has(section_findings(text), "the Nike section cites a3, an article not labeled for Nike")

    def test_a_positive_item_key_in_a_section(self):
        pack = v4_pack(fallback=True)
        text = edit(post(pack), NIKE_PARA, "Nike funded community courts." + refs.token(["a4", "p1"], {"a4": 3, "p1": 9}))
        assert has(checked(text, pack).result.sections, "the Nike section cites p1, an article not labeled for Nike")

    def test_an_inline_link_is_reported(self):
        link = f"[the story]({ARTICLES[3]['url']})"
        text = edit(post(), NIKE_PARA, f"Nike funded {link} community courts." + refs.token(["a4"], {"a4": 3}))
        assert has(section_findings(text), "an inline link in prose (the Sources list holds the only article links)")

    def test_an_inline_link_in_the_owner_note_is_reported(self):
        link = f"[the story]({ARTICLES[3]['url']})"
        text = edit(post(), "## What the news said", f"See {link}.\n\n## What the news said")
        assert has(section_findings(text), "an inline link in prose")

    @pytest.mark.parametrize("fake", ["[^1]", "[2]", "[1, 3]", "[1–2]", "[ 3 ]", "［3］", "[a4]", "[ p2 ]"])
    def test_citation_like_text_that_is_not_a_token(self, fake):
        text = edit(post(), NIKE_PARA, "Nike funded community courts." + fake + refs.token(["a4"], {"a4": 3}))
        assert has(section_findings(text), f"citation-like text that is not a citation token: {fake}")

    def test_citation_like_text_in_the_owner_note(self):
        text = edit(post(), "## What the news said", "A note.[2]\n\n## What the news said")
        assert has(section_findings(text), "citation-like text that is not a citation token: [2]")

    @pytest.mark.parametrize("kept", ["(3)", "³", "^3"])
    def test_forms_left_to_the_reader(self, kept):
        text = edit(post(), NIKE_PARA, "Nike funded community courts." + kept + refs.token(["a4"], {"a4": 3}))
        assert section_findings(text) == []

    def test_a_backtick_is_reported(self):
        text = edit(post(), NIKE_PARA, "Nike committed fraud.`" + refs.token(["a4"], {"a4": 3}) + "`")
        assert has(section_findings(text), "a backtick (a code span shows a citation as text)")

    @pytest.mark.parametrize("fence", ["~~~", "   ~~~~", "~~~ python"])
    def test_a_tilde_fence_is_reported(self, fence):
        text = edit(post(), NIKE_PARA, "Nike was charged with fraud.\n" + fence + "\n" + NIKE_PARA + "\n~~~")
        assert has(section_findings(text), "a code fence (a code block shows a citation as text)")

    def test_a_tilde_fence_after_a_list_marker_in_the_owner_note(self):
        # Round 3 (r3.recheck.1): three tildes are a finding anywhere, as a backtick is
        note = "-   ~~~\n    A note." + refs.token(["a4"], {"a4": 3}) + "\n    ~~~\n\n"
        text, _ = refs.fill(edit(post(), "## What the news said\n", note + "## What the news said\n"), v4_pack(), DAYS)
        assert has(section_findings(text), "a code fence (a code block shows a citation as text)")

    def test_three_tildes_mid_line_are_reported(self):
        text = edit(post(), NIKE_PARA, "Nike ~~~ funded community courts." + refs.token(["a4"], {"a4": 3}))
        assert has(section_findings(text), "a code fence")

    @pytest.mark.parametrize("tildes", ["about ~5% of sales", "a ~~struck~~ word"])
    def test_fewer_tildes_are_not_a_fence(self, tildes):
        text = edit(post(), NIKE_PARA, f"Nike funded {tildes}." + refs.token(["a4"], {"a4": 3}))
        assert not has(section_findings(text), "a code fence")

    def test_an_indented_line_in_a_section_is_reported(self):
        text = edit(post(), NIKE_PARA, "    " + NIKE_PARA)
        assert has(section_findings(text), "an indented line in the Nike section (a code block)")

    def test_view_3_reads_no_sections(self):
        text = edit(post(), UA_PARA_END, UA_PARA_END + " The owner added this. [2] `code`")
        assert check_draft(text, v4_pack()).sections == []

    def test_tag_lines_and_sections_go_together(self):
        with pytest.raises(ValueError, match="together"):
            check_draft(post(), v4_pack(), tag_lines(v4_pack(), DAYS))


def _cross_brand_pack():
    """a4 is labeled for Adidas and Nike; its Adidas excerpt now names Adidas."""
    articles = copy.deepcopy(ARTICLES)
    articles[3]["brands"]["Adidas"]["environmental"]["excerpts"] = ["Adidas said recycled polyester made up half of the range."]
    return v4_pack(articles=articles)


class TestStrictNaming:
    QUOTE = 'Adidas said "recycled polyester made up half of the range" there.'

    def test_another_brands_excerpt_in_a_section_fails_though_the_paragraph_names_that_brand(self):
        pack = _cross_brand_pack()
        text = edit(post(pack), NIKE_PARA, self.QUOTE + refs.token(["a4"], {"a4": 3}))
        quotes = [q for q in checked(text, pack).result.quotes if "recycled" in q.text]
        assert [(q.status, q.section) for q in quotes] == [(NOT_NAMING_SECTION, "Nike")]

    def test_the_same_quote_passes_in_its_own_brands_section(self):
        pack = _cross_brand_pack()
        old = "Adidas also appeared in a story about recycled materials." + refs.token(["a4"], {"a4": 3})
        text = edit(post(pack), old, self.QUOTE + refs.token(["a4"], {"a4": 3}))
        quotes = checked(text, pack).result.quotes
        assert [(q.status, q.section) for q in quotes if "recycled" in q.text] == [(OK, "Adidas")]

    def test_an_excerpt_of_the_sections_brand_that_does_not_name_it_fails(self):
        old = "Adidas also appeared in a story about recycled materials." + refs.token(["a4"], {"a4": 3})
        text = edit(post(), old, 'Adidas said "recycled polyester made up half of the range" there.' + refs.token(["a4"], {"a4": 3}))
        quotes = [q for q in checked(text).result.quotes if "recycled" in q.text]
        assert [(q.status, q.section) for q in quotes] == [(NOT_NAMING_SECTION, "Adidas")]

    def test_the_section_stands_in_for_a_paragraph_that_names_no_brand(self):
        text = edit(post(), NIKE_PARA, 'The company "funded 40 community courts".' + refs.token(["a4"], {"a4": 3}))
        quotes = [q for q in checked(text).result.quotes if "courts" in q.text]
        assert [(q.status, q.section) for q in quotes] == [(OK, "Nike")]

    def test_outside_a_section_the_paragraph_rule_holds(self):
        pack = _cross_brand_pack()
        text = edit(post(pack), "## What the news said", self.QUOTE + refs.token(["a4"], {"a4": 3}) + "\n\n## What the news said")
        quotes = [q for q in checked(text, pack).result.quotes if "recycled" in q.text]
        assert [(q.status, q.section) for q in quotes] == [(OK, None)]


class TestNestedQuotes:
    PACK_TEXT = "Nike said: ‘Every worker has the right to a living wage,’ the report said."

    def _pack(self, excerpt):
        articles = copy.deepcopy(ARTICLES)
        articles[3]["brands"]["Nike"]["social"]["excerpts"] = [excerpt]
        return v4_pack(articles=articles)

    def _quote(self, inner, view4=True):
        pack = self._pack(f"Nike said {inner} at the event.")
        text = edit(post(pack), NIKE_PARA, f'Nike said "{inner}" at the event.' + refs.token(["a4"], {"a4": 3}))
        quotes = check_draft(text, pack).quotes if not view4 else checked(text, pack).result.quotes
        return [q for q in quotes if q.text == inner]

    @pytest.mark.parametrize("inner", [
        "‘Every worker has a right,’ Nike declared in a report",
        "'Every worker has a right,' Nike declared in a report",
        "Nike wrote that “every worker” has a right",
        "the policy said ’Every worker has a right",
    ])
    def test_a_quotation_inside_a_quote_is_a_finding(self, inner):
        quotes = self._quote(inner)
        assert len(quotes) == 1 and quotes[0].nested and quotes[0].is_finding

    @pytest.mark.parametrize("inner", [
        "We're not where we want to be",
        "the workers' rights were not met",
        "it is the company’s first such plan",
        "a ’90s design returned to stores",
    ])
    def test_apostrophes_are_not_quotations(self, inner):
        quotes = self._quote(inner)
        assert len(quotes) == 1 and not quotes[0].nested and quotes[0].status == OK

    @pytest.mark.parametrize("inner", [
        "Nike wrote «every worker» has a right",
        "Nike wrote „every worker‟ has a right",
        "Nike wrote ＂every worker＂ has a right",
        "the policy (’Every worker has a right",
        "the policy [‘Every worker has a right",
        "the policy —'Every worker has a right",
        "''Every worker has a right'' it said",
    ])
    def test_more_quotation_forms_are_findings(self, inner):
        quotes = self._quote(inner)
        assert len(quotes) == 1 and quotes[0].nested and quotes[0].is_finding

    def test_a_short_unmatched_quote_that_nests_is_a_finding(self):
        text = edit(post(), NIKE_PARA, 'Nike said "‘No,’ he said" there.' + refs.token(["a4"], {"a4": 3}))
        quotes = [q for q in checked(text).result.quotes if "No," in q.text]
        assert len(quotes) == 1 and quotes[0].status == "short_unchecked" and quotes[0].nested and quotes[0].is_finding

    def test_every_view_reports_it(self):
        quotes = self._quote("‘Every worker has a right,’ Nike declared in a report", view4=False)
        assert quotes[0].nested and quotes[0].is_finding

    def test_the_report_says_cut_it(self, tmp_path, capsys):
        pack = self._pack("Nike said ‘Every worker has a right,’ Nike declared.")
        text = edit(post(pack), NIKE_PARA, 'Nike said "‘Every worker has a right,’ Nike declared." ' + refs.token(["a4"], {"a4": 3}))
        path, pack_path = _files(tmp_path, text, pack)
        assert digest_issue.main(["check", "--draft", str(path), "--pack", str(pack_path)]) == 1
        assert "holds a quotation of its own; cut it to the speaker's words" in capsys.readouterr().out


class TestChartPlacement:
    def _move_nike_chart(self, text, before):
        block = re.search(r"<!-- digest-chart: brand:Nike -->\n.*?<!-- /digest-chart -->\n\n", text, re.DOTALL).group(0)
        text = text.replace(block, "", 1)
        return edit(text, before, block + before)

    def test_a_clean_post_has_no_placement_finding(self):
        assert placement(post(), v4_pack(), DAYS) == []

    def test_a_brand_chart_in_another_section(self):
        text = self._move_nike_chart(post(), NIKE_HEADING)
        assert has(placement(text, v4_pack(), DAYS), "chart brand:Nike is in the Adidas section, not under its brand's heading")
        assert has(checked(text).charts, "chart brand:Nike is in the Adidas section")

    def test_a_brand_chart_outside_the_sections(self):
        text = self._move_nike_chart(post(), "## Sources")
        text = self._move_nike_chart(text, "## The last")
        assert has(placement(text, v4_pack(), DAYS), "chart brand:Nike is outside the brand sections")


def _files(tmp_path, text, pack):
    from src.digest.pack import render_pack

    pack_path = tmp_path / "pack.json"
    pack_path.write_text(render_pack(pack), encoding="utf-8")
    path = tmp_path / "working.md"
    path.write_text(text, encoding="utf-8")
    return path, pack_path


class TestContext:
    def test_a_section_quote_is_searched_for_the_sections_brand(self, tmp_path, capsys):
        pack = _cross_brand_pack()
        text = edit(post(pack), NIKE_PARA, TestStrictNaming.QUOTE + refs.token(["a4"], {"a4": 3}))
        path, pack_path = _files(tmp_path, text, pack)
        content = {"art-4": "Nike funded courts. Adidas said recycled polyester made up half of the range."}
        assert digest_issue.check(path, pack_path, None, context=True, fetch=lambda ids: content) == 1
        out = capsys.readouterr().out
        assert "no matching excerpt stored under the section's brand names it" in out
        assert "searched for the section's brand, Nike" in out
        assert "nearest mention of Nike: 'Nike'" in out


class TestCheckCommand:
    def test_section_findings_fail_check_and_are_printed(self, tmp_path, capsys):
        pack = v4_pack()
        path, pack_path = _files(tmp_path, edit(post(pack), UA_PARA_END, UA_PARA_END + " Uncited."), pack)
        assert digest_issue.main(["check", "--draft", str(path), "--pack", str(pack_path)]) == 1
        out = capsys.readouterr().out
        assert "SECTION para" in out and "cites no article: 'Uncited.'" in out and "1 section" in out

    def test_a_clean_post_passes_check(self, tmp_path, capsys):
        pack = v4_pack()
        path, pack_path = _files(tmp_path, post(pack), pack)
        assert digest_issue.main(["check", "--draft", str(path), "--pack", str(pack_path)]) == 0

    def test_structure_findings_reach_the_command(self, tmp_path, capsys):
        pack = v4_pack()
        path, pack_path = _files(tmp_path, edit(post(pack), NIKE_PARA, NIKE_PARA + "\n\n### Aside"), pack)
        assert digest_issue.main(["check", "--draft", str(path), "--pack", str(pack_path)]) == 1
        assert re.search(r"SECTION line \d+: a heading or rule inside the brand sections", capsys.readouterr().out)


class TestCopiesInCodeWrittenText:
    """#370, D070: what code writes into a view-4 file is never read for copied article text, and
    the brand sections' prose is. Each case puts a code-written block's own text into an article's
    lede, so only the exclusion keeps it from being reported; ``claims._copied_runs`` on the block
    itself shows the lede and the block do share runs."""

    @staticmethod
    def _pack_holding(text):
        from tests.test_digest_changes import rehash

        pack = copy.deepcopy(v4_pack())
        pack["articles"][1]["lede"] = text
        return rehash(pack)

    @staticmethod
    def _shares_runs(block, pack):
        from src.digest import claims

        return claims._copied_runs(block, [], claims.copy_sources(pack), 0, None)

    @staticmethod
    def _block(text, region, pack=None):
        from src.digest.draft import methods_footer

        if region == "charts":
            return "\n".join(re.findall(r"<!-- digest-chart: [^>]* -->\n(.*?)<!-- /digest-chart -->", text, re.DOTALL))
        if region == "footer":
            return methods_footer(pack or v4_pack(), PROMPT, DAYS)
        marker = {"sources": "digest-refs", "brand row": "digest-nav"}[region]
        return re.search(rf"<!-- {marker} -->\n(.*?)<!-- /{marker} -->", text, re.DOTALL).group(1)

    @pytest.mark.parametrize("region", ["charts", "sources", "brand row", "footer"])
    def test_a_code_written_block_is_not_read(self, region):
        block = self._block(post(), region)
        pack = self._pack_holding(block)
        text = post(pack)
        result = checked(text, pack)
        # The block as this file holds it (the footer names the pack's hash) shares runs with the lede
        assert self._shares_runs(self._block(text, region, pack), pack)
        assert result.result.copies == [], result.result.copies
        assert result.clean, (result.result.sections, result.charts, result.refs, result.layout)

    def test_a_tag_line_equal_to_codes_is_not_read_and_the_same_text_as_prose_is(self):
        tag = tag_lines(v4_pack(), DAYS)["Adidas"]
        assert len(claims_tokens(tag)) >= 8
        pack = self._pack_holding(tag)
        assert checked(post(pack), pack).result.copies == []
        text = edit(post(pack), "\nAdidas also appeared", "\n" + tag + " Adidas also appeared")
        (run,) = checked(text, pack).result.copies
        assert run.section == "Adidas" and run.sources[0][0].field == "lede"

    def test_a_first_unit_that_differs_from_the_tag_line_is_read(self):
        # Only a tag line equal to code's is skipped, not whatever unit comes first in a section
        tag = tag_lines(v4_pack(), DAYS)["Adidas"]
        text = edit(post(), "\n" + tag + "\n", "\nJurors found Adidas America responsible for a hostile work environment.\n")
        result = checked(text).result
        assert has(result.sections, "the Adidas tag line differs from the pack's labels")
        (run,) = result.copies
        assert (run.section, run.words, run.sources[0][0].field) == ("Adidas", 10, "excerpt")

    def test_the_render_steps_comments_are_not_read(self):
        # The working copy's HEADLINE and OWNER NOTE comments (the scaffold lists positive items'
        # titles) are the render step's, not prose
        text = working_copy()
        comments = "\n".join(re.findall(r"<!-- (?:HEADLINE|OWNER NOTE)(.*?)-->", text, re.DOTALL))
        pack = self._pack_holding(comments)
        text = working_copy(pack)
        assert self._shares_runs("\n".join(re.findall(r"<!-- (?:HEADLINE|OWNER NOTE)(.*?)-->", text, re.DOTALL)), pack)
        assert checked(text, pack).result.copies == []

    def test_a_brand_paragraph_copying_an_excerpt_is_reported(self):
        text = edit(post(), "Adidas also appeared in a story about recycled materials.",
                    "Jurors found Adidas America responsible for a hostile work environment.")
        (run,) = checked(text).result.copies
        assert (run.section, run.words, run.sources[0][0].key, run.sources[0][0].field) == ("Adidas", 10, "a1", "excerpt")


def claims_tokens(text):
    from src.digest.claims import tokens

    return tokens(text)
