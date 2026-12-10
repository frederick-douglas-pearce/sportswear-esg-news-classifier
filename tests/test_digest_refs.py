"""A view-4 post's numbered references (#360, D065): src/digest/refs.py.

Keys, numbers and blocks are read off the fixture pack directly, never through refs.py's helpers.
"""

import re

import pytest

from src.digest import charts, refs
from src.digest.claims import jekyll_syntax
from tests.digest_v4_fixture import ARTICLES, DAYS, v4_pack

PACK = v4_pack()


def tok(*pairs):
    """A token with explicit (key, number) pairs."""
    anchors = ", ".join(f'<a href="#digest-ref-{k}">{n}</a>' for k, n in pairs)
    return f'<sup class="digest-ref">{anchors}</sup>'


def post(prose, nav=True, sources=True):
    parts = ["Intro.", prose]
    if nav:
        parts.append("<!-- digest-nav -->\n<!-- /digest-nav -->")
    if sources:
        parts.append("## Sources\n\n<!-- digest-refs -->\n<!-- /digest-refs -->")
    return "\n\n".join(parts) + "\n"


def block(text, name):
    m = re.search(rf"<!-- digest-{name} -->\n(.*?)\n<!-- /digest-{name} -->", text, re.DOTALL)
    return m.group(1) if m else None


class TestKeys:
    def test_window_articles_are_a_keys_in_pack_order(self):
        keys = refs.citation_keys(PACK)
        assert [k for k in keys if k.startswith("a")] == ["a1", "a2", "a3", "a4"]
        assert [keys[f"a{i + 1}"]["url"] for i in range(4)] == [a["url"] for a in ARTICLES]
        assert keys["a2"]["source"] == "Times of India" and keys["a2"]["date"] == "2026-11-25"

    def test_a_positive_item_in_the_window_reuses_its_article_key(self):
        assert [k for k in refs.citation_keys(PACK) if k.startswith("p")] == []
        assert refs.keys_by_article(PACK)["art-4"] == "a4"

    def test_fallback_items_get_one_p_key_per_article(self):
        pack = v4_pack(fallback=True)
        keys = refs.citation_keys(pack)
        assert [k for k in keys if k.startswith("p")] == ["p1"]
        assert keys["p1"]["url"] == "https://example.com/old-1" and keys["p1"]["source"] is None
        assert refs.keys_by_article(pack)["old-1"] == "p1"

    def test_window_brands_are_the_brand_items_keys_alphabetical(self):
        assert refs.window_brands(PACK, DAYS) == ["Adidas", "Nike", "Under Armour"]
        with pytest.raises(refs.RefsError):
            refs.window_brands(PACK, 30)


class TestFill:
    def test_numbers_follow_first_citation_and_a_key_is_listed_once(self):
        text, missing = refs.fill(post(f"A.{tok(('a3', 9))} B.{tok(('a1', 0), ('a3', 0))} C.{tok(('a1', 5))}"), PACK, DAYS)
        assert missing == []
        assert f"A.{tok(('a3', 1))} B.{tok(('a1', 2), ('a3', 1))} C.{tok(('a1', 2))}" in text
        ids = re.findall(r'<li id="digest-ref-(a\d)"', block(text, "refs"))
        assert ids == ["a3", "a1"]

    def test_numbers_follow_the_first_citation_not_the_last(self):
        text, _ = refs.fill(post(f"A.{tok(('a1', 0))} B.{tok(('a2', 0))} C.{tok(('a1', 0))}"), PACK, DAYS)
        assert f"A.{tok(('a1', 1))} B.{tok(('a2', 2))} C.{tok(('a1', 1))}" in text
        assert re.findall(r'<li id="digest-ref-(a\d)"', block(text, "refs")) == ["a1", "a2"]

    @pytest.mark.parametrize("url", [
        "javascript:alert(document.cookie)", "data:text/html,x", "https://example.com/a b",
        'https://example.com/"onmouseover=x', "https://example.com/\nx", "ftp://example.com/a",
    ])
    def test_an_article_url_that_is_not_a_plain_http_link_is_refused(self, url):
        articles = [dict(a) for a in ARTICLES]
        articles[0]["url"] = url
        pack = v4_pack(articles=articles)
        with pytest.raises(refs.RefsError, match="not an http"):
            refs.fill(post(f"A.{tok(('a1', 0))}"), pack, DAYS)
        assert any("not an http" in f for f in refs.verify(post(f"A.{tok(('a1', 0))}"), pack, DAYS))

    def test_a_renumber_that_changes_a_tokens_length_leaves_later_tokens_in_place(self):
        # "12" becomes "1" and "3" becomes "2": each replacement shortens the text, so splicing front
        # to back with the original offsets would cut later tokens at the wrong place
        source = post(f"A {tok(('a2', 12))} B {tok(('a1', 3))} end")
        text, _ = refs.fill(source, PACK, DAYS)
        assert f"A {tok(('a2', 1))} B {tok(('a1', 2))} end" in text
        assert refs.verify(text, PACK, DAYS) == []

    def test_a_source_line_holds_the_linked_title_source_and_date(self):
        text, _ = refs.fill(post(f"A.{tok(('a2', 0))}"), PACK, DAYS)
        assert block(text, "refs").split("\n")[1] == (
            '<li id="digest-ref-a2" style="scroll-margin-top: 66px">'
            '<a href="https://example.com/story-2?a=1&amp;b=2">Former manager wins verdict</a> · Times of India · Nov 25</li>'
        )

    def test_a_source_with_no_name_or_date_leaves_them_out(self):
        text, _ = refs.fill(post(f"A.{tok(('a4', 0))}"), PACK, DAYS)
        assert block(text, "refs").split("\n")[1].endswith("Brands fund courts and recycling</a> · Dec 2</li>")

    def test_the_nav_row_links_each_window_brand(self):
        text, _ = refs.fill(post("A."), PACK, DAYS)
        assert block(text, "nav") == (
            '<nav class="digest-brands" aria-label="Brands in this issue">Brands in this issue: '
            '<a href="#digest-brand-adidas">Adidas</a> · <a href="#digest-brand-nike">Nike</a> · '
            '<a href="#digest-brand-under-armour">Under Armour</a></nav>'
        )

    def test_no_citation_writes_an_empty_list(self):
        text, _ = refs.fill(post("A."), PACK, DAYS)
        assert block(text, "refs") == '<ol class="digest-refs">\n</ol>'

    def test_fill_is_idempotent_and_changes_nothing_else(self):
        source = post(f"A.{tok(('a2', 0))} B.{tok(('a1', 0))}")
        once, _ = refs.fill(source, PACK, DAYS)
        assert refs.fill(once, PACK, DAYS)[0] == once
        assert refs.verify(once, PACK, DAYS) == []
        def outside(t):
            t = re.sub(r'<sup class="digest-ref">.*?</sup>', "", t)
            return re.sub(r"(<!-- digest-(refs|nav) -->\n).*?(<!-- /digest-\2 -->)", r"\1\3", t, flags=re.DOTALL)

        assert outside(once) == outside(source)

    def test_a_removed_citation_renumbers_and_drops_its_source(self):
        once, _ = refs.fill(post(f"A.{tok(('a2', 0))} B.{tok(('a1', 0))}"), PACK, DAYS)
        edited = once.replace("A." + tok(("a2", 1)), "A.")
        assert refs.verify(edited, PACK, DAYS)
        again, _ = refs.fill(edited, PACK, DAYS)
        assert f"B.{tok(('a1', 1))}" in again
        assert re.findall(r'<li id="digest-ref-(a\d)"', block(again, "refs")) == ["a1"]

    def test_tokens_in_comments_and_chart_blocks_are_not_prose(self):
        source = post(
            f"<!-- OWNER NOTE: {tok(('a4', 0))} -->\n\nA.{tok(('a1', 0))}\n\n"
            f"<!-- digest-chart: funnel -->\n{tok(('a3', 0))}\n<!-- /digest-chart -->"
        )
        text, _ = refs.fill(source, PACK, DAYS)
        assert f"<!-- OWNER NOTE: {tok(('a4', 0))} -->" in text
        assert f"\n{tok(('a3', 0))}\n" in text
        assert re.findall(r'<li id="digest-ref-(a\d)"', block(text, "refs")) == ["a1"]

    def test_missing_markers_are_reported_not_invented(self):
        text, missing = refs.fill(post(f"A.{tok(('a1', 0))}", nav=False), PACK, DAYS)
        assert missing == ["nav"] and "<!-- digest-nav -->" not in text

    @pytest.mark.parametrize("prose,reason", [
        (f"A.{tok(('a9', 0))}", "a9 is not in the pack"),
        ('A.<sup class="digest-ref"><a href="#digest-ref-a1">x</a></sup>', "not a well-formed token"),
        ('A.<a href="#digest-ref-a1">1</a>', "not a well-formed token"),
        ('A.<sup class="digest-ref"><a href="#digest-ref-a1">1</a>,<a href="#digest-ref-a2">2</a></sup>', "not a well-formed token"),
    ])
    def test_malformed_or_unknown_citations_are_refused(self, prose, reason):
        with pytest.raises(refs.RefsError, match=reason):
            refs.fill(post(prose), PACK, DAYS)
        assert any(reason in f for f in refs.verify(post(prose), PACK, DAYS))

    @pytest.mark.parametrize("text,reason", [
        ("A.\n<!-- digest-refs -->\n<!-- /digest-refs -->\n", "blank line before"),
        ("A.\n\n<!-- digest-refs -->\n<!-- /digest-refs -->\nB.\n", "blank line after"),
        ("A.\n\n<!-- digest-refs -->\nx\n", "no closing marker"),
        ("A.\n\n<!-- /digest-refs -->\n", "no opening marker"),
        ("A.\n\n<!--digest-refs-->\n", "not in the form"),
        ("<!-- digest-refs -->\n<!-- /digest-refs -->\n\n<!-- digest-refs -->\n<!-- /digest-refs -->\n", "appears twice"),
    ])
    def test_marker_structure_is_checked(self, text, reason):
        _, findings = refs.parse_blocks(text)
        assert any(reason in f for f in findings)
        with pytest.raises(refs.RefsError):
            refs.fill(text, PACK, DAYS)


class TestVerify:
    def _filled(self):
        return refs.fill(post(f"A.{tok(('a2', 0))} B.{tok(('a1', 0))}"), PACK, DAYS)[0]

    def test_a_misnumbered_token_is_a_finding(self):
        text = self._filled().replace(tok(("a1", 2)), tok(("a1", 1)))
        assert any("first citation" in f for f in refs.verify(text, PACK, DAYS))

    @pytest.mark.parametrize("name", ["refs", "nav"])
    def test_an_edited_block_is_a_finding(self, name):
        text = self._filled()
        edited = text.replace(block(text, name), block(text, name).replace("<a href", "<a  href", 1))
        assert any(f"the {name} block does not match" in f for f in refs.verify(edited, PACK, DAYS))

    @pytest.mark.parametrize("name", ["refs", "nav"])
    def test_a_missing_block_is_a_finding(self, name):
        text = post("A.", nav=name != "nav", sources=name != "refs")
        assert any(f"the {name} block has no marker" in f for f in refs.verify(text, PACK, DAYS))


class TestEscaping:
    def test_titles_and_sources_reach_no_liquid_or_html(self):
        text, _ = refs.fill(post(f"A.{tok(('a3', 0))}"), PACK, DAYS)
        line = block(text, "refs").split("\n")[1]
        assert "Retailers let AI &#123;&#123; set &#125;&#125; the price" in line
        assert "Hoodline &lt;News&gt;" in line
        assert "{" not in block(text, "refs") and "}" not in block(text, "refs")
        assert jekyll_syntax(text) == []

    def test_escape_covers_quotes_ampersands_and_braces(self):
        assert refs.escape('a "b" & {% c %}') == "a &quot;b&quot; &amp; &#123;% c %&#125;"


class TestShared:
    def test_charts_use_the_same_slug(self):
        assert charts._slug is refs.slug
        assert refs.slug("brand:Under Armour") == "brand-under-armour"
        assert refs.brand_heading("Arc'teryx") == '<h3 id="digest-brand-arc-teryx">Arc&#x27;teryx</h3>'
        pack = v4_pack(articles=[dict(ARTICLES[0], brands={"Arc'teryx": ARTICLES[0]["brands"]["Adidas"]})],
                       brand_items={"Arc'teryx": []})
        assert refs.brand_headings(pack).fullmatch(refs.brand_heading("Arc'teryx"))
        assert not refs.brand_headings(pack).fullmatch(refs.brand_heading("Adidas"))

    def test_excise_keeps_line_numbers(self):
        text, _ = refs.fill(post(f"A.{tok(('a1', 0))}"), PACK, DAYS)
        cut = refs.excise(text)
        assert cut.count("\n") == text.count("\n")
        assert "digest-refs" not in cut and "digest-nav" not in cut and "<li" not in cut

    def test_placeholders_find_the_render_steps_comments(self):
        text = "<!-- HEADLINE: x -->\n\n<!-- OWNER NOTE: y\n-->\n\nBody.\n"
        assert refs.placeholders(text) == [
            "line 1: the working headline comment is still in the file",
            "line 3: the owner-note scaffold comment is still in the file",
        ]
        assert refs.placeholders("Body with no comment.\n") == []
