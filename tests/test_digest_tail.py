"""The code-written tail of a view-4 digest file (#335, D068): ``postcheck.layout`` compares the file
from ``## Sources`` to its end with ``render.tail_text``, block interiors left to ``refs.verify`` and
the chart check, and ``check_text`` blanks that tail before the claim check, which on view 4 cuts
nothing at a methods footer. No network.

Most cases start from the clean post ``tests/test_digest_sections.py`` builds from the v4 fixture,
rendered under ``test_digest_render.PROMPT`` (v0.3.0), the prompt its methods footer names; a few
build their own text or pack, as each says.
"""

import copy
import re

import pytest

from src.digest import refs
from src.digest.draft import COLLECTION_SENTENCE, load_prompt, methods_footer
from src.digest.postcheck import check_text, layout
from src.digest.render import tail_text
from tests.digest_v4_fixture import DAYS, v4_pack
from tests.test_digest_changes import rehash
from tests.test_digest_issue import digest_issue
from tests.test_digest_render import PROMPT, working_copy
from tests.test_digest_sections import _files, edit, has, post

FOOTER = methods_footer(v4_pack(), PROMPT, DAYS)
WEEKLY_HEADING = re.search(r"^## The last \d+ weeks?$", tail_text(v4_pack(), DAYS, PROMPT), re.MULTILINE).group(0)


def checked(text, prompt=PROMPT, pack=None):
    return check_text(text, pack or v4_pack(), DAYS, prompt=prompt, post=False)


def findings(text):
    return checked(text).layout


def block(text, name):
    """A whole refs or chart block in ``text``, markers included."""
    if name == "refs":
        return re.search(r"<!-- digest-refs -->\n.*?<!-- /digest-refs -->", text, re.DOTALL).group(0)
    return re.search(r"<!-- digest-chart: weekly -->\n.*?<!-- /digest-chart -->", text, re.DOTALL).group(0)


class TestTheGeneratedTail:
    def test_the_rendered_post_has_the_code_written_tail(self):
        text = post()
        assert text.endswith(FOOTER)
        assert findings(text) == []
        assert checked(text).clean

    def test_render_writes_tail_text(self):
        text = post()
        tail = text[text.index("\n## Sources\n") + 1 :]
        tail = re.sub(r"(<!-- digest-refs -->\n).*?(<!-- /digest-refs -->)", r"\1\2", tail, flags=re.DOTALL)
        tail = re.sub(r"(<!-- digest-chart: weekly -->\n).*?(<!-- /digest-chart -->)", r"\1\2", tail, flags=re.DOTALL)
        assert tail == tail_text(v4_pack(), DAYS, PROMPT)

    def test_render_writes_its_tail_through_tail_text(self, monkeypatch):
        import src.digest.render as render_module

        real = render_module.tail_text
        monkeypatch.setattr(
            render_module, "tail_text", lambda *a: real(*a).replace("_Methods._", "_Methods-sentinel._")
        )
        assert "_Methods-sentinel._" in working_copy()

    def test_one_week_is_singular(self):
        pack = copy.deepcopy(v4_pack())
        pack["trends"][str(DAYS)]["weekly"] = pack["trends"][str(DAYS)]["weekly"][:1]
        pack = rehash(pack)
        assert "\n## The last 1 week\n" in tail_text(pack, DAYS, PROMPT)

    def test_crlf_line_endings_are_read_as_newlines(self):
        assert checked(post().replace("\n", "\r\n")).layout == []

    def test_a_tail_with_an_empty_weekly_pair_is_the_generated_one(self):
        text = post()
        text = text.replace(block(text, "weekly"), "<!-- digest-chart: weekly -->\n<!-- /digest-chart -->", 1)
        assert findings(text) == []


class TestAfterTheFooter:
    def test_a_link_after_the_footer(self):
        found = findings(post() + "\n[More](https://example.com/more)\n")
        assert has(found, "text '[More](https://example.com/more)' after the methods footer")

    def test_a_reference_definition_after_the_footer(self):
        found = findings(post() + "[x]: https://example.com/x\n")
        assert has(found, "text '[x]: https://example.com/x' after the methods footer")

    def test_a_paragraph_after_a_blank_line(self):
        found = findings(post() + "\nOne more thought.\n")
        assert has(found, "text 'One more thought.' after the methods footer")

    def test_two_footers_at_the_end(self):
        found = findings(post() + "\n" + FOOTER)
        assert found and all("after the methods footer" in f for f in found)

    def test_text_after_the_footer_with_no_final_newline(self):
        found = findings(post() + "tail")
        assert found == [
            f"line {post().count(chr(10)) + 1}: text 'tail' after the methods footer",
            "the file does not end with a newline",
        ]

    def test_more_lines_after_an_edited_footer_than_the_tail_has(self):
        # A replace with more file lines than expected lines: the surplus is after the footer
        found = findings(post()[:-1] + "!\nmore\nstill")
        assert has(found, "the methods footer differs")
        assert has(found, "text 'more' after the methods footer")
        assert has(found, "text 'still' after the methods footer")

    def test_an_edited_last_footer_line_with_no_final_newline(self):
        found = findings(post()[:-1] + "!")
        assert len(found) == 2
        assert "the methods footer differs from the one code writes at character" in found[0]
        assert found[1] == "the file does not end with a newline"

    def test_no_final_newline(self):
        assert findings(post().rstrip("\n")) == [
            "the file does not end with a newline after the methods footer"
        ]

    def test_extra_blank_lines_after_the_footer(self):
        found = findings(post() + "\n\n")
        assert len(found) == 2 and all("a blank line after the methods footer" in f for f in found)


class TestTheFooter:
    def test_an_edited_count(self):
        pack = v4_pack()
        count = str(pack["dedup"]["after"])
        sentence = f"draw on the {count} articles"
        text = edit(post(), sentence, f"draw on the {int(count) + 1} articles")
        found = findings(text)
        assert len(found) == 1 and "the methods footer differs from the one code writes at character" in found[0]
        assert f"{int(count) + 1} articles" in found[0] and f"{count} articles" in found[0]

    def test_an_edited_pack_hash(self):
        short = v4_pack()["content_sha256"][:12]
        found = findings(edit(post(), f"`{short}`", "`000000000000`"))
        assert len(found) == 1 and "the methods footer differs" in found[0]

    def test_a_footer_under_another_prompt_differs(self):
        # The fixture's body was rendered under v0.3.0; checked as a v0.3.1 file its footer names
        # the wrong prompt version
        found = checked(post(), prompt=load_prompt("v0.3.1")).layout
        assert len(found) == 1 and "the methods footer differs" in found[0]

    def test_a_trailing_space_on_the_footer_is_quoted(self):
        k = len(FOOTER.rstrip("\n").split("\n")[-1]) + 1
        assert findings(post()[:-1] + " \n") == [
            f"line {post().count(chr(10))}: the methods footer differs from the one code writes at character {k}: "
            "' ' where code writes the end of the line"
        ]

    def test_a_truncated_footer_names_the_end_of_the_line(self):
        found = findings(post()[:-30])
        assert len(found) == 2
        assert found[0].endswith("the end of the line where code writes 'ortswear-esg-news-classifier)'")
        assert found[1] == "the file does not end with a newline"

    def test_the_footer_names_the_fp_pre_filter(self):
        # Owner, #335: the labeling pipeline's first stage is stated in the view-4 footer
        sentence = (
            "Before a language model reads an article, a machine-learning classifier filters out articles "
            "that use a brand's name for something else, such as the animal for Puma, or mention the brand "
            "only in passing."
        )
        assert sentence in FOOTER
        assert sentence not in methods_footer(v4_pack(), load_prompt("v0.2.3"), DAYS)

    def test_the_footer_describes_collection_without_brand_name_queries(self):
        # #395: GDELT is read only from bulk files since 2026-12-19 (#392, #393), so the footer, in
        # every view, states a collection sentence true of both GDELT methods and points to the
        # collection document
        sentence = (
            "Collection finds articles by brand name in GDELT's news data and NewsData.io's search, not by "
            "ESG keywords. What those sources hold and match is a sample of the coverage, not all of it ([how collection works]("
            "https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/docs/COLLECTION.md))."
        )
        assert COLLECTION_SENTENCE == sentence
        for footer in (FOOTER, methods_footer(v4_pack(), load_prompt("v0.2.3"), DAYS)):
            assert footer.count(sentence) == 1
            assert "brand-name queries" not in footer

    def test_a_missing_footer(self):
        text = post()
        found = findings(text[: text.index("\n---\n\n_Methods._") + 1])
        assert has(found, "the code-written tail's '---' is missing here")
        assert not has(found, "newline")

    def test_an_edited_footer_rule(self):
        found = findings(edit(post(), "\n---\n\n_Methods._", "\n----\n\n_Methods._"))
        assert len(found) == 1 and "the methods footer differs from the one code writes at character 4" in found[0]

    def test_a_missing_tail_reports_no_newline_finding(self):
        text = post()
        found = findings(text[: text.index("## Sources")] + "## Sources\n")
        assert found[0] == "the end of the file: the code-written tail's '<!-- digest-refs -->' is missing here"
        assert not has(found, "newline")


class TestBetweenSourcesAndTheFooter:
    def test_prose_before_the_refs_block(self):
        found = findings(edit(post(), "## Sources\n\n", "## Sources\n\nThese are the sources.\n\n"))
        assert has(found, "'These are the sources.' is not in the code-written tail")

    def test_prose_between_the_refs_block_and_the_weekly_heading(self):
        found = findings(edit(post(), "<!-- /digest-refs -->\n\n", "<!-- /digest-refs -->\n\nSee also the feed.\n\n"))
        assert has(found, "'See also the feed.' is not in the code-written tail")

    def test_an_indented_token_line(self):
        token = refs.token(["a4"], {"a4": 3})
        found = findings(edit(post(), "<!-- /digest-refs -->\n\n", f"<!-- /digest-refs -->\n\n        {token}\n\n"))
        assert has(found, "is not in the code-written tail")

    def test_a_renamed_weekly_heading(self):
        found = findings(edit(post(), WEEKLY_HEADING, "## Weekly totals"))
        assert has(found, f"'## Weekly totals' where the code-written tail has '{WEEKLY_HEADING}'")

    def test_a_wrong_week_count(self):
        found = findings(edit(post(), WEEKLY_HEADING, "## The last 99 weeks"))
        assert has(found, f"'## The last 99 weeks' where the code-written tail has '{WEEKLY_HEADING}'")

    def test_an_extra_blank_line_is_named_as_one(self):
        found = findings(edit(post(), "<!-- /digest-refs -->\n\n", "<!-- /digest-refs -->\n\n\n"))
        assert has(found, "a blank line is not in the code-written tail")
        assert not has(found, "''")

    def test_a_whitespace_line_is_quoted_not_called_blank(self):
        found = findings(edit(post(), "<!-- /digest-refs -->\n\n", "<!-- /digest-refs -->\n \n"))
        assert found == ["line 84: ' ' where the code-written tail has a blank line"]

    def test_a_missing_blank_line_is_named_as_one(self):
        found = findings(edit(post(), "<!-- /digest-chart -->\n\n---\n", "<!-- /digest-chart -->\n---\n"))
        assert found == ["line 93: a blank line of the code-written tail is missing here"]

    def test_a_heading_after_the_chart(self):
        found = findings(edit(post(), "<!-- /digest-chart -->\n\n---\n", "<!-- /digest-chart -->\n\n## Notes\n\n---\n"))
        assert has(found, "'## Notes' is not in the code-written tail")

    def test_the_refs_and_weekly_blocks_swapped(self):
        text = post()
        refs_block, weekly = block(text, "refs"), block(text, "weekly")
        swapped = text.replace(refs_block, "\0", 1).replace(weekly, refs_block, 1).replace("\0", weekly, 1)
        found = findings(swapped)
        # The matcher keeps one block in place and reports the other block's markers and the heading
        assert has(found, "'<!-- digest-refs -->'")
        assert has(found, f"'{WEEKLY_HEADING}'")

    def test_block_contents_are_left_to_the_refs_check(self):
        result = checked(edit(post(), "Times of India", "Times of Indiana"))
        assert result.layout == []
        assert has(result.refs, "the refs block does not match")

    @pytest.mark.parametrize("lookalike", ["## Sources ", " ## Sources", "\x0c## Sources", "## Sources\u00a0"])
    def test_a_sources_lookalike_is_not_the_tail_start(self, lookalike):
        result = checked(edit(post(), "\n## Sources\n", f"\n{lookalike}\n"))
        assert result.layout == []
        assert has(result.result.sections, "'## Sources' heading appears 0 times")
        assert not result.clean

    def test_a_sources_line_in_a_comment_is_not_the_tail_start(self):
        text = edit(post(), "## What the news said\n", "<!--\n## Sources\n-->\n\n## What the news said\n")
        assert checked(text).clean

    def test_sources_twice_is_left_to_the_section_reader(self):
        result = checked(edit(post(), "## Sources\n", "## Sources\n\n## Sources\n"))
        assert result.layout == []
        assert has(result.result.sections, "'## Sources' heading appears 2 times")


class TestTheClaimCheckReadsNoFooterCut:
    def test_an_imitation_footer_above_the_sections_does_not_hide_them(self):
        # Architect B1 (D068 section 3): a footer-like block in the owner's note must not become the
        # point the claim check stops reading at, or every brand section below it goes unread
        text = edit(post(), "## What the news said\n", "A note.\n\n---\n\n_Methods._ x\n\n## What the news said\n")
        text = edit(text, "_Social · positive_", "_Social · negative_")
        result = checked(text)
        assert has(result.result.sections, "the Nike tag line differs from the pack's labels")
        assert any(u.reason == "a methods footer outside the code-written tail" for u in result.result.unparsed)
        assert result.layout == []

    def test_with_no_unique_sources_line_the_real_footer_is_not_called_an_imitation_of_a_tail(self):
        result = checked(edit(post(), "\n## Sources\n", "\n## References\n"))
        assert any(u.reason == "a methods footer outside the code-written tail" for u in result.result.unparsed)
        assert not any("above" in u.reason for u in result.result.unparsed)

    def test_liquid_in_the_generated_tail_is_still_syntax(self):
        # D058: the tail's lines come from an unescaped generator, so LAYOUT (which compares the
        # generator with itself) cannot catch Liquid it wrote; the syntax check reads the tail
        pack = copy.deepcopy(v4_pack())
        pack["provenance"]["prompt_versions"]["versions"] = ["v1.14.0{{ site.x }}$$"]
        pack = rehash(pack)
        result = checked(post(pack), pack=pack)
        assert result.layout == []
        assert {j.token for j in result.result.jekyll_syntax} == {"{{", "$$"}
        assert not result.clean

    def test_text_after_the_footer_is_not_read_by_the_claim_check(self):
        # It is LAYOUT's: the claim check reads a blanked tail, so nothing there is reported twice
        result = checked(post() + "\n[More](https://example.com/more)\n")
        assert result.result.unknown_links == [] and result.result.unparsed == []
        assert result.layout and not result.clean

    def test_an_earlier_view_keeps_its_footer_cut_and_has_no_tail_check(self):
        view3 = load_prompt("v0.2.3")
        assert view3.view == 3
        text = "Prose.\n\n---\n\n*Methods.* Code wrote this.\n\n[More](https://example.com/more)\n"
        result = check_text(text, v4_pack(), DAYS, prompt=view3, post=False)
        assert result.layout == []
        assert result.result.unknown_links == []  # after the last footer: not read on views 1-3

    def test_layout_compares_nothing_without_a_unique_sources_line(self):
        assert layout("No sources here.\n", v4_pack(), DAYS, PROMPT) == []


class TestCheckCommand:
    def test_a_clean_post_prints_no_layout_finding(self, tmp_path, capsys):
        pack = v4_pack()
        path, pack_path = _files(tmp_path, post(pack), pack)
        assert digest_issue.main(["check", "--draft", str(path), "--pack", str(pack_path)]) == 0
        assert "Layout: 0 finding(s)" in capsys.readouterr().out

    def test_a_layout_finding_fails_check_and_is_printed(self, tmp_path, capsys):
        pack = v4_pack()
        path, pack_path = _files(tmp_path, post(pack) + "\nOne more thought.\n", pack)
        assert digest_issue.main(["check", "--draft", str(path), "--pack", str(pack_path)]) == 1
        out = capsys.readouterr().out
        assert "Layout: 2 finding(s)" in out  # the paragraph and the blank line after it
        assert "LAYOUT line" in out and "text 'One more thought.' after the methods footer" in out
