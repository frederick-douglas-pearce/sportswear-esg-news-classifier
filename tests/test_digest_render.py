"""Digest prompt v0.3.0's reader-facing format (#360, D065): view 4, the reply's shape, the render
step, the claim check's citation tokens and the `render`/`refs`/`check` commands. No network.

Expected values are read off the fixture (tests/digest_v4_fixture.py). A few assertions compare
two pieces of code that must agree (the footer with ``methods_footer``, the funnel wording with
``funnel_caption``, a token with ``refs.token``); those are named as such where they appear.
"""

import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.digest import refs
from src.digest.changes import DigestInputError, prompt_view, prompt_view_v4
from src.digest.charts import check_charts, fill as fill_charts, funnel_caption, render_blocks
from src.digest.claims import NOT_NAMING, OK, OTHER_ARTICLE, check_draft, names_brand
from src.digest.draft import (
    DIGEST_PROMPTS_DIR,
    build_request,
    load_prompt,
    methods_footer,
    parse_reply,
    render_draft,
    reply_problem,
)
from src.digest.pack import render_pack
from src.digest.render import render
from src.labeling.messages import ApiReply
from tests.digest_v4_fixture import ARTICLES, DAYS, REPLY, frontmatter, raw_draft, segment, v4_pack
from tests.test_digest_changes import rehash
from tests.test_digest_issue import digest_issue

ROOT = Path(__file__).resolve().parent.parent
PROMPT = load_prompt("v0.3.0")


def working_copy(pack=None, reply=None):
    pack = pack or v4_pack()
    return render(raw_draft(pack, reply), pack, DAYS, PROMPT)


def reply_with(**changes):
    reply = copy.deepcopy(REPLY)
    for path, value in changes.items():
        target = reply
        *parts, last = path.split(".")
        for part in parts:
            target = target[int(part)] if part.isdigit() else target[part]
        target[int(last) if last.isdigit() else last] = value
    return reply


# ---------------------------------------------------------------- view 4


class TestView4:
    def test_articles_carry_keys_in_pack_order_and_no_url_id_or_count(self):
        view = prompt_view_v4(v4_pack(), DAYS)
        assert [a["key"] for a in view["articles"]] == ["a1", "a2", "a3", "a4"]
        assert [a["title"] for a in view["articles"]] == [a["title"] for a in ARTICLES]
        text = json.dumps(view)
        for absent in ("https://", "art-1", "funnel", "esg_share", "tallies", "positive_items", "trends", "dedup", "min_n"):
            assert absent not in text
        assert set(view) == {"window", "brands", "articles"}

    def _brands(self, pack=None):
        return {b["brand"]: b for b in prompt_view_v4(pack or v4_pack(), DAYS)["brands"]}

    def test_brands_are_the_window_brands_with_their_articles(self):
        brands = prompt_view_v4(v4_pack(), DAYS)["brands"]
        assert [b["brand"] for b in brands] == ["Adidas", "Nike", "Under Armour"]
        assert [b["articles"] for b in brands] == [["a1", "a2", "a4"], ["a4"], ["a3"]]

    def test_brands_are_alphabetical_ignoring_case(self):
        items = {"ASICS": [], "adidas-like": [], "Nike": []}
        articles = [dict(copy.deepcopy(ARTICLES[0]), id=f"art-{i}", brands={b: ARTICLES[0]["brands"]["Adidas"]})
                    for i, b in enumerate(items, start=1)]
        pack = v4_pack(articles=articles, brand_items=items)
        pack["story_groups"]["groups"] = []
        assert [b["brand"] for b in prompt_view_v4(rehash(pack), DAYS)["brands"]] == ["adidas-like", "ASICS", "Nike"]

    def test_story_groups_keep_only_members_labeled_for_the_brand(self):
        brands = self._brands()
        # art-2 anchors art-1 (both Adidas); art-3 + art-4 share no brand, so no section sees it
        assert brands["Adidas"]["story_groups"] == [["a2", "a1"]]
        assert brands["Nike"]["story_groups"] == [] and brands["Under Armour"]["story_groups"] == []

    def test_a_group_member_not_labeled_for_the_brand_is_left_out_of_its_group(self):
        pack = v4_pack()
        pack["story_groups"]["groups"] = [
            {"anchor_id": "art-2", "members": [{"id": "art-1", "similarity": 0.8}, {"id": "art-3", "similarity": 0.71}]}]
        brands = self._brands(rehash(pack))
        assert brands["Adidas"]["story_groups"] == [["a2", "a1"]]
        assert brands["Under Armour"]["story_groups"] == []

    def test_description_and_lede_are_marked_per_brand_as_the_quote_check_marks(self):
        articles = prompt_view_v4(v4_pack(), DAYS)["articles"]
        a1, a2, a3, a4 = articles
        assert a1["description"] == {"text": ARTICLES[0]["description"], "names_brand": {"Adidas": True}}
        assert a2["description"] is None
        assert a2["lede"] == {"text": "The company said it disagreed with the verdict.", "names_brand": {"Adidas": False}}
        assert a3["description"]["names_brand"] == {"Under Armour": True}
        assert a4["description"]["names_brand"] == {"Adidas": False, "Nike": True} and a4["lede"] is None
        for article, source in zip(articles, ARTICLES):
            for field in ("description", "lede"):
                if source[field] is not None:
                    for brand, flag in article[field]["names_brand"].items():
                        assert flag == (names_brand(source[field], brand) is not None)

    def test_excerpts_are_marked_as_view_3_marks_them(self):
        adidas = prompt_view_v4(v4_pack(), DAYS)["articles"][0]["brands"]["Adidas"]["social"]
        assert adidas == {"sentiment": "negative", "excerpts": [
            {"text": ARTICLES[0]["brands"]["Adidas"]["social"]["excerpts"][0], "names_brand": True},
            {"text": "The sportswear company denied the claims.", "names_brand": False},
        ]}

    @pytest.mark.parametrize("version", ["1.0", "1.1"])
    def test_a_pack_before_1_2_is_refused(self, version):
        with pytest.raises(DigestInputError, match="view 4 reads pack schema"):
            prompt_view_v4(v4_pack(version=version), DAYS)

    def test_a_pack_whose_articles_and_brand_items_disagree_is_refused(self):
        items = {k: v for k, v in v4_pack()["trends"][str(DAYS)]["brand_items"].items() if k != "Nike"}
        with pytest.raises(DigestInputError, match="disagrees with itself"):
            prompt_view_v4(v4_pack(brand_items=items), DAYS)

    def test_a_1_3_pack_sends_view_4_what_its_1_2_pack_sends(self):
        # View 4 sends no funnel, so 1.3's section never reaches it (#420, D080)
        pack = v4_pack(version="1.3")
        pack["funnel"]["skips_outside_judged"] = {"no_verdict": 1}
        assert prompt_view_v4(rehash(pack), DAYS) == prompt_view_v4(v4_pack(), DAYS)

    def test_views_1_to_3_drop_the_1_3_funnel_section(self):
        pack = v4_pack(version="1.3")
        pack["funnel"]["skips_outside_judged"] = {"no_verdict": 1}
        assert prompt_view(pack, DAYS)["funnel"] == prompt_view(v4_pack(), DAYS)["funnel"]

    def test_views_1_to_3_drop_the_1_2_article_fields(self):
        for article in prompt_view(v4_pack(), DAYS)["articles"]:
            assert "description" not in article and "lede" not in article

    def test_a_1_2_pack_sends_v0_2_3_what_it_sends_without_the_fields(self):
        pack = v4_pack()
        stripped = copy.deepcopy(pack)
        for article in stripped["articles"]:
            del article["description"], article["lede"]
        stripped = rehash(stripped)
        v023 = load_prompt("v0.2.3")
        assert build_request(v023, pack, None, DAYS) == build_request(v023, stripped, None, DAYS)


# request_sha256 of v0.3.0 over v4_pack(), taken after reading the view and the request against the
# fixture by hand; a change to what v0.3.0 sends, by its files or by view 4's code, fails here
GOLDEN_V030 = "7a7abf03a88b38e2136859fbd3933abce21b6fda92a5f461df865afe2d00979f"
# v0.3.1 over the same fixture: v0.3.0's request with only the system prompt changed
# (test_v0_3_1_changes_only_v0_3_0s_system_prompt pins that)
GOLDEN_V031 = "7cd977ad6c77d8b7b550c1e69f1cadae5dba8e097c20505523895d18f300d304"


class TestPrompt:
    def test_v0_3_0_is_a_view_4_version_with_v0_2_3s_settings_superseded_by_v0_3_1(self):
        old = load_prompt("v0.2.3")
        assert (PROMPT.view, PROMPT.model, PROMPT.max_tokens, PROMPT.effort) == (4, old.model, old.max_tokens, old.effort)
        registry = json.loads((DIGEST_PROMPTS_DIR / "registry.json").read_text())
        # v0.3.1 promoted by the owner under #361 (D067)
        assert registry["production"] == "v0.3.1"
        assert {v: registry["versions"][v]["tags"]["status"] for v in ("v0.2.3", "v0.3.0", "v0.3.1")} == {
            "v0.2.3": "superseded", "v0.3.0": "superseded", "v0.3.1": "production"}
        assert [v for v, e in registry["versions"].items() if e["tags"]["status"] == "production"] == ["v0.3.1"]

    def test_v0_3_1_changes_only_v0_3_0s_system_prompt(self):
        # #360 PR2: a revision after the eval is a new version (D053 §4); its view, reply schema,
        # user template and model settings are v0.3.0's, so the drafts compare rule for rule
        old_dir, new_dir = DIGEST_PROMPTS_DIR / "v0.3.0", DIGEST_PROMPTS_DIR / "v0.3.1"
        for name in ("user_prompt.txt", "reply_schema.json"):
            assert (new_dir / name).read_bytes() == (old_dir / name).read_bytes()
        old_config = json.loads((old_dir / "config.json").read_text())
        new_config = json.loads((new_dir / "config.json").read_text())
        assert new_config.pop("version") == "v0.3.1" and old_config.pop("version") == "v0.3.0"
        assert new_config == old_config
        assert (new_dir / "system_prompt.txt").read_text() != (old_dir / "system_prompt.txt").read_text()
        new = load_prompt("v0.3.1")
        assert (new.view, new.model, new.max_tokens, new.effort) == (PROMPT.view, PROMPT.model, PROMPT.max_tokens, PROMPT.effort)

    def test_golden_request_sha_v0_3_1(self):
        from src.digest.draft import request_sha256

        assert request_sha256(build_request(load_prompt("v0.3.1"), v4_pack(), None, DAYS)) == GOLDEN_V031

    def test_the_request_sends_the_schema_as_structured_output(self):
        request = build_request(PROMPT, v4_pack(), None, DAYS)
        schema = json.loads((DIGEST_PROMPTS_DIR / "v0.3.0" / "reply_schema.json").read_text())
        assert request["extra_body"]["output_config"]["format"] == {"type": "json_schema", "schema": schema}
        assert request["extra_body"]["output_config"]["effort"] == "medium"
        user = request["messages"][0]["content"]
        assert json.loads(user.split("<issue>\n", 1)[1].split("\n</issue>", 1)[0]) == prompt_view_v4(v4_pack(), DAYS)

    def test_golden_request_sha(self):
        from src.digest.draft import request_sha256

        assert request_sha256(build_request(PROMPT, v4_pack(), None, DAYS)) == GOLDEN_V030

    def test_the_previous_pack_does_not_change_the_request(self):
        pack = v4_pack()
        previous = rehash({**copy.deepcopy(pack), "window": {"start": "2026-11-09", "end": "2026-11-22", "days": 14}})
        assert build_request(PROMPT, pack, previous, DAYS) == build_request(PROMPT, pack, None, DAYS)

    def test_the_schema_is_closed_at_every_level(self):
        schema = json.loads((DIGEST_PROMPTS_DIR / "v0.3.0" / "reply_schema.json").read_text())

        def objects(node):
            if isinstance(node, dict):
                if node.get("type") == "object":
                    yield node
                for value in node.values():
                    yield from objects(value)

        found = list(objects(schema))
        assert len(found) == 4
        for node in found:
            assert node["additionalProperties"] is False and set(node["required"]) == set(node["properties"])

    def _version(self, tmp_path, schema=True, view=4):
        dst = tmp_path / "prompts"
        shutil.copytree(DIGEST_PROMPTS_DIR, dst)
        config_path = dst / "v0.3.0" / "config.json"
        config = json.loads(config_path.read_text())
        config["view"] = view
        if view != 4:
            config["share_min_labeled"] = 3
        if not schema:
            del config["reply_schema_file"]
        config_path.write_text(json.dumps(config))
        return dst

    def test_a_view_4_version_without_a_schema_is_refused(self, tmp_path):
        with pytest.raises(DigestInputError, match="names no reply_schema_file"):
            load_prompt("v0.3.0", self._version(tmp_path, schema=False))

    def test_a_schema_on_another_view_is_refused(self, tmp_path):
        with pytest.raises(DigestInputError, match="only view 4 takes one"):
            load_prompt("v0.3.0", self._version(tmp_path, view=3))

    def test_the_template_placeholders_are_the_declared_variables(self):
        import string

        found = {name for _, name, _, _ in string.Formatter().parse(PROMPT.user_template) if name}
        assert found == set(PROMPT.user_variables) == {"window_start", "window_end", "issue_json"}


# ---------------------------------------------------------------- the reply


def _reply(text, stop="end_turn"):
    return ApiReply(text=text, input_tokens=1, output_tokens=1, stop_reason=stop)


class TestReply:
    def test_a_reply_of_the_schemas_shape_passes(self):
        assert parse_reply(json.dumps(REPLY)) == REPLY
        assert reply_problem(_reply(json.dumps(REPLY)), PROMPT) is None

    @pytest.mark.parametrize("bad,reason", [
        ("not json", "not JSON"),
        (json.dumps({**REPLY, "extra": 1}), "reply reply has"),
        (json.dumps({"headline": "x"}), "reply reply has"),
        (json.dumps(reply_with(**{"brands.0.paragraphs": []})), "has no paragraphs"),
        (json.dumps(reply_with(**{"brands.0.paragraphs.0.segments": []})), "paragraph with no segments"),
        (json.dumps(reply_with(**{"brands.0.paragraphs.0.segments.0.cites": "a1"})), "not a list of strings"),
        (json.dumps(reply_with(**{"brands.0.paragraphs.0.segments.0.cites": [1]})), "not a list of strings"),
        (json.dumps(reply_with(**{"brands.0.paragraphs.0.segments.0.text": None})), "text is not a string"),
        (json.dumps(reply_with(**{"brands.0.brand": 3})), "brand name is not a string"),
        (json.dumps(reply_with(headline=["x"])), "headline is not a string"),
        (json.dumps([]), "reply reply has list"),
    ])
    def test_a_reply_of_another_shape_is_a_problem(self, bad, reason):
        problem = reply_problem(_reply(bad), PROMPT)
        assert problem is not None and reason in problem

    def test_a_version_without_a_schema_does_not_parse_json(self):
        assert reply_problem(_reply("Plain markdown."), load_prompt("v0.2.3")) is None

    def test_the_raw_draft_holds_the_reply_byte_for_byte_with_no_footer(self):
        pack = v4_pack()
        text = " " + json.dumps(REPLY) + "\n\n"
        raw = render_draft(frontmatter(pack), text, None)
        from src.digest.draft import draft_body

        assert draft_body(raw) == text and "Methods" not in raw


# ---------------------------------------------------------------- render


def _sections(text):
    return [line for line in text.split("\n") if line.startswith(("## ", "<h3 ", "<!-- digest-", "<!-- HEADLINE", "<!-- OWNER", "---", "_Methods"))]


class TestRender:
    def test_the_post_body_is_in_d062s_order(self):
        text = working_copy()
        body = text.split("\n---\n", 1)[1]
        assert _sections(body) == [
            "<!-- HEADLINE: A jury verdict and AI pricing lead the fortnight -->",
            "<!-- OWNER NOTE: write a short first-person note here, in a measured tone,",
            "<!-- digest-chart: funnel -->",
            "<!-- digest-nav -->",
            "## What the news said",
            '<h3 id="digest-brand-adidas">Adidas</h3>',
            "<!-- digest-chart: brand:Adidas -->",
            '<h3 id="digest-brand-nike">Nike</h3>',
            "<!-- digest-chart: brand:Nike -->",
            '<h3 id="digest-brand-under-armour">Under Armour</h3>',
            "<!-- digest-chart: brand:Under Armour -->",
            "## Sources",
            "<!-- digest-refs -->",
            "## The last 13 weeks",
            "<!-- digest-chart: weekly -->",
            "---",
            "_Methods._ " + funnel_caption(v4_pack()) + text.split(funnel_caption(v4_pack()), 1)[1].split("\n")[0],
        ]
        assert text.startswith(raw_draft(v4_pack())[: raw_draft(v4_pack()).index("\n---\n", 4) + 5] + "\n")
        assert text.endswith(methods_footer(v4_pack(), PROMPT, DAYS))

    def test_brands_are_written_alphabetically_whatever_the_reply_order(self):
        reply = copy.deepcopy(REPLY)
        reply["brands"].reverse()
        assert working_copy(reply=reply) == working_copy()

    def test_each_brands_tags_are_its_window_labels(self):
        text = working_copy()
        assert '<h3 id="digest-brand-adidas">Adidas</h3>\n\n_Environmental · mixed, Social · negative, Governance · negative_\n' in text
        assert "\n_Digital · neutral_\n" in text and "\n_Social · positive_\n" in text

    def test_segments_carry_their_tokens_numbered_by_first_citation(self):
        text = working_copy()
        assert (
            'A jury in Oregon ruled against Adidas in a case a former manager brought.<sup class="digest-ref"><a href="#digest-ref-a2">1</a>, '
            '<a href="#digest-ref-a1">2</a></sup> "Jurors found Adidas America responsible for a hostile work environment."'
            '<sup class="digest-ref"><a href="#digest-ref-a1">2</a></sup>\n'
        ) in text
        assert re.findall(r'<li id="digest-ref-(a\d)"', text) == ["a2", "a1", "a4", "a3"]

    def test_a_segment_with_text_and_no_cites_is_refused(self):
        # #360 PR2: v0.3.1's 10-22 draft returned a sentence with "cites": []; rendered, it reached
        # the working copy with no citation, and the claim check never sees whether a segment is
        # cited (it matches a quote against every token in its paragraph)
        reply = reply_with(**{"brands.1.paragraphs.0.segments": [
            segment("Nike funded courts.", "a4"), segment(" Nike said so.")]})
        with pytest.raises(DigestInputError, match="Nike: a segment cites no article: ' Nike said so.'"):
            working_copy(reply=reply)
        lone = reply_with(**{"brands.1.paragraphs.0.segments": [segment("7")]})
        with pytest.raises(DigestInputError, match="a segment cites no article"):
            working_copy(reply=lone)
        # Every segment of every paragraph of every brand: an uncited segment ahead of a cited one,
        # in a brand's second paragraph, and in the last brand (a check of the last segment only,
        # of the first paragraph only, or of the first brands only would pass the cases above)
        for path, segments, refused in [
            ("brands.0.paragraphs.1.segments",
             [segment("Adidas said so."), segment(" Adidas also appeared in a recycling story.", "a4")],
             "Adidas: a segment cites no article: 'Adidas said so.'"),
            ("brands.2.paragraphs.0.segments",
             [segment("Under Armour said so."), segment(" It uses AI pricing software.", "a3")],
             "Under Armour: a segment cites no article: 'Under Armour said so.'"),
        ]:
            with pytest.raises(DigestInputError, match=re.escape(refused)):
                working_copy(reply=reply_with(**{path: segments}))

    def test_an_uncited_segment_with_no_letter_or_digit_has_no_token(self):
        # Punctuation after a cited clause adds no statement, so it needs no citation and gets none
        reply = reply_with(**{"brands.1.paragraphs.0.segments": [
            segment("Nike funded courts", "a4"), segment(".")]})
        text = working_copy(reply=reply)
        assert "Nike funded courts" in text and '</a></sup>.\n' in text

    def test_the_working_copy_passes_its_own_checks(self):
        pack = v4_pack()
        text = working_copy(pack)
        assert refs.verify(text, pack, DAYS) == []
        assert check_charts(text, pack, DAYS, post=False) == []
        result = check_draft(refs.excise(text), pack)
        assert result.clean, (result.unknown_links, result.unparsed, result.findings, result.jekyll_syntax)
        assert [q.status for q in result.quotes] == [OK]

    def test_the_owner_note_lists_positive_items_with_tokens(self):
        text = working_copy()
        assert "Positive items in this window:\n- Nike, Social: Brands fund courts and recycling " + refs.token(["a4"]) in text

    def test_fallback_items_are_listed_with_p_keys_and_escaped_titles(self):
        pack = v4_pack(fallback=True)
        text = working_copy(pack)
        assert "None in this window; these are from the 91-day trend window" in text
        assert f"- Puma, Environmental: Puma &#45;&#45; cuts &#123;% waste %&#125; {refs.token(['p1'])}" in text
        from src.digest.claims import jekyll_syntax

        assert jekyll_syntax(text) == []

    def test_no_positive_items_says_so(self):
        pack = v4_pack()
        pack["positive_items"]["items"] = []
        assert "The pack lists no positive items" in working_copy(rehash(pack))

    @pytest.mark.parametrize("change,reason", [
        ({"brands": REPLY["brands"][:2]}, "are not the window's"),
        ({"brands": REPLY["brands"] + [{"brand": "Puma", "paragraphs": [{"segments": [segment("x")]}]}]}, "are not the window's"),
        ({"brands": REPLY["brands"] + [REPLY["brands"][0]]}, "a brand twice"),
        ({"brands.0.paragraphs.0.segments.0.cites": ["a9"]}, r"\['a9'\] are not in the pack"),
        ({"brands.0.paragraphs.0.segments.0.text": "Line one.\nLine two."}, "line break"),
        ({"brands.0.paragraphs.0.segments.0.text": "A --> B"}, "HTML comment marker"),
        ({"headline": "Costs top $1 million"}, "dollar sign"),
        ({"headline": "Two\nlines"}, "line break"),
        ({"brands.0.paragraphs.0.segments.0.text": 'Adidas <img src="x" onerror="y">'}, r"markup \('<i'\)"),
        ({"brands.0.paragraphs.0.segments.0.text": "Adidas </p> lost"}, r"markup \('</'\)"),
        ({"brands.0.paragraphs.0.segments.0.text": "Adidas {{ site.x }} lost"}, r"markup \('\{\{'\)"),
        ({"brands.0.paragraphs.0.segments.0.text": "Adidas {% include x %}"}, r"markup \('\{%'\)"),
        ({"brands.0.paragraphs.0.segments.0.text": "Adidas lost{: .x}"}, r"markup \('\{:'\)"),
        ({"brands.0.paragraphs.0.segments.0.text": "Adidas $$x$$"}, r"markup \('\$\$'\)"),
        ({"headline": "A <b>bold</b> fortnight"}, "the headline holds markup"),
        ({"brands.1.paragraphs.0.segments": [segment("Nike funded courts. <"), segment("!--"), segment("> <"),
                                              segment("img src=x onerror=alert(1)> --"), segment(">", "a4")]},
         "a paragraph holds an HTML comment marker"),
        ({"brands.1.paragraphs.0.segments": [segment("Nike <"), segment("img src=x>", "a4")]}, r"a paragraph holds markup \('<i'\)"),
        ({"brands.1.paragraphs.0.segments": [segment("Nike {"), segment("{ site.x }} funded courts.", "a4")]},
         r"a paragraph holds markup \('\{\{'\)"),
        ({"brands.1.paragraphs.0.segments": [segment("Nike $"), segment("$x courts.", "a4")]}, r"a paragraph holds markup \('\$\$'\)"),
        ({"headline": "Jury rules --!> Nike"}, "double hyphen"),
        ({"brands.0.paragraphs.0.segments": [segment(""), segment("# Nike heading")]}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments": [segment(" ")]}, "has no text"),
        ({"brands.0.paragraphs.0.segments": [segment(" ", "a1")]}, "has no text"),
        ({"brands.0.paragraphs.0.segments": [segment("", "a1"), segment(" ", "a2")]}, "has no text"),
        ({"brands.0.paragraphs.0.segments": [segment("\u200b", "a1")]}, "has no text"),
        ({"brands.0.paragraphs.0.segments": [segment("\ufeff\u2060\u00ad. ,", "a1")]}, "has no text"),
        ({"brands.0.paragraphs.0.segments.0.text": "```"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": "~~~ python"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments": [segment("---")]}, "has no text|Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": "* * *"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments": [segment("_ _ _")]}, "has no text|Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": "| a | b |"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": ": a definition"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": "# Adidas"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": "- Adidas"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": "> Adidas"}, "Markdown block marker"),
        ({"brands.0.paragraphs.0.segments.0.text": "1. Adidas"}, "Markdown block marker"),
    ])
    def test_a_reply_the_pack_does_not_admit_is_refused(self, change, reason):
        with pytest.raises(DigestInputError, match=reason):
            working_copy(reply=reply_with(**change))

    def test_markup_within_one_segment_is_reported_for_that_segment(self):
        with pytest.raises(DigestInputError, match="Adidas: a segment holds markup"):
            working_copy(reply=reply_with(**{"brands.0.paragraphs.0.segments.0.text": "Adidas <img src=x> lost"}))

    def test_comparisons_and_single_braces_are_plain_text(self):
        reply = reply_with(**{"brands.0.paragraphs.0.segments.0.text": "Sales fell < 5% and {one} brace, 3 > 2."})
        assert "Sales fell < 5% and {one} brace, 3 > 2." in working_copy(reply=reply)

    def test_a_dash_or_colon_inside_a_sentence_is_not_a_block_marker(self):
        reply = reply_with(**{"brands.0.paragraphs.0.segments.0.text": "Adidas -- and its board: a verdict | appeal."})
        assert "Adidas -- and its board: a verdict | appeal." in working_copy(reply=reply)

    def test_a_number_or_dash_inside_a_sentence_is_not_a_block_marker(self):
        reply = reply_with(**{"brands.0.paragraphs.0.segments.0.text": "2026 brought a verdict - and an appeal."})
        assert "2026 brought a verdict - and an appeal." in working_copy(reply=reply)

    def test_render_takes_only_a_view_4_version(self):
        pack = v4_pack()
        with pytest.raises(DigestInputError, match="render takes a view-4 draft"):
            render(raw_draft(pack), pack, DAYS, load_prompt("v0.2.3"))

    def test_the_view_4_footer_states_the_funnel_in_the_charts_words(self):
        footer = methods_footer(v4_pack(), PROMPT, DAYS)
        assert footer.startswith("---\n\n_Methods._ " + funnel_caption(v4_pack()))
        assert "draw on the 6 articles labeled as ESG news" in footer
        assert methods_footer(v4_pack(), load_prompt("v0.2.3"), DAYS).startswith("---\n\n*Methods.* This issue covers")


# ---------------------------------------------------------------- the claim check reads tokens


def _quote_paragraph(*keys):
    return f'Adidas lost the case. "Jurors found Adidas America responsible for a hostile work environment."{refs.token(list(keys))}\n'


class TestClaimsTokens:
    def test_a_quote_whose_token_cites_its_article_passes(self):
        result = check_draft(_quote_paragraph("a1"), v4_pack())
        assert [q.status for q in result.quotes] == [OK] and result.clean

    def test_a_quote_whose_token_cites_another_article_is_flagged(self):
        result = check_draft(_quote_paragraph("a3"), v4_pack())
        assert [q.status for q in result.quotes] == [OTHER_ARTICLE]

    def test_a_quote_of_an_excerpt_not_naming_the_brand_is_flagged(self):
        result = check_draft(f'Adidas faced claims. "The sportswear company denied the claims."{refs.token(["a1"])}\n', v4_pack())
        assert [q.status for q in result.quotes] == [NOT_NAMING]

    def test_an_unknown_key_is_reported_with_the_unknown_links(self):
        result = check_draft(_quote_paragraph("a9"), v4_pack())
        assert "citation a9" in result.unknown_links

    def test_a_multi_key_tokens_later_keys_count_as_linked(self):
        result = check_draft(_quote_paragraph("a3", "a1"), v4_pack())
        assert [q.status for q in result.quotes] == [OK]

    def test_only_the_packs_own_generated_headings_are_masked(self):
        forged = '<h3 id="digest-brand-nike">Nike said "we knowingly used forced labor in every factory" today</h3>\n'
        result = check_draft(forged, v4_pack())
        assert not result.clean and any("<h" in u.reason for u in result.unparsed)
        other_brand = '<h3 id="digest-brand-puma">Puma</h3>\n'  # not a brand the pack's articles name
        assert check_draft(other_brand, v4_pack()).unparsed

    def test_a_generated_heading_inside_a_prose_line_is_not_masked(self):
        result = check_draft(f'Nike did a thing {refs.brand_heading("Nike")} today.\n', v4_pack())
        assert not result.clean and any("<h" in u.reason for u in result.unparsed)

    def test_tokens_and_headings_are_not_residue_but_other_html_is(self):
        text = f'{refs.brand_heading("Adidas")}\n\nAdidas lost.{refs.token(["a1", "a2"])}\n\nAdidas <b>lost</b>.\n'
        result = check_draft(text, v4_pack())
        assert [u.text for u in result.unparsed] == ["Adidas <b>lost</b>."]

    def test_a_token_inside_a_quote_does_not_pair_its_attribute_quotes(self):
        text = f'Adidas lost. "Jurors found Adidas America{refs.token(["a1"])} responsible."\n'
        result = check_draft(text, v4_pack())
        assert not [u for u in result.unparsed if "straight double" in u.reason]

    def test_the_underscore_footer_is_recognized_as_the_footer(self):
        text = "Body.\n\n---\n\n_Methods._ [Live feed](https://elsewhere.example/feed)\n"
        assert check_draft(text, v4_pack()).unknown_links == []


# ---------------------------------------------------------------- commands


def _files(tmp_path, pack=None, reply=None):
    pack = pack or v4_pack()
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(render_pack(pack), encoding="utf-8")
    fields = frontmatter(pack)
    fields["digest_pack"] = str(pack_path)
    from src.digest.draft import render_frontmatter

    raw = tmp_path / "draft.raw.md"
    raw.write_text(render_frontmatter(fields) + json.dumps(reply or REPLY), encoding="utf-8")
    return raw, pack_path


class TestCommands:
    def test_render_writes_the_working_copy_and_check_passes(self, tmp_path, capsys):
        raw, pack_path = _files(tmp_path)
        out = tmp_path / "working.md"
        assert digest_issue.main(["render", "--draft", str(raw), "--out", str(out)]) == 0
        assert out.read_text() == working_copy(v4_pack()).replace(
            '"data/digest_packs/drafts/test.json"', json.dumps(str(pack_path)))
        capsys.readouterr()
        assert digest_issue.main(["check", "--draft", str(out)]) == 0
        report = capsys.readouterr().out
        assert "Citations: 0 finding(s)" in report and "Placeholders" not in report

    def test_render_refuses_an_existing_output(self, tmp_path):
        raw, _ = _files(tmp_path)
        out = tmp_path / "working.md"
        out.write_text("keep me")
        assert digest_issue.main(["render", "--draft", str(raw), "--out", str(out)]) == 2
        assert out.read_text() == "keep me"

    def test_render_refuses_a_pack_other_than_the_recorded_one(self, tmp_path):
        raw, _ = _files(tmp_path)
        other = tmp_path / "other.json"
        other.write_text(render_pack(v4_pack(fallback=True)), encoding="utf-8")
        assert digest_issue.main(["render", "--draft", str(raw), "--out", str(tmp_path / "w.md"), "--pack", str(other)]) == 2

    def test_render_refuses_a_reply_the_pack_does_not_admit(self, tmp_path, capsys):
        raw, _ = _files(tmp_path, reply=reply_with(**{"brands.0.paragraphs.0.segments.0.cites": ["a9"]}))
        assert digest_issue.main(["render", "--draft", str(raw), "--out", str(tmp_path / "w.md")]) == 2
        assert "a9" in capsys.readouterr().err and not (tmp_path / "w.md").exists()

    def test_check_refuses_a_raw_view_4_draft(self, tmp_path, capsys):
        raw, _ = _files(tmp_path)
        assert digest_issue.main(["check", "--draft", str(raw)]) == 2
        assert "render" in capsys.readouterr().err

    def test_refs_write_renumbers_after_an_edit_and_check_reports_until_then(self, tmp_path, capsys):
        raw, pack_path = _files(tmp_path)
        out = tmp_path / "working.md"
        digest_issue.main(["render", "--draft", str(raw), "--out", str(out)])
        text = out.read_text()
        # The first citation of a2 goes, so a1 becomes 1 and a2 leaves the Sources list
        edited = text.replace(refs.token(["a2", "a1"], {"a2": 1, "a1": 2}), refs.token(["a1"], {"a1": 2}))
        assert edited != text
        out.write_text(edited)
        capsys.readouterr()
        assert digest_issue.main(["check", "--draft", str(out)]) == 1
        assert "REFS" in capsys.readouterr().out
        assert digest_issue.main(["refs", "--pack", str(pack_path), "--post", str(out), "--write"]) == 0
        assert 'id="digest-ref-a2"' not in out.read_text()
        assert refs.token(["a1"], {"a1": 1}) in out.read_text()
        assert digest_issue.main(["check", "--draft", str(out)]) == 0
        assert digest_issue.main(["refs", "--pack", str(pack_path), "--post", str(out)]) == 0

    def test_refs_write_refuses_an_unknown_key(self, tmp_path):
        raw, pack_path = _files(tmp_path)
        out = tmp_path / "working.md"
        digest_issue.main(["render", "--draft", str(raw), "--out", str(out)])
        before = out.read_text().replace("digest-ref-a3", "digest-ref-a9")
        out.write_text(before)
        assert digest_issue.main(["refs", "--pack", str(pack_path), "--post", str(out), "--write"]) == 2
        assert out.read_text() == before

    def test_refs_refuses_a_pack_other_than_the_recorded_one(self, tmp_path):
        raw, _ = _files(tmp_path)
        out = tmp_path / "working.md"
        digest_issue.main(["render", "--draft", str(raw), "--out", str(out)])
        before = out.read_text()
        other = tmp_path / "other.json"
        other.write_text(render_pack(v4_pack(fallback=True)), encoding="utf-8")
        assert digest_issue.main(["refs", "--pack", str(other), "--post", str(out), "--write"]) == 2
        assert out.read_text() == before

    def test_refs_write_goes_through_the_atomic_writer(self, tmp_path, monkeypatch):
        raw, pack_path = _files(tmp_path)
        out = tmp_path / "working.md"
        digest_issue.main(["render", "--draft", str(raw), "--out", str(out)])
        out.write_text(out.read_text().replace(refs.token(["a2", "a1"], {"a2": 1, "a1": 2}), refs.token(["a1"], {"a1": 2})))
        calls = []
        monkeypatch.setattr(digest_issue, "write_atomic", lambda path, text: calls.append(path))
        before = out.read_text()
        assert digest_issue.main(["refs", "--pack", str(pack_path), "--post", str(out), "--write"]) == 0
        assert calls == [out] and out.read_text() == before  # only the atomic writer writes

    def test_refs_write_refuses_a_symlinked_post(self, tmp_path, capsys):
        raw, pack_path = _files(tmp_path)
        out = tmp_path / "working.md"
        digest_issue.main(["render", "--draft", str(raw), "--out", str(out)])
        out.write_text(out.read_text().replace(refs.token(["a2", "a1"], {"a2": 1, "a1": 2}), refs.token(["a1"], {"a1": 2})))
        link = tmp_path / "link.md"
        link.symlink_to(out)
        assert digest_issue.main(["refs", "--pack", str(pack_path), "--post", str(link), "--write"]) == 2
        assert "only a regular file is written" in capsys.readouterr().err

    def test_a_forged_refs_block_on_an_earlier_view_hides_nothing(self, tmp_path, capsys):
        pack = v4_pack()
        body = "Nike said.\n\n<!-- digest-refs -->\n{{ site.x }} <script>x</script>\n<!-- /digest-refs -->\n"
        post, pack_path = self._post(tmp_path, body, pack, version="v0.2.3")
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        report = capsys.readouterr().out
        assert "REFS line" in report and "not view 4" in report
        assert "SYNTAX" in report and "UNPARSED" in report

    def test_a_citation_token_on_an_earlier_view_is_reported(self, tmp_path, capsys):
        pack = v4_pack()
        body = f'Adidas lost. "Jurors found Adidas America responsible for a hostile work environment."{refs.token(["a1"], {"a1": 1})}\n'
        post, pack_path = self._post(tmp_path, body, pack, version="v0.2.3")
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        report = capsys.readouterr().out
        assert "REFS line" in report and "citation markup (digest-ref)" in report

    def test_a_stray_anchor_on_an_earlier_view_is_reported(self):
        assert refs.markers('Text <a href="#digest-ref-a1">1</a>\n') == [
            "line 1: citation markup (digest-ref) in a file that is not view 4"]
        assert refs.markers("Plain v0.2.3 prose with [a link](https://example.com).\n") == []

    def _post(self, tmp_path, body, pack, version="v0.3.0"):
        pack_path = tmp_path / "pack.json"
        pack_path.write_text(render_pack(pack), encoding="utf-8")
        head = (
            f'---\nlayout: post\ndigest_prompt_version: "{version}"\ndigest_pack_sha256: "{pack["content_sha256"]}"\n'
            f"digest_trend_days: {DAYS}\n---\n\n"
        )
        post = tmp_path / "post.md"
        post.write_text(head + body, encoding="utf-8")
        return post, pack_path

    def test_a_post_keeping_a_placeholder_fails_check(self, tmp_path, capsys):
        pack = v4_pack()
        body = working_copy(pack).split("\n---\n", 1)[1]
        body, _ = fill_charts(body, render_blocks(pack, DAYS))
        post, pack_path = self._post(tmp_path, body, pack)
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        report = capsys.readouterr().out
        assert "PLACEHOLDER line" in report and "working headline" in report and "owner-note scaffold" in report
        cleaned = re.sub(r"<!-- (HEADLINE|OWNER NOTE).*?-->\n\n", "", body, flags=re.DOTALL)
        post.write_text(post.read_text().replace(body, cleaned))
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 0
        assert "Placeholders: 0 finding(s)" in capsys.readouterr().out


# ---------------------------------------------------------------- Prettier


_PRETTIER = ROOT / "node_modules" / ".bin" / "prettier"


@pytest.mark.skipif(not _PRETTIER.exists(), reason="Prettier not installed (npm ci); CI's Prettier job checks posts/ only")
def test_a_rendered_post_body_is_prettier_stable():
    pack = v4_pack(fallback=True)
    body = working_copy(pack).split("\n---\n", 1)[1].lstrip("\n")
    body, _ = fill_charts(body, render_blocks(pack, DAYS))
    out = subprocess.run(
        [str(_PRETTIER), "--stdin-filepath", "posts/_render_fixture.md"],
        input=body, capture_output=True, text=True, cwd=ROOT, check=True,
    ).stdout
    assert out == body


# ---------------------------------------------------------------- the draft script (view 4)


class TestDraftScript:
    """scripts/draft_digest.py under v0.3.0 with a fake client (no network)."""

    def _run(self, tmp_path, text, capsys):
        from tests.test_draft_digest import NOW, _client, _response, draft_digest

        pack_path = tmp_path / "pack.json"
        pack_path.write_text(render_pack(v4_pack()), encoding="utf-8")
        out = tmp_path / "draft.raw.md"
        code = draft_digest.main(
            ["--pack", str(pack_path), "--version", "v0.3.0", "--trend-days", str(DAYS), "--max-cost", "1", "-o", str(out)],
            client_factory=lambda: _client(_response(text)), now=NOW, credentials=lambda: True,
        )
        return code, out, capsys.readouterr()

    def test_a_valid_reply_is_written_byte_for_byte_with_no_footer(self, tmp_path, capsys):
        from src.digest.draft import draft_body

        text = json.dumps(REPLY, indent=1)
        code, out, _ = self._run(tmp_path, text, capsys)
        assert code == 0
        written = out.read_text()
        assert draft_body(written) == text and "Methods" not in written

    def test_with_no_version_the_draft_is_made_under_production(self, tmp_path, capsys):
        from tests.test_draft_digest import NOW, _client, _response, draft_digest
        from src.digest.draft import read_frontmatter

        pack_path = tmp_path / "pack.json"
        pack_path.write_text(render_pack(v4_pack()), encoding="utf-8")
        out = tmp_path / "draft.raw.md"
        code = draft_digest.main(
            ["--pack", str(pack_path), "--trend-days", str(DAYS), "--max-cost", "1", "-o", str(out)],
            client_factory=lambda: _client(_response(json.dumps(REPLY))), now=NOW, credentials=lambda: True,
        )
        assert code == 0 and read_frontmatter(out.read_text())["digest_prompt_version"] == "v0.3.1"

    def _production_draft(self, tmp_path, previous=None):
        from tests.test_draft_digest import NOW, _client, _response, draft_digest

        pack_path = tmp_path / "pack.json"
        pack_path.write_text(render_pack(v4_pack()), encoding="utf-8")
        out = tmp_path / "draft.raw.md"
        argv = ["--pack", str(pack_path), "--trend-days", str(DAYS), "--max-cost", "1", "-o", str(out)]
        if previous is not None:
            prev_path = tmp_path / "previous.json"
            prev_path.write_text(render_pack(previous), encoding="utf-8")
            argv += ["--previous-pack", str(prev_path)]
        client = _client(_response(json.dumps(REPLY)))
        code = draft_digest.main(argv, client_factory=lambda: client, now=NOW, credentials=lambda: True)
        return code, out, client

    def test_an_out_of_order_previous_pack_is_refused_under_view_4(self, tmp_path, capsys):
        # View 4 reads no previous pack; build_request still checks it as the predecessor (#361)
        later = copy.deepcopy(v4_pack())
        later["window"] = {"start": "2026-12-07", "end": "2026-12-20"}
        code, out, client = self._production_draft(tmp_path, previous=rehash(later))
        assert code == 1 and not out.exists()
        client.messages.create.assert_not_called()
        assert "not before the current window's start" in capsys.readouterr().err

    def test_a_production_draft_regenerates_the_same_request(self, tmp_path):
        from tests.test_draft_digest import NOW, _client, _response, draft_digest

        code, out, client = self._production_draft(tmp_path)
        assert code == 0
        first = client.messages.create.call_args.kwargs
        regen = tmp_path / "regen.raw.md"
        again = _client(_response(json.dumps(REPLY)))
        code = draft_digest.main(["--from-draft", str(out), "--max-cost", "1", "-o", str(regen)],
                                 client_factory=lambda: again, now=NOW, credentials=lambda: True)
        assert code == 0 and again.messages.create.call_args.kwargs == first

    def test_write_input_on_a_rendered_production_copy(self, tmp_path):
        code, out, _ = self._production_draft(tmp_path)
        assert code == 0
        copy_path = tmp_path / "working.md"
        assert digest_issue.main(["render", "--draft", str(out), "--out", str(copy_path)]) == 0
        target = tmp_path / "input.txt"
        # The working copy's quote and charts are clean; only empty chart pairs, which a draft may hold
        assert digest_issue.main(["check", "--draft", str(copy_path), "--write-input", str(target)]) == 0
        assert load_prompt("v0.3.1").system_template in target.read_text()

    @staticmethod
    def _refused_pack():
        """A 1.3 pack the funnel refuses: one skip outside the judged count with no verdict (#420)."""
        from src.digest.charts import SKIP_CLASSES_BY_SCHEMA

        pack = v4_pack(version="1.3")
        pack["funnel"]["by_status"]["skipped"] += 1
        pack["funnel"]["collected"] += 1
        pack["funnel"]["skips_outside_judged"] = {**dict.fromkeys(SKIP_CLASSES_BY_SCHEMA["1.3"], 0), "no_verdict": 1}
        return rehash(pack)

    def _draft_refused_pack(self, tmp_path, *extra, version=None):
        from tests.test_draft_digest import NOW, _client, _response, draft_digest

        pack_path = tmp_path / "pack.json"
        pack_path.write_text(render_pack(self._refused_pack()), encoding="utf-8")
        out = tmp_path / "draft.raw.md"
        argv = ["--pack", str(pack_path), "--trend-days", str(DAYS), "--max-cost", "1", "-o", str(out), *extra]
        if version:
            argv += ["--version", version]
        client = _client(_response(json.dumps(REPLY)))
        code = draft_digest.main(argv, client_factory=lambda: client, now=NOW, credentials=lambda: True)
        return code, out, client

    @pytest.mark.parametrize("extra", [(), ("--dry-run",)])
    def test_a_pack_the_render_step_would_refuse_is_refused_before_the_call(self, tmp_path, capsys, extra):
        # View 4 writes no footer into the raw draft, but render writes it from the same pack, so
        # the draft refuses the pack first, dry run included, and pays for nothing (D080 §5, #420)
        code, out, client = self._draft_refused_pack(tmp_path, *extra)
        assert code == 1 and not out.exists()
        client.messages.create.assert_not_called()
        err = capsys.readouterr().err
        assert err.startswith("Refused: ") and "holds 1 no_verdict:" in err

    def test_a_regenerated_draft_on_a_pack_render_would_refuse_is_refused_before_the_call(
        self, tmp_path, capsys, monkeypatch
    ):
        from tests.test_draft_digest import NOW, _client, _response, draft_digest

        # A draft made before the gate existed: its first run is let through with the footer stubbed
        with monkeypatch.context() as patched:
            patched.setattr(draft_digest, "methods_footer", lambda *a: "")
            code, out, _ = self._draft_refused_pack(tmp_path)
        assert code == 0
        capsys.readouterr()
        again = _client(_response(json.dumps(REPLY)))
        code = draft_digest.main(["--from-draft", str(out), "--max-cost", "1", "-o", str(tmp_path / "regen.raw.md")],
                                 client_factory=lambda: again, now=NOW, credentials=lambda: True)
        assert code == 1
        again.messages.create.assert_not_called()
        assert "holds 1 no_verdict:" in capsys.readouterr().err

    def test_a_view_3_draft_on_the_same_pack_proceeds(self, tmp_path):
        # Views 1-3's footer does not call charts.funnel_values (it reads only funnel.collected), so
        # the gate adds no refusal to them
        code, out, client = self._draft_refused_pack(tmp_path, version="v0.2.3")
        assert code == 0 and out.exists()
        client.messages.create.assert_called_once()

    def test_a_reply_not_of_the_schemas_shape_writes_nothing_and_prints_the_reply(self, tmp_path, capsys):
        code, out, captured = self._run(tmp_path, "Here is the digest: **Nike** ...", capsys)
        assert code == 2 and not out.exists()
        assert "not JSON" in captured.err and "Here is the digest: **Nike** ..." in captured.err
