"""The digest issue's OG-card brief from its pack (#343, D060; #365, D069): src/digest/card.py and
`digest_issue.py card`."""

import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from src.digest import card as card_module
from src.digest import charts
from src.digest.card import DEDUP_LABEL, card_brief
from src.digest.changes import DigestInputError
from src.digest.draft import load_prompt, methods_footer
from src.digest.pack import render_pack
from tests.test_digest_changes import make_pack, rehash
from tests.test_digest_charts import ADIDAS, DAYS, UNDER_ARMOUR, WEEKS, _item, chart_pack
from tests.test_digest_issue import digest_issue

ROOT = Path(__file__).resolve().parent.parent


def _load_renderer():
    # Pillow is imported plainly by the renderer: a missing one fails this test loudly, never skips it
    spec = importlib.util.spec_from_file_location("render_og_card", ROOT / "tooling" / "render-og-card.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def window_items(n, prefix="x"):
    """``n`` window items, one per article, all in the window."""
    return [_item(f"{prefix}{i}", "2026-12-01", "social", "neutral", True) for i in range(n)]


GOLDEN_BODY = """[card]
title = ["Sportswear Sustainability", "Review · Dec 6, 2026"]
subhead = "ESG news on about 50 sportswear and outdoor brands, Nov 23 – Dec 6, 2026"
series_mark = "Sportswear Sustainability Review"

[[panel]]
label = "This issue"
sublabel = "14 days"
mono = true
rows = [
  ["Mentioned a tracked brand", "159"],
  ["About the brands", "81"],
  ["About ESG topics", "7"],
  ["ESG, after removing duplicates", "6"],
]

[[panel]]
label = "Brands in this issue"
sublabel = "ESG items · one per article and topic"
mono = true
rows = [
  ["Adidas", "3 ESG items"],
  ["Under Armour", "1 ESG item"],
  ["", ""],
  ["", ""],
]
"""


def brief(pack, trend_days=DAYS):
    return tomllib.loads(card_brief(pack, trend_days))


def rows(parsed, index):
    return [list(row) for row in parsed["panel"][index]["rows"]]


class TestFunnelPanel:
    def test_rows_are_the_funnel_charts_labels_and_counts_then_dedup_after(self):
        parsed = brief(chart_pack())
        assert rows(parsed, 0) == [
            ["Mentioned a tracked brand", "159"],
            ["About the brands", "81"],
            ["About ESG topics", "7"],
            ["ESG, after removing duplicates", "6"],
        ]
        assert [label for label, _ in rows(parsed, 0)[:3]] == list(charts.FUNNEL_LABELS)
        assert parsed["panel"][0]["sublabel"] == "14 days"

    def test_each_funnel_count_is_stated_in_the_funnel_caption(self):
        pack = chart_pack(collected=173, judged=93, labeled=9)
        caption = charts.funnel_caption(pack)
        stated = re.match(
            r"From .+?, (\d+) articles? mentioned a brand we track; (\d+) (?:was|were) about the brands "
            r"themselves, and (\d+) of those",
            caption,
        )
        assert stated, caption
        assert [value for _, value in rows(brief(pack), 0)[:3]] == list(stated.groups())

    def test_dedup_after_is_the_count_the_view_4_methods_footer_states(self):
        pack = chart_pack()
        footer = methods_footer(pack, load_prompt(), DAYS)
        stated = re.search(
            r"the (\d+) articles labeled as ESG news that remain after near-duplicate stories were removed", footer
        )
        assert stated, footer
        assert rows(brief(pack), 0)[3] == [DEDUP_LABEL, stated.group(1)]

    def test_none_judged_shows_the_zero_the_chart_shows(self):
        assert rows(brief(chart_pack(judged=0, labeled=0)), 0)[1:3] == [["About the brands", "0"], ["About ESG topics", "0"]]

    @pytest.mark.parametrize(
        "pack",
        [
            pytest.param(lambda: chart_pack(collected=80, judged=81, labeled=7), id="judged-over-collected"),
            pytest.param(lambda: chart_pack(collected=160, by_status={"pending": 1}), id="pending"),
            pytest.param(lambda: chart_pack(by_status={"labeled": 8, "false_positive": 77}), id="labeled-outside-esg"),
        ],
    )
    def test_a_pack_the_funnel_caption_refuses_gives_no_card(self, pack):
        # The card states the funnel's counts beside the post's caption, so it refuses with it (#386)
        p = pack()
        with pytest.raises(DigestInputError):
            charts.funnel_caption(p)
        with pytest.raises(DigestInputError):
            card_brief(p, DAYS)

    def test_the_share_is_never_a_percent(self):
        text = card_brief(chart_pack(), DAYS)
        assert "%" not in text and "0.086" not in text

    @pytest.mark.parametrize("value", [True, -1, "170", 1.5])
    def test_a_value_that_is_not_a_count_is_refused(self, value):
        pack = chart_pack()
        pack["funnel"]["collected"] = value
        with pytest.raises(DigestInputError, match="funnel.collected"):
            card_brief(rehash(pack), DAYS)

    def test_a_missing_dedup_after_is_refused(self):
        pack = chart_pack()
        del pack["dedup"]["after"]
        with pytest.raises(DigestInputError, match="dedup.after"):
            card_brief(rehash(pack), DAYS)


class TestBrandPanel:
    def test_each_window_brand_with_its_items_in_this_issue(self):
        assert rows(brief(chart_pack()), 1) == [
            ["Adidas", "3 ESG items"],
            ["Under Armour", "1 ESG item"],
            ["", ""],
            ["", ""],
        ]

    def test_each_count_is_the_one_its_brand_chart_caption_states(self):
        # Read off the rendered caption, not through charts.brand_window_items; both still share
        # _brand_rows and _window_count, whose absolute counts the literal rows above and
        # tests/test_digest_charts.py's caption literals pin
        pack = chart_pack(brand_items={"Adidas": ADIDAS, "Under Armour": UNDER_ARMOUR, "Nike": window_items(2) + [
            _item("n9", "2026-10-01", "governance", "negative")]})
        for brand, value in rows(brief(pack), 1):
            if not brand:
                continue
            figure = charts.render_blocks(pack, DAYS)[charts.BRAND_PREFIX + brand]
            stated = re.search(r"(\d+) of them in this issue", figure)
            assert stated, figure
            assert value == f"{stated.group(1)} ESG item" + ("" if stated.group(1) == "1" else "s")

    def test_brands_follow_the_posts_order_ignoring_case(self):
        pack = chart_pack(brand_items={"ASICS": window_items(1, "s"), "Adidas": window_items(1, "a"), "Nike": window_items(1, "n")})
        assert [brand for brand, _ in rows(brief(pack), 1)][:3] == ["Adidas", "ASICS", "Nike"]

    def test_six_brands_are_all_listed(self):
        items = {f"Brand {c}": window_items(1, c) for c in "ABCDEF"}
        parsed = brief(chart_pack(brand_items=items))
        assert [brand for brand, _ in rows(parsed, 1)] == [f"Brand {c}" for c in "ABCDEF"]
        assert rows(parsed, 0)[4:] == [["", ""], ["", ""]]

    def test_the_overflow_tie_break_is_the_posts_casefold_order_not_insertion_or_codepoint(self):
        # One slot left for three 1-item brands, each order picking a different one: insertion order
        # "Zamberlan" (inserted first), codepoint order "Mammut" ("M" < "Z" < "l"), and the post's
        # casefold order "lululemon"
        counts = {"Zamberlan": 1, "Mammut": 1, "lululemon": 1, "Ecco": 5, "Brooks": 4, "Asics": 3, "Columbia": 2}
        items = {brand: window_items(n, brand[:2]) for brand, n in counts.items()}
        parsed = brief(chart_pack(brand_items=items))
        assert [brand for brand, _ in rows(parsed, 1)] == ["Asics", "Brooks", "Columbia", "Ecco", "lululemon", "and 2 more brands"]

    def test_more_than_six_brands_list_the_five_with_most_items_then_a_count(self):
        counts = {"Arc": 1, "Brooks": 3, "Columbia": 2, "Deckers": 1, "Ecco": 5, "Fila": 2, "Gap": 1, "Hoka": 1}
        items = {brand: window_items(n, brand[:2]) for brand, n in counts.items()}
        parsed = brief(chart_pack(brand_items=items))
        # Five most: Ecco 5, Brooks 3, Columbia 2, Fila 2, then the first 1-item brand in the post's order, Arc
        assert rows(parsed, 1) == [
            ["Arc", "1 ESG item"],
            ["Brooks", "3 ESG items"],
            ["Columbia", "2 ESG items"],
            ["Ecco", "5 ESG items"],
            ["Fila", "2 ESG items"],
            ["and 3 more brands", ""],
        ]
        assert len(rows(parsed, 0)) == 6

    @pytest.mark.parametrize("n,words", [(0, "0 ESG items"), (1, "1 ESG item"), (2, "2 ESG items")])
    def test_only_one_item_is_singular(self, n, words):
        # A built pack never gives a window brand 0 items; the wording rule is pinned on its own
        assert card_module._items(n) == words

    def test_no_window_brand_says_so_without_contradicting_the_funnel(self):
        # A window with no labeled article: no brand items, and the funnel's ESG rows are zero
        pack = chart_pack(brand_items={}, labeled=0)
        pack["dedup"]["after"] = 0
        parsed = brief(rehash(pack))
        assert rows(parsed, 1) == [["No brand with ESG items", ""], ["", ""], ["", ""], ["", ""]]
        assert rows(parsed, 0)[2:] == [["About ESG topics", "0"], [DEDUP_LABEL, "0"]]

    def test_an_item_that_is_not_valid_is_refused(self):
        bad = [dict(UNDER_ARMOUR[0], sentiment="glowing")]
        with pytest.raises(DigestInputError, match="sentiment"):
            card_brief(chart_pack(brand_items={"Under Armour": bad}), DAYS)

    def test_the_named_trend_table_is_read(self):
        pack = chart_pack(tables={182: (WEEKS, {"Nike": window_items(2)})})
        assert rows(brief(pack, 182), 1)[0] == ["Nike", "2 ESG items"]
        assert rows(brief(pack, DAYS), 1)[0] == ["Adidas", "3 ESG items"]

    def test_several_tables_without_trend_days_are_refused(self):
        pack = chart_pack(tables={182: (WEEKS, {"Nike": window_items(2)})})
        with pytest.raises(DigestInputError, match="choose one with --trend-days"):
            card_brief(pack, None)

    def test_a_trend_days_the_pack_lacks_is_refused(self):
        with pytest.raises(DigestInputError, match="no 30-day trend table"):
            card_brief(chart_pack(), 30)

    def test_a_schema_1_0_pack_is_refused(self):
        with pytest.raises(DigestInputError, match="schema 1.0"):
            card_brief(make_pack(start="2026-11-23", end="2026-12-06"), None)


class TestBrief:
    def test_title_and_subhead_name_the_window(self):
        card = brief(chart_pack())["card"]
        assert card["title"] == ["Sportswear Sustainability", "Review · Dec 6, 2026"]
        assert card["subhead"] == "ESG news on about 50 sportswear and outdoor brands, Nov 23 – Dec 6, 2026"
        assert card["series_mark"] == "Sportswear Sustainability Review"

    def test_a_window_crossing_a_year_names_both_years(self):
        pack = chart_pack(start="2026-12-24", end="2027-01-06")
        assert brief(pack)["card"]["subhead"].endswith("Dec 24, 2026 – Jan 6, 2027")

    def test_the_header_records_its_pack_and_nothing_time_dependent(self):
        pack = chart_pack()
        assert card_brief(pack, DAYS).splitlines()[:3] == [
            f"# OG-card brief generated from digest pack {pack['content_sha256']} "
            "(91-day trend table) by scripts/digest_issue.py card (#343, #365).",
            "# Regenerate rather than edit: every count in the panels is a figure the post states or derives from one.",
            "",
        ]

    def test_same_pack_same_bytes(self):
        text = card_brief(chart_pack(), DAYS)
        assert text == card_brief(chart_pack(), DAYS)
        assert text.split("\n", 3)[3] == GOLDEN_BODY

    def test_month_names_do_not_depend_on_the_locale(self):
        # strftime's %b follows LC_TIME; the card names months from the charts' own table instead
        import inspect
        from datetime import date

        assert "%b" not in inspect.getsource(card_module) and "%b" not in inspect.getsource(charts)
        assert [charts._long(date(2026, m, 1))[:3] for m in (1, 5, 12)] == ["Jan", "May", "Dec"]

    def test_a_tampered_pack_is_refused(self):
        pack = chart_pack()
        pack["funnel"]["collected"] = 999
        with pytest.raises(DigestInputError, match="content_sha256"):
            card_brief(pack, DAYS)

    def test_the_pack_hash_is_checked_before_anything_is_read(self):
        # A tampered pack is refused for its hash even when a field the card reads first is bad
        pack = chart_pack()
        pack["trends"] = "not a table"
        with pytest.raises(DigestInputError, match="content_sha256"):
            card_brief(pack, DAYS)

    def test_the_day_count_is_the_window_dates_not_a_differing_field(self):
        week = chart_pack(start="2026-11-30", end="2026-12-06")
        week["window"]["days"] = 7
        assert brief(rehash(week))["panel"][0]["sublabel"] == "7 days"
        pack = chart_pack()
        pack["window"]["days"] = 13
        with pytest.raises(DigestInputError, match="window.days is 13, but 2026-11-23 to 2026-12-06 is 14 days"):
            card_brief(rehash(pack), DAYS)

    def test_a_window_date_that_is_not_a_date_is_refused(self):
        pack = chart_pack()
        pack["window"]["start"] = 'bad"date'
        with pytest.raises(DigestInputError, match="YYYY-MM-DD"):
            card_brief(rehash(pack), DAYS)

    def test_toml_strings_escape_quotes_and_backslashes(self):
        from src.digest.card import _rows_toml, _toml_string

        assert tomllib.loads(f'x = "{_toml_string(chr(34) + chr(92))}"')["x"] == '"\\'
        assert tomllib.loads("r = " + _rows_toml([['a"b', "c\\d"]]))["r"] == [['a"b', "c\\d"]]

    def test_an_unfilled_placeholder_is_refused(self):
        template = '[card]\ntitle = ["{end}", "{unknown}"]\n'
        with pytest.raises(DigestInputError, match="unknown"):
            card_brief(chart_pack(), DAYS, template=template)

    @pytest.mark.parametrize("brand_items", [
        None,
        {},
        {f"Brand {c}": window_items(1, c) for c in "ABCDEFGH"},
        {"Columbia Sportswear": window_items(12, "c"), "Mountain Hardwear": window_items(1, "m")},
    ], ids=["two", "none", "overflow", "long-names"])
    def test_the_renderer_accepts_the_brief(self, brand_items):
        renderer = _load_renderer()
        parsed = brief(chart_pack(brand_items=brand_items))
        assert len({len(panel["rows"]) for panel in parsed["panel"]}) == 1
        assert len(parsed["panel"][0]["rows"]) <= renderer.MAX_ROWS
        svg = renderer.build_svg(parsed)
        assert "Review · Dec 6, 2026" in svg and "{{" not in svg

    def test_the_card_imports_without_a_cycle(self):
        # charts.py imported card.py before #365; card now depends on charts, never the reverse
        for module in ("src.digest.card", "src.digest.charts"):
            done = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=ROOT, capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
        source = Path(charts.__file__).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from src\.digest(\.card)? import .*\bcard\b|from src\.digest\.card |import src\.digest\.card)", source, re.M)


class TestLaunchBrief:
    def test_the_launch_brief_renders_with_the_series_frame(self):
        path = ROOT / "posts" / "images" / "sustainability-review-launch" / "og-card.toml"
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
        assert parsed["card"]["series_mark"] == "Sportswear Sustainability Review"
        assert parsed["card"]["title"][0] == "Sportswear Sustainability"
        _load_renderer().build_svg(parsed)


class TestCardCommand:
    def _pack_file(self, tmp_path, pack):
        path = tmp_path / "pack.json"
        path.write_text(render_pack(pack), encoding="utf-8")
        return path

    def test_writes_the_brief(self, tmp_path, capsys):
        out = tmp_path / "images" / "slug" / "og-card.toml"
        code = digest_issue.main(["card", "--pack", str(self._pack_file(tmp_path, chart_pack())), "--out", str(out)])
        assert code == 0
        assert tomllib.loads(out.read_text(encoding="utf-8"))["panel"][1]["rows"][0] == ["Adidas", "3 ESG items"]
        assert "render-og-card.py" in capsys.readouterr().out

    def test_an_existing_out_is_refused_without_force(self, tmp_path, capsys):
        out = tmp_path / "og-card.toml"
        out.write_text("kept", encoding="utf-8")
        pack_path = self._pack_file(tmp_path, chart_pack())
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out)]) == 2
        assert out.read_text(encoding="utf-8") == "kept"
        assert "--force" in capsys.readouterr().err
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out), "--force"]) == 0
        assert out.read_text(encoding="utf-8") != "kept"

    def test_several_tables_without_trend_days_are_refused_and_nothing_is_made(self, tmp_path):
        out = tmp_path / "images" / "slug" / "og-card.toml"
        pack_path = self._pack_file(tmp_path, chart_pack(tables={182: (WEEKS, {"Nike": window_items(2)})}))
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out)]) == 2
        assert not out.exists() and not out.parent.exists()

    @pytest.mark.parametrize("days,first", [("182", ["Nike", "2 ESG items"]), (str(DAYS), ["Adidas", "3 ESG items"])])
    def test_trend_days_reaches_the_brief(self, tmp_path, days, first):
        pack_path = self._pack_file(tmp_path, chart_pack(tables={182: (WEEKS, {"Nike": window_items(2)})}))
        out = tmp_path / "og-card.toml"
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out), "--trend-days", days]) == 0
        assert tomllib.loads(out.read_text(encoding="utf-8"))["panel"][1]["rows"][0] == first
