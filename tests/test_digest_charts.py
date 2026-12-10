"""The digest's charts from its pack (#359, D064): src/digest/charts.py, `digest_issue.py charts` and
the chart pass in `digest_issue.py check`.

Expected values are read straight from the fixture pack, never through charts.py, and the fixture
gives every field a chart could plot by mistake a different value (collected, judged and labeled
differ every week; the funnel's collected differs from dedup.after; each brand row's sentiments
differ), so a chart drawing the wrong field fails on its geometry, not only its printed text.
"""

import copy
import json
import re
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import pytest

from src.data_collection.config import BRANDS
from src.digest import charts
from src.digest.changes import DigestInputError
from src.digest.pack import render_pack
from tests.test_digest_changes import make_pack, rehash
from tests.test_digest_issue import digest_issue

DAYS = 91
# Every candidate field distinct: collected > judged > labeled, all different across weeks
WEEKS = [(40 + i, 20 + 2 * i, i % 4) for i in range(13)]


def _item(article, day, category, sentiment, in_window=False):
    return {"article_id": article, "date": day, "category": category, "sentiment": sentiment, "in_window": in_window}


ADIDAS = [
    # social: 3 negative, 2 neutral, 1 positive, 1 conflicting; 2 in the window
    _item("a01", "2026-09-20", "social", "negative"),
    _item("a02", "2026-12-01", "social", "positive"),
    _item("a03", "2026-10-02", "social", "negative"),
    _item("a04", "2026-11-25", "social", "negative", True),
    _item("a05", "2026-10-12", "social", "neutral"),
    _item("a06", "2026-11-03", "social", "conflicting"),
    _item("a07", "2026-12-04", "social", "neutral", True),
    _item("a08", "2026-10-30", "governance", "negative", True),
]
UNDER_ARMOUR = [_item("u01", "2026-11-24", "environmental", "positive", True)]


def chart_pack(weeks=WEEKS, brand_items=None, collected=159, judged=81, labeled=7):
    pack = make_pack(start="2026-11-23", end="2026-12-06", trend_days=(DAYS,), min_n=5)
    pack["schema_version"] = "1.1"
    pack["funnel"] = {"collected": collected}
    pack["esg_share"] = {"judged_articles": judged, "labeled_judged_articles": labeled,
                         "share": round(labeled / judged, 6) if judged else None}
    pack["dedup"]["after"] = 6
    table = pack["trends"][str(DAYS)]
    first = date(2026, 12, 6) - timedelta(weeks=len(weeks) - 1)
    table["weekly"] = [
        {"week_end": (first + timedelta(weeks=i)).isoformat(), "days_in_trend": 7,
         "days_in_window": 7 if i >= len(weeks) - 2 else 0,
         "collected": c, "judged": j, "labeled": l}
        for i, (c, j, l) in enumerate(weeks)
    ]
    table["brand_items"] = brand_items if brand_items is not None else {"Adidas": ADIDAS, "Under Armour": UNDER_ARMOUR}
    pack["story_groups"] = {"threshold": 0.7, "groups": []}
    return rehash(pack)


def parse(block):
    """A chart block as XML (it must be well formed): (figure, svg)."""
    figure = ET.fromstring(block)
    return figure, figure.find("svg")


def by_class(svg, cls):
    return [el for el in svg.iter() if cls in (el.get("class") or "").split()]


def num(value):
    return float(value)


def close(actual, expected):
    """Coordinates are written to two decimals."""
    return len(actual) == len(expected) and all(abs(a - e) <= 0.0051 for a, e in zip(actual, expected))


# ---------------------------------------------------------------- what the charts plot


class TestFunnel:
    def test_bars_and_numbers_are_the_three_pack_counts(self):
        pack = chart_pack()
        _, svg = parse(charts.funnel_svg(pack))
        values = [pack["funnel"]["collected"], pack["esg_share"]["judged_articles"],
                  pack["esg_share"]["labeled_judged_articles"]]
        bars = by_class(svg, "dc-funnel-bar")
        assert close([num(b.get("width")) for b in bars], [v / max(values) * 380 for v in values])
        assert [t.text for t in by_class(svg, "dc-value")] == [str(v) for v in values]
        # dedup.after (6) is a different count from the funnel's; never plotted
        assert "6" not in [t.text for t in by_class(svg, "dc-value")]

    def test_alt_text_and_caption_state_the_same_numbers(self):
        figure, svg = parse(charts.funnel_svg(chart_pack()))
        desc = svg.find("desc").text
        for n in ("159", "81", "7", "Nov 23 – Dec 6, 2026"):
            assert n in desc and n in figure.find("figcaption").text

    def test_zero_counts_draw_empty_bars(self):
        _, svg = parse(charts.funnel_svg(chart_pack(collected=0, judged=0, labeled=0)))
        assert [b.get("width") for b in by_class(svg, "dc-funnel-bar")] == ["0", "0", "0"]


class TestWeekly:
    def test_bar_heights_are_judged_and_labeled_not_collected(self):
        pack = chart_pack()
        weeks = pack["trends"][str(DAYS)]["weekly"]
        _, svg = parse(charts.weekly_svg(pack, DAYS))
        judged_bars, labeled_bars = by_class(svg, "dc-week-judged"), by_class(svg, "dc-week-labeled")
        assert len(judged_bars) == len(labeled_bars) == len(weeks) == 13
        scale = 166 / max(w["judged"] for w in weeks)
        assert close([num(b.get("height")) for b in judged_bars], [w["judged"] * scale for w in weeks])
        assert close([num(b.get("height")) for b in labeled_bars], [w["labeled"] * scale for w in weeks])
        # Bars stand on the same baseline
        assert close([num(b.get("y")) + num(b.get("height")) for b in judged_bars + labeled_bars], [200.0] * 26)
        assert [t.text for t in by_class(svg, "dc-value")] == [str(w["judged"]) for w in weeks]

    def test_the_windows_weeks_are_marked(self):
        pack = chart_pack()
        weeks = pack["trends"][str(DAYS)]["weekly"]
        _, svg = parse(charts.weekly_svg(pack, DAYS))
        marked = by_class(svg, "dc-week-window")
        assert len(marked) == sum(1 for w in weeks if w["days_in_window"] > 0) == 2

    def test_alt_text_lists_every_week(self):
        pack = chart_pack()
        _, svg = parse(charts.weekly_svg(pack, DAYS))
        desc = svg.find("desc").text
        for w in pack["trends"][str(DAYS)]["weekly"]:
            d = date.fromisoformat(w["week_end"])
            assert f"week ending {d:%b} {d.day}: {w['judged']} ({w['labeled']} about ESG)" in desc

    def test_the_caption_does_not_compare_to_the_funnel(self):
        # D063: the funnel counts before near-duplicate removal, the weekly chart after
        figure, svg = parse(charts.weekly_svg(chart_pack(), DAYS))
        text = figure.find("figcaption").text + svg.find("desc").text
        assert "159" not in text and "81 " not in text and "funnel" not in text.lower()

    def test_all_zero_weeks(self):
        _, svg = parse(charts.weekly_svg(chart_pack(weeks=[(0, 0, 0)] * 13), DAYS))
        assert {b.get("height") for b in by_class(svg, "dc-week-judged")} == {"0"}

    def test_a_partial_week_says_so(self):
        pack = chart_pack()
        pack["trends"][str(DAYS)]["weekly"][0]["days_in_trend"] = 3
        _, svg = parse(charts.weekly_svg(rehash(pack), DAYS))
        assert "3 days only" in svg.find("desc").text
        assert any(t.text == "3 days" for t in svg.iter("text"))


class TestBrandContext:
    def _rows(self, svg):
        """Each category row's squares in drawing order, split at the row labels."""
        rows, current = [], None
        for el in svg.iter():
            classes = (el.get("class") or "").split()
            if "dc-row-label" in classes:
                current = {"label": el.text, "squares": [], "rings": 0}
                rows.append(current)
            elif "dc-sq" in classes:
                current["squares"].append(classes[1].removeprefix("dc-"))
            elif "dc-ring" in classes:
                current["rings"] += 1
        return rows

    def test_squares_per_row_equal_the_packs_items(self):
        pack = chart_pack()
        _, svg = parse(charts.brand_context_svg(pack, DAYS, "Adidas"))
        rows = self._rows(svg)
        items = pack["trends"][str(DAYS)]["brand_items"]["Adidas"]
        expected = {}
        for item in items:
            expected.setdefault(item["category"], []).append(item)
        assert [r["label"].split(":")[0] for r in rows] == ["Social", "Governance"]
        for row, category in zip(rows, ["social", "governance"]):
            mine = expected[category]
            for sentiment in ("negative", "neutral", "positive", "conflicting"):
                assert row["squares"].count(sentiment) == sum(1 for i in mine if i["sentiment"] == sentiment)
            assert row["rings"] == sum(1 for i in mine if i["in_window"])

    def test_squares_are_grouped_by_sentiment(self):
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        social = self._rows(svg)[0]["squares"]
        assert social == ["negative"] * 3 + ["neutral"] * 2 + ["positive", "conflicting"]

    def test_the_ring_marks_the_window_items(self):
        # Window items within the social row: a04 (negative, 3rd of the negatives by date) and a07
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        squares = [el for el in by_class(svg, "dc-sq")]
        rings = by_class(svg, "dc-ring")
        ringed = []
        for ring in rings:
            rx, ry = num(ring.get("x")) + 3, num(ring.get("y")) + 3
            for sq in squares:
                x, y = num(sq.get("x")), num(sq.get("y"))
                if abs(x - rx) <= 1 and abs(y - ry) <= 1:
                    ringed.append(sq.get("class"))
        assert sorted(ringed) == ["dc-sq dc-negative", "dc-sq dc-negative", "dc-sq dc-neutral"]

    def test_counts_are_in_words(self):
        figure, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        line = "Social: 7 items (3 negative, 2 neutral, 1 positive, 1 mixed), 2 in this issue"
        assert self._rows(svg)[0]["label"] == line
        assert line in svg.find("desc").text and line in figure.find("figcaption").text
        assert "8 ESG items over the last 91 days, 3 of them in this issue" in figure.find("figcaption").text

    def test_the_brand_is_in_the_visible_title(self):
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Under Armour"))
        assert any(t.text == "Under Armour · last 91 days" for t in svg.iter("text"))

    def test_neutral_is_hollow(self):
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        for sq in by_class(svg, "dc-neutral"):
            assert sq.get("fill") == "none" and sq.get("stroke") == "currentColor"

    def test_a_brand_with_no_items_is_refused(self):
        with pytest.raises(DigestInputError, match="no items"):
            charts.brand_context_svg(chart_pack(), DAYS, "Puma")

    def test_an_unknown_sentiment_is_refused(self):
        bad = [dict(ADIDAS[0], sentiment="mixed")]
        with pytest.raises(DigestInputError, match="sentiment"):
            charts.brand_context_svg(chart_pack(brand_items={"Adidas": bad}), DAYS, "Adidas")

    def test_many_items_wrap(self):
        many = [_item(f"m{i:03d}", "2026-10-01", "social", "negative") for i in range(70)]
        _, svg = parse(charts.brand_context_svg(chart_pack(brand_items={"Nike": many}), DAYS, "Nike"))
        squares = by_class(svg, "dc-sq")
        assert len(squares) == 70
        assert max(num(s.get("x")) for s in squares) + 12 <= 640
        assert len({s.get("y") for s in squares}) == 3


# ---------------------------------------------------------------- what every block must be


class TestBlocks:
    def test_expected_ids(self):
        assert charts.expected_ids(chart_pack(), DAYS) == ["funnel", "weekly", "brand:Adidas", "brand:Under Armour"]

    def test_deterministic(self):
        assert charts.render_blocks(chart_pack(), DAYS) == charts.render_blocks(copy.deepcopy(chart_pack()), DAYS)

    @pytest.mark.parametrize("chart_id", ["funnel", "weekly", "brand:Adidas", "brand:Under Armour"])
    def test_safe_in_a_jekyll_post(self, chart_id):
        block = charts.render_blocks(chart_pack(), DAYS)[chart_id]
        lines = block.split("\n")
        assert len(lines) == 4 and all(line.strip() for line in lines)  # no blank line ends the HTML block
        for token in ("{{", "{%", "{:", "$$", "<style", "<!--"):
            assert token not in block
        assert not re.search(r":[\w+-]+:", re.sub(r"<[^>]*>", "", block))  # jemoji shortcodes
        assert "/>" not in block.replace(" />", "")  # void elements as kramdown writes them
        for el in ET.fromstring(block).iter():
            if el.get("id"):
                assert el.get("id").startswith("digest-chart-")

    def test_every_tracked_brand_name_is_escaped(self):
        items = {brand: [_item("x", "2026-11-30", "social", "negative", True)] for brand in BRANDS}
        pack = chart_pack(brand_items=items)
        blocks = charts.render_blocks(pack, DAYS)
        for brand in BRANDS:
            figure, svg = parse(blocks["brand:" + brand])
            assert svg.find("title").text == f"{brand} · last {DAYS} days"

    def test_fixed_colors_clear_3_to_1_on_both_site_backgrounds(self):
        def lum(hex_color):
            channels = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
            return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

        def contrast(a, b):
            hi, lo = sorted((lum(a), lum(b)), reverse=True)
            return (hi + 0.05) / (lo + 0.05)

        for color in charts.FIXED_COLORS:
            for background in ("#ffffff", "#1c1c1d"):
                assert contrast(color, background) >= 3, (color, background)
        blocks = "".join(charts.render_blocks(chart_pack(), DAYS).values())
        assert set(re.findall(r'fill="(#[0-9a-f]{6})"', blocks)) <= set(charts.FIXED_COLORS)

    def test_a_1_0_pack_is_refused(self):
        pack = make_pack(trend_days=(DAYS,))
        with pytest.raises(DigestInputError, match="no chart data"):
            charts.render_blocks(pack, DAYS)

    def test_an_edited_pack_is_refused(self):
        pack = chart_pack()
        pack["funnel"]["collected"] = 1
        with pytest.raises(DigestInputError, match="content_sha256"):
            charts.render_blocks(pack, DAYS)


# ---------------------------------------------------------------- markers


def marked(*ids, before="Intro.", after="Outro."):
    parts = [before, ""]
    for chart_id in ids:
        parts += [f"<!-- digest-chart: {chart_id} -->", "<!-- /digest-chart -->", ""]
    return "\n".join(parts + [after, ""])


ALL = ("funnel", "weekly", "brand:Adidas", "brand:Under Armour")


class TestMarkers:
    def test_fill_then_verify_round_trip(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        text, missing = charts.fill(marked(*ALL), expected)
        assert missing == []
        assert charts.verify(text, expected, require_all=True) == []
        assert charts.fill(text, expected) == (text, [])  # idempotent

    def test_fill_leaves_every_byte_outside_the_markers(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        source = marked("funnel", before="Before  \n\n  odd spacing\t", after="After.\n\n\n")
        text, _ = charts.fill(source, expected)
        start = text.index("<!-- digest-chart: funnel -->")
        end = text.index("<!-- /digest-chart -->")
        assert text[:start] == source[:source.index("<!-- digest-chart: funnel -->")]
        assert text[end:] == source[source.index("<!-- /digest-chart -->"):]

    def test_fill_reports_missing_charts(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        _, missing = charts.fill(marked("funnel"), expected)
        assert missing == ["weekly", "brand:Adidas", "brand:Under Armour"]

    def test_a_changed_bar_height_is_caught(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        text, _ = charts.fill(marked(*ALL), expected)
        first_bar = re.search(r'class="dc-week-judged"[^>]* height="([\d.]+)"', text)
        tampered = text[:first_bar.start(1)] + "99" + text[first_bar.end(1):]
        assert tampered != text
        findings = charts.verify(tampered, expected, require_all=True)
        assert len(findings) == 1 and "chart weekly does not match the pack" in findings[0]

    def test_an_empty_block_is_a_finding(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        assert any("chart funnel is empty" in f for f in charts.verify(marked("funnel"), expected, require_all=False))

    def test_unknown_ids_and_brands_without_items(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        findings = charts.verify(marked("brand:Puma", "pie"), expected, require_all=False)
        assert any("brand:Puma names a brand with no items" in f for f in findings)
        assert any("unknown chart id 'pie'" in f for f in findings)
        with pytest.raises(DigestInputError, match="brand:Puma"):
            charts.fill(marked("brand:Puma"), expected)

    def test_require_all_reports_missing_only_for_a_post(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        text, _ = charts.fill(marked("funnel"), expected)
        assert charts.verify(text, expected, require_all=False) == []
        assert charts.verify(text, expected, require_all=True) == [
            "chart weekly has no marker in the post",
            "chart brand:Adidas has no marker in the post",
            "chart brand:Under Armour has no marker in the post",
        ]

    @pytest.mark.parametrize("text,finding", [
        ("<!-- digest-chart: funnel -->\nx\n", "has no closing marker"),
        ("<!-- /digest-chart -->\n", "closing chart marker with no opening marker"),
        ("<!-- digest-chart: funnel -->\n<!-- digest-chart: weekly -->\n<!-- /digest-chart -->\n", "chart marker inside chart funnel"),
        ("<!-- digest-chart: funnel -->\n<!-- /digest-chart -->\n<!-- digest-chart: funnel -->\n<!-- /digest-chart -->\n", "marked twice"),
        ("<!--digest-chart: funnel-->\n", "not in the form"),
        ("text <!-- digest-chart: funnel -->\n", "not in the form"),
        ("<!-- digest-chart: funnel -->\n<!-- note -->\n<!-- /digest-chart -->\n", "HTML comment inside chart funnel"),
    ])
    def test_structure_findings(self, text, finding):
        _, findings = charts.parse_markers(text)
        assert any(finding in f for f in findings), findings
        with pytest.raises(DigestInputError):
            charts.fill(text, charts.render_blocks(chart_pack(), DAYS))

    def test_excise_blanks_blocks_and_keeps_line_numbers(self):
        expected = charts.render_blocks(chart_pack(), DAYS)
        text, _ = charts.fill(marked(*ALL), expected)
        cut = charts.excise(text)
        assert cut.count("\n") == text.count("\n")
        assert "<svg" not in cut and "digest-chart" not in cut
        assert cut.startswith("Intro.") and cut.rstrip().endswith("Outro.")


class TestCheckCharts:
    def test_a_post_on_a_1_1_pack_needs_every_chart(self):
        findings = charts.check_charts(marked(), chart_pack(), DAYS, post=True)
        assert len(findings) == 4 and all("has no marker" in f for f in findings)

    def test_a_draft_without_markers_has_nothing_to_check(self):
        assert charts.check_charts(marked(), chart_pack(), None, post=False) == []

    def test_a_draft_with_a_marker_is_verified(self):
        assert any("is empty" in f for f in charts.check_charts(marked("funnel"), chart_pack(), DAYS, post=False))

    def test_a_marker_needs_the_files_trend_days(self):
        with pytest.raises(DigestInputError, match="digest_trend_days"):
            charts.check_charts(marked("funnel"), chart_pack(), None, post=False)

    def test_a_1_0_pack_admits_no_marker(self):
        pack = make_pack(trend_days=(DAYS,))
        assert charts.check_charts(marked(), pack, None, post=True) == []
        assert any("no chart data" in f for f in charts.check_charts(marked("funnel"), pack, None, post=True))


# ---------------------------------------------------------------- the CLI


def write_post(tmp_path, pack, body, trend_days=DAYS):
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(render_pack(pack), encoding="utf-8")
    lines = ["---", "layout: post", 'title: "T"', f'digest_pack_sha256: "{pack["content_sha256"]}"']
    if trend_days is not None:
        lines.append(f"digest_trend_days: {trend_days}")
    post = tmp_path / "post.md"
    post.write_text("\n".join(lines) + "\n---\n\n" + body, encoding="utf-8")
    return post, pack_path


class TestChartsCommand:
    def test_write_fills_the_post_and_check_passes(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        assert digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post)]) == 1
        assert digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), "--write"]) == 0
        assert "<svg" in post.read_text()
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 0
        assert "Charts: 0 finding(s)" in capsys.readouterr().out

    def test_a_missing_marker_exits_1_after_writing_the_rest(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked("funnel", "weekly"))
        assert digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), "--write"]) == 1
        assert "CHART chart brand:Adidas has no marker in the post" in capsys.readouterr().out
        assert post.read_text().count("<svg") == 2

    def test_check_reports_a_tampered_chart(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), "--write"])
        post.write_text(post.read_text().replace(">159<", ">160<", 1))
        capsys.readouterr()
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        assert "CHART line" in capsys.readouterr().out

    def test_check_still_reports_raw_html_outside_a_chart(self, tmp_path, capsys):
        body = marked(*ALL, after='<span>Nike</span> cut jobs.')
        post, pack_path = write_post(tmp_path, chart_pack(), body)
        digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), "--write"])
        capsys.readouterr()
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        out = capsys.readouterr().out
        assert "UNPARSED" in out and "Charts: 0 finding(s)" in out

    def test_check_reports_syntax_by_the_files_line_after_a_chart(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL, after="{% include x.html %}"))
        digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), "--write"])
        capsys.readouterr()
        digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)])
        lines = post.read_text().split("\n")
        expected = next(i for i, line in enumerate(lines, start=1) if "{% include" in line)
        assert f"SYNTAX (line {expected})" in capsys.readouterr().out

    def test_a_post_without_charts_on_a_1_1_pack_fails_check(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), "Body.\n")
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        assert "Charts: 4 finding(s)" in capsys.readouterr().out

    def test_other_pack_refused(self, tmp_path, capsys):
        post, _ = write_post(tmp_path, chart_pack(), marked(*ALL))
        other = tmp_path / "other.json"
        other.write_text(render_pack(chart_pack(collected=200)), encoding="utf-8")
        assert digest_issue.main(["charts", "--pack", str(other), "--post", str(post), "--write"]) == 2
        assert "records digest_pack_sha256" in capsys.readouterr().err

    def test_no_trend_days_refused(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL), trend_days=None)
        assert digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post)]) == 2
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 2

    def test_bad_structure_writes_nothing(self, tmp_path):
        post, pack_path = write_post(tmp_path, chart_pack(), "<!-- digest-chart: funnel -->\nno close\n")
        before = post.read_bytes()
        assert digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), "--write"]) == 2
        assert post.read_bytes() == before

    def test_preview_shows_each_chart_on_both_backgrounds(self, tmp_path):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        page = tmp_path / "preview.html"
        digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), "--preview", str(page)])
        text = page.read_text()
        assert text.count("background:#ffffff") == text.count("background:#1c1c1d") == 4
        assert text.count("<svg") == 8
