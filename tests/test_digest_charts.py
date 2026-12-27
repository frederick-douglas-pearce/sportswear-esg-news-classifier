"""The digest's charts from its pack (#359, D064): src/digest/charts.py, `digest_issue.py charts` and
the chart pass in `digest_issue.py check`.

Expected values are read straight from the fixture pack, never through charts.py's helpers. The
fixture gives every field a chart could plot by mistake a different value: within the weekly table
collected (60-72), judged (20-44) and labeled (0-12) never share a value, and no two weeks share
one; the funnel's three counts differ from each other and from dedup.after; each brand row's
sentiment counts differ; and the fixture lists items out of date and category order. So a chart
drawing the wrong field, week, sentiment or row fails on its geometry, not only its text.
"""

import copy
import json
import os
import re
import stat
import xml.etree.ElementTree as ET  # parses this module's own generated SVG, not outside input
from datetime import date, timedelta

import pytest

from src.data_collection.config import BRANDS
from src.digest import charts
from src.digest.changes import DigestInputError
from src.digest.pack import render_pack
from tests.test_digest_changes import make_pack, rehash
from tests.test_digest_issue import digest_issue

DAYS = 91
WEEKS = [(60 + i, 20 + 2 * i, i) for i in range(13)]


def _item(article, day, category, sentiment, in_window=False):
    return {"article_id": article, "date": day, "category": category, "sentiment": sentiment, "in_window": in_window}


ADIDAS = [
    # Input order is neither date order nor category order. Social: 3 negative, 2 neutral,
    # 4 positive, 1 mixed; 2 in the window (a04, the latest negative; a07, the latest neutral)
    _item("a08", "2026-10-30", "governance", "negative", True),
    _item("a04", "2026-11-25", "social", "negative", True),
    _item("a07", "2026-12-04", "social", "neutral", True),
    _item("a02", "2026-12-01", "social", "positive"),
    _item("a09", "2026-09-28", "social", "positive"),
    _item("a10", "2026-10-19", "social", "positive"),
    _item("a11", "2026-11-09", "social", "positive"),
    _item("a03", "2026-10-02", "social", "negative"),
    _item("a06", "2026-11-03", "social", "conflicting"),
    _item("a05", "2026-10-12", "social", "neutral"),
    _item("a01", "2026-09-20", "social", "negative"),
]
UNDER_ARMOUR = [_item("u01", "2026-11-24", "environmental", "positive", True)]


def _weekly(weeks, end):
    first = date.fromisoformat(end) - timedelta(weeks=len(weeks) - 1)
    return [
        {"week_end": (first + timedelta(weeks=i)).isoformat(), "days_in_trend": 7,
         "days_in_window": 7 if i >= len(weeks) - 2 else 0,
         "collected": c, "judged": j, "labeled": l}
        for i, (c, j, l) in enumerate(weeks)
    ]


def chart_pack(weeks=WEEKS, brand_items=None, collected=159, judged=81, labeled=7,
               start="2026-11-23", end="2026-12-06", tables=None, by_status=None):
    """A schema 1.1 pack; ``tables`` maps extra trend lengths to (weeks, brand_items).

    ``funnel.by_status`` defaults to statuses consistent with the counts: the labeled articles,
    the rest of the judged ones skipped, the remainder ``false_positive``; ``by_status`` is
    merged over that.
    """
    tables = {DAYS: (weeks, brand_items if brand_items is not None else {"Adidas": ADIDAS, "Under Armour": UNDER_ARMOUR}),
              **(tables or {})}
    pack = make_pack(start=start, end=end, trend_days=tuple(tables), min_n=5)
    pack["schema_version"] = "1.1"
    statuses = {"labeled": labeled, "skipped": max(judged - labeled, 0),
                "false_positive": max(collected - judged, 0), **(by_status or {})}
    pack["funnel"] = {"collected": collected, "by_status": statuses}
    pack["esg_share"] = {"judged_articles": judged, "labeled_judged_articles": labeled,
                         "share": round(labeled / judged, 6) if judged else None}
    pack["dedup"]["after"] = 6
    for days, (table_weeks, items) in tables.items():
        pack["trends"][str(days)]["weekly"] = _weekly(table_weeks, end)
        pack["trends"][str(days)]["brand_items"] = copy.deepcopy(items)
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


def caption(figure):
    return figure.find("figcaption").text


# ---------------------------------------------------------------- what the charts plot


class TestFunnel:
    def _values(self, pack):
        return [pack["funnel"]["collected"], pack["esg_share"]["judged_articles"],
                pack["esg_share"]["labeled_judged_articles"]]

    def test_bars_and_numbers_are_the_three_pack_counts(self):
        pack = chart_pack()
        _, svg = parse(charts.funnel_svg(pack))
        values = self._values(pack)
        bars = by_class(svg, "dc-funnel-bar")
        assert close([num(b.get("width")) for b in bars], [v / max(values) * 302 for v in values])
        assert [b.get("fill") for b in bars] == [charts.OTHER, charts.OTHER, charts.ESG]
        assert [t.text for t in by_class(svg, "dc-value")] == [str(v) for v in values]
        assert "6" not in [t.text for t in by_class(svg, "dc-value")]  # dedup.after is never plotted

    def test_each_label_sits_on_its_bar(self):
        _, svg = parse(charts.funnel_svg(chart_pack()))
        labels, bars = by_class(svg, "dc-funnel-label"), by_class(svg, "dc-funnel-bar")
        assert [t.text for t in labels] == list(charts.FUNNEL_LABELS)
        assert close([num(t.get("y")) + 6 for t in labels], [num(b.get("y")) for b in bars])
        assert [num(b.get("y")) for b in bars] == sorted(num(b.get("y")) for b in bars)

    def test_the_caption_puts_each_number_in_its_phrase(self):
        figure, svg = parse(charts.funnel_svg(chart_pack()))
        text = caption(figure)
        for phrase in ("From Nov 23 – Dec 6, 2026", "159 articles mentioned a brand we track",
                       "81 were about the brands themselves", "7 of those were about"):
            assert phrase in text
        assert svg.find("desc") is None  # the caption is the one statement of the numbers

    def test_a_count_of_one_reads_was(self):
        figure, _ = parse(charts.funnel_svg(chart_pack(collected=5000, judged=1, labeled=1)))
        assert "1 was about the brands themselves, and 1 of those was about" in caption(figure)

    def test_the_third_count_names_every_category_it_includes(self):
        # The third count is every labeled judged article, a Digital-only one included (#386)
        text = charts.funnel_caption(chart_pack())
        assert "7 of those were about environmental, social, governance or digital topics." in text
        for _, label in charts.CATEGORIES:
            assert label.lower() in text

    def test_the_remainder_is_counted_and_not_called_a_judgment(self):
        # The remainder can hold articles never judged (could not be read, a title duplicate),
        # so the sentence does not call it a judgment (#386)
        text = charts.funnel_caption(chart_pack(collected=159, judged=81, labeled=7))
        assert (
            "The other 78 were not about the brands, could not be read, or repeated another "
            "article's headline. Counted before near-duplicate stories were removed."
        ) in text
        assert text.endswith("Counted before near-duplicate stories were removed.")

    def test_a_remainder_of_one_reads_was(self):
        text = charts.funnel_caption(chart_pack(collected=82, judged=81, labeled=7))
        assert "The other article was not about the brands, could not be read, or repeated another article's headline." in text

    def test_no_remainder_leaves_the_sentence_out(self):
        text = charts.funnel_caption(chart_pack(collected=81, judged=81, labeled=7))
        assert "The other" not in text
        assert "could not be read" not in text
        assert "topics. Counted before near-duplicate stories were removed." in text

    def test_none_judged_states_the_whole_remainder(self):
        text = charts.funnel_caption(chart_pack(collected=159, judged=0, labeled=0))
        assert (
            "0 were about the brands themselves, and none of those were about environmental, social, "
            "governance or digital topics. The other 159 were not about the brands"
        ) in text

    def test_more_judged_than_collected_is_refused(self):
        with pytest.raises(DigestInputError, match="judged_articles"):
            charts.funnel_values(chart_pack(collected=80, judged=81, labeled=7))

    def test_more_labeled_than_judged_is_refused(self):
        with pytest.raises(DigestInputError, match="labeled_judged_articles"):
            charts.funnel_values(chart_pack(collected=159, judged=7, labeled=8))

    @pytest.mark.parametrize("status", ["pending", "failed", "chunked", "embedded", "a_new_status"])
    def test_a_status_the_remainder_sentence_does_not_describe_is_refused(self, status):
        # The sentence would call a pending, failed or unknown article not about the brands,
        # unreadable or a duplicate (#386)
        pack = chart_pack(collected=160, judged=81, labeled=7, by_status={status: 1})
        with pytest.raises(DigestInputError, match=rf"1 {status}\b"):
            charts.funnel_values(pack)
        with pytest.raises(DigestInputError, match=status):
            charts.funnel_svg(pack)

    def test_a_zero_count_of_an_undescribed_status_is_accepted(self):
        pack = chart_pack(by_status={"pending": 0, "failed": 0})
        assert charts.funnel_values(pack)[2] == (159, 81, 7)

    def test_the_described_statuses_are_labeling_statuses(self):
        # A renamed status would otherwise be refused in every pack, or never refused
        from src.data_collection.models import VALID_LABELING_STATUSES
        assert charts.FUNNEL_STATUSES <= set(VALID_LABELING_STATUSES)

    def test_the_described_statuses_are_the_five_the_sentence_names(self):
        # Pinned literally: a status dropped from the set would refuse every real pack, and one
        # added would let the sentence misdescribe it (#386)
        assert charts.FUNNEL_STATUSES == {"labeled", "skipped", "false_positive", "unlabelable", "deduplicated"}

    @pytest.mark.parametrize("status", ["false_positive", "unlabelable", "deduplicated"])
    def test_each_status_the_sentence_describes_is_accepted(self, status):
        # "labeled" beyond the ESG count is the next test's refusal; "skipped" beyond the judged
        # count is refused unless its class is described (#420, TestSkipsOutsideJudged)
        base = chart_pack()["funnel"]["by_status"]
        pack = chart_pack(collected=160, by_status={status: base.get(status, 0) + 1})
        assert charts.funnel_values(pack)[2] == (160, 81, 7)

    def test_a_labeled_article_outside_the_esg_count_is_refused(self):
        # A labeled article with no sportswear judgment (a human label, or labeled before D038)
        # would be called not about the brands while left out of the third count (#386)
        pack = chart_pack(collected=159, judged=81, labeled=7, by_status={"labeled": 8, "false_positive": 77})
        with pytest.raises(DigestInputError, match="8 labeled"):
            charts.funnel_values(pack)

    @pytest.mark.parametrize("damage", ["missing", "not_a_dict", "not_a_count"])
    def test_a_missing_or_malformed_by_status_is_refused(self, damage):
        pack = chart_pack()
        if damage == "missing":
            del pack["funnel"]["by_status"]
        elif damage == "not_a_dict":
            pack["funnel"]["by_status"] = [1, 2]
        else:
            pack["funnel"]["by_status"]["skipped"] = -1
        with pytest.raises(DigestInputError, match="by_status"):
            charts.funnel_values(pack)

    def test_a_tiny_count_is_still_drawn_and_zero_is_not(self):
        _, svg = parse(charts.funnel_svg(chart_pack(collected=5000, judged=1, labeled=0)))
        assert [b.get("width") for b in by_class(svg, "dc-funnel-bar")] == ["302", "2", "0"]

    def test_zero_counts_draw_empty_bars(self):
        figure, svg = parse(charts.funnel_svg(chart_pack(collected=0, judged=0, labeled=0)))
        assert [b.get("width") for b in by_class(svg, "dc-funnel-bar")] == ["0", "0", "0"]
        assert "none of those were about" in caption(figure)


def pack_1_3(collected=None, **classes):
    """A schema 1.3 chart pack whose ``funnel.skips_outside_judged`` holds ``classes`` (#420):
    those skips are added to ``by_status.skipped`` and to the collected count."""
    pack = chart_pack()
    outside = sum(classes.values())
    pack["schema_version"] = "1.3"
    pack["funnel"]["by_status"]["skipped"] += outside
    pack["funnel"]["collected"] = collected if collected is not None else pack["funnel"]["collected"] + outside
    pack["funnel"]["skips_outside_judged"] = {
        **dict.fromkeys(charts.SKIP_CLASSES_BY_SCHEMA["1.3"], 0), **classes,
    }
    return rehash(pack)


class TestSkipsOutsideJudged:
    """The funnel caption's remainder sentence and the skips outside the judged count (#420, D080)."""

    def test_the_described_classes_are_the_two_the_sentence_names(self):
        # Pinned literally: "could not be read" and "not about the brands"
        assert charts.FUNNEL_DESCRIBED_SKIPS == {"insufficient_content", "no_brands_mentioned"}

    def test_a_1_3_pack_with_no_skip_outside_the_judged_count_is_accepted(self):
        assert charts.funnel_values(pack_1_3())[2] == (159, 81, 7)

    @pytest.mark.parametrize("cls", ["insufficient_content", "no_brands_mentioned"])
    def test_a_described_class_is_accepted_and_counted_in_the_remainder(self, cls):
        pack = pack_1_3(**{cls: 2})
        assert charts.funnel_values(pack)[2] == (161, 81, 7)
        assert "The other 80 were not about the brands" in charts.funnel_caption(pack)

    @pytest.mark.parametrize(
        "cls", ["no_verdict", "brand_unjudged", "human_ruled", "llm_judged_without_row", "unattributed"]
    )
    def test_each_undescribed_class_is_refused_by_name(self, cls):
        pack = pack_1_3(**{cls: 1, "insufficient_content": 3})
        with pytest.raises(DigestInputError, match=f"holds 1 {cls}:"):
            charts.funnel_values(pack)
        # The chart, the methods footer and the OG card read the counts through funnel_values
        with pytest.raises(DigestInputError, match=cls):
            charts.funnel_caption(pack)
        with pytest.raises(DigestInputError, match=cls):
            charts.funnel_svg(pack)

    def test_a_human_ruling_names_the_follow_up(self):
        with pytest.raises(DigestInputError, match="#426"):
            charts.funnel_values(pack_1_3(human_ruled=1))
        with pytest.raises(DigestInputError) as refused:
            charts.funnel_values(pack_1_3(no_verdict=1))
        assert "#426" not in str(refused.value)

    @pytest.mark.parametrize("counted", [1, 3])
    def test_classes_that_do_not_add_up_are_refused(self, counted):
        # Under or over the skips outside the judged count (2 here), described classes only
        pack = pack_1_3(insufficient_content=2)
        pack["funnel"]["skips_outside_judged"]["insufficient_content"] = counted
        with pytest.raises(DigestInputError, match=f"adds up to {counted}"):
            charts.funnel_values(rehash(pack))

    @pytest.mark.parametrize("damage", ["unknown", "missing_key", "absent"])
    def test_a_section_that_is_not_exactly_1_3s_classes_is_refused(self, damage):
        pack = pack_1_3()
        section = pack["funnel"]["skips_outside_judged"]
        if damage == "unknown":
            section["a_later_class"] = 0
        elif damage == "missing_key":
            del section["unattributed"]
        else:
            del pack["funnel"]["skips_outside_judged"]
        with pytest.raises(DigestInputError, match="skips_outside_judged"):
            charts.funnel_values(rehash(pack))

    @pytest.mark.parametrize("damage", ["cancelling_negative", "bool"])
    def test_a_class_value_that_is_not_a_count_is_refused(self, damage):
        # Damage only the count check catches: the classes still add up and the undescribed ones
        # are 0, so the sum and class checks would accept it
        pack = pack_1_3(insufficient_content=1)
        section = pack["funnel"]["skips_outside_judged"]
        if damage == "cancelling_negative":
            section["insufficient_content"], section["no_brands_mentioned"] = -1, 2
        else:
            section["insufficient_content"] = True
        with pytest.raises(DigestInputError, match="not a count"):
            charts.funnel_values(rehash(pack))

    def test_a_schema_the_funnel_does_not_read_is_refused(self):
        pack = pack_1_3()
        pack["schema_version"] = "1.4"
        with pytest.raises(DigestInputError, match="does not read pack schema '1.4'"):
            charts.funnel_values(rehash(pack))

    @staticmethod
    def _as(version, pack):
        pack["schema_version"] = version
        return rehash(pack)

    @pytest.mark.parametrize("version", ["1.0", "1.1", "1.2"])
    def test_an_earlier_pack_with_a_skip_outside_the_judged_count_is_refused(self, version):
        # An earlier pack does not split them, so even a described one is refused: rebuild (#420)
        base = chart_pack()["funnel"]["by_status"]
        pack = self._as(version, chart_pack(collected=160, by_status={"skipped": base["skipped"] + 1}))
        with pytest.raises(DigestInputError, match=f"pack schema {version} holds 1 skipped articles outside"):
            charts.funnel_values(pack)

    @pytest.mark.parametrize("version", ["1.0", "1.1", "1.2"])
    def test_an_earlier_pack_with_none_outside_or_fewer_skips_than_judged_is_accepted(self, version):
        assert charts.funnel_values(self._as(version, chart_pack()))[2] == (159, 81, 7)
        # Below 0: statuses that do not cover the judged count, as in the views' 1.0 golden pack
        fewer = chart_pack(by_status={"skipped": 0, "false_positive": 152})
        assert charts.funnel_values(self._as(version, fewer))[2] == (159, 81, 7)


class TestWeekly:
    def _setup(self, pack=None):
        pack = pack or chart_pack()
        weeks = pack["trends"][str(DAYS)]["weekly"]
        figure, svg = parse(charts.weekly_svg(pack, DAYS))
        return weeks, figure, svg

    def test_bars_are_judged_with_the_labeled_part_at_the_foot(self):
        weeks, _, svg = self._setup()
        other, esg = by_class(svg, "dc-week-other"), by_class(svg, "dc-week-esg")
        assert len(other) == len(esg) == len(weeks) == 13
        scale = 140 / max(w["judged"] for w in weeks)
        # Each bar's top is the week's judged count (never collected)
        assert close([num(b.get("y")) for b in other], [180 - w["judged"] * scale for w in weeks])
        # The ESG part is the labeled count, at least 2 units when non-zero, standing on the axis
        expected = [max(2, w["labeled"] * scale) if w["labeled"] else 0 for w in weeks]
        assert close([num(b.get("height")) for b in esg], expected)
        assert close([num(b.get("y")) + num(b.get("height")) for b in esg], [180.0] * 13)
        # A 2-unit gap sets it off from the rest of the bar
        for o, e, w in zip(other, esg, weeks):
            if w["labeled"]:
                assert abs(num(o.get("y")) + num(o.get("height")) + 2 - num(e.get("y"))) <= 0.0151  # three rounded values
        assert [t.text for t in by_class(svg, "dc-value")] == [str(w["judged"]) for w in weeks]

    def test_fills_and_draw_order(self):
        _, _, svg = self._setup()
        assert {b.get("fill") for b in by_class(svg, "dc-week-other")} == {charts.OTHER}
        assert {b.get("fill") for b in by_class(svg, "dc-week-esg")} == {charts.ESG}
        classes = [el.get("class") for el in svg.iter() if el.get("class") in ("dc-week-other", "dc-week-esg")]
        assert classes == ["dc-week-other", "dc-week-esg"] * 13

    def test_bars_run_left_to_right_by_week(self):
        _, _, svg = self._setup()
        xs = [num(b.get("x")) for b in by_class(svg, "dc-week-other")]
        assert xs == sorted(xs) and len(set(xs)) == 13

    def test_the_windows_weeks_and_only_they_are_outlined(self):
        weeks, figure, svg = self._setup()
        (outline,) = by_class(svg, "dc-week-window")
        assert outline.get("fill") == "none" and outline.get("stroke-dasharray")
        lo, hi = num(outline.get("x")), num(outline.get("x")) + num(outline.get("width"))
        inside = [lo <= num(b.get("x")) and num(b.get("x")) + num(b.get("width")) <= hi
                  for b in by_class(svg, "dc-week-other")]
        assert inside == [w["days_in_window"] > 0 for w in weeks]
        assert "the outlined weeks are this issue's (Nov 29, Dec 6)" in caption(figure)

    def test_the_caption_lists_every_week(self):
        weeks, figure, _ = self._setup()
        for w in weeks:
            d = date.fromisoformat(w["week_end"])
            assert f"week ending {d:%b} {d.day}: {w['judged']} ({w['labeled']} about ESG)" in caption(figure)

    def test_the_caption_does_not_compare_to_the_funnel(self):
        # D063: the funnel counts before near-duplicate removal, the weekly chart after
        _, figure, _ = self._setup()
        assert "159" not in caption(figure) and "funnel" not in caption(figure).lower()

    def test_all_zero_weeks(self):
        _, _, svg = self._setup(chart_pack(weeks=[(0, 0, 0)] * 13))
        assert {b.get("height") for b in by_class(svg, "dc-week-other") + by_class(svg, "dc-week-esg")} == {"0"}

    def test_a_partial_week_says_so(self):
        pack = chart_pack()
        pack["trends"][str(DAYS)]["weekly"][0]["days_in_trend"] = 3
        _, figure, _ = self._setup(rehash(pack))
        assert "week ending Sep 13: 20 (0 about ESG), 3 days only" in caption(figure)


class TestBrandContext:
    def _rows(self, svg):
        """Each category row's label y and its marks, each mark with its sentiment and top y."""
        labels = by_class(svg, "dc-row-label")
        marks = []
        for el in svg.iter():
            classes = (el.get("class") or "").split()
            if "dc-mark" in classes:
                top = num(el.get("cy")) - num(el.get("r")) if el.tag == "circle" else num(el.get("y")) - (
                    1 if el.get("fill") == "none" else 0)
                left = num(el.get("cx")) - num(el.get("r")) if el.tag == "circle" else num(el.get("x")) - (
                    1 if el.get("fill") == "none" else 0)
                marks.append({"sentiment": classes[1].removeprefix("dc-"), "y": top, "x": left, "el": el})
        bounds = [num(t.get("y")) for t in labels] + [float("inf")]
        rows = []
        for i, label in enumerate(labels):
            mine = [m for m in marks if bounds[i] < m["y"] < bounds[i + 1]]
            rows.append({"label": label.text, "marks": mine})
        assert sum(len(r["marks"]) for r in rows) == len(marks)  # every mark lies inside a row
        return rows

    def _expected(self, pack, brand):
        rows = {}
        for item in pack["trends"][str(DAYS)]["brand_items"][brand]:
            rows.setdefault(item["category"], []).append(item)
        return rows

    def test_marks_per_row_equal_the_packs_items(self):
        pack = chart_pack()
        _, svg = parse(charts.brand_context_svg(pack, DAYS, "Adidas"))
        rows = self._rows(svg)
        expected = self._expected(pack, "Adidas")
        assert [r["label"].split(" · ")[0] for r in rows] == ["Social", "Governance"]  # canonical order
        for row, category in zip(rows, ["social", "governance"]):
            for sentiment in ("negative", "neutral", "positive", "conflicting"):
                assert [m["sentiment"] for m in row["marks"]].count(sentiment) == sum(
                    1 for i in expected[category] if i["sentiment"] == sentiment)

    def test_sentiments_differ_in_shape_and_fill(self):
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        for el in by_class(svg, "dc-negative"):
            assert el.tag == "rect" and el.get("fill") == charts.NEGATIVE
        for el in by_class(svg, "dc-positive"):
            assert el.tag == "circle" and el.get("fill") == charts.POSITIVE
        for el in by_class(svg, "dc-neutral"):
            assert el.tag == "rect" and el.get("fill") == "none" and el.get("stroke") == "currentColor"
        elements = list(svg.iter())
        mixed = by_class(svg, "dc-conflicting")
        assert len(mixed) == 1
        for el in mixed:
            assert el.get("fill") == "none" and el.get("stroke") == "currentColor"
            half = elements[elements.index(el) + 1]
            assert half.get("class") == "dc-half" and half.get("fill") == charts.POSITIVE

    def test_marks_are_grouped_by_sentiment_then_date(self):
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        social = sorted(self._rows(svg)[0]["marks"], key=lambda m: m["x"])
        assert [m["sentiment"] for m in social] == ["negative"] * 3 + ["neutral"] * 2 + ["positive"] * 4 + ["conflicting"]

    def test_the_ring_marks_the_window_items(self):
        # Social sorted: a01, a03, a04 (negatives by date), a05, a07 (neutrals), then positives, a06:
        # the window's a04 and a07 are in columns 2 and 4; governance's a08 in column 0
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        rings = sorted((num(r.get("y")), num(r.get("x"))) for r in by_class(svg, "dc-ring"))
        x0 = charts.PAD + charts.RING
        first_row_y = rings[0][0]
        assert [x for y, x in rings if y == first_row_y] == [x0 + 2 * 20 - 3, x0 + 4 * 20 - 3]
        assert [x for y, x in rings if y != first_row_y] == [x0 - 3]

    def test_counts_are_visible_and_in_the_caption(self):
        figure, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        assert [t.text for t in by_class(svg, "dc-row-label")] == [
            "Social · 10 items · 2 in this issue", "Governance · 1 item · 1 in this issue"]
        text = caption(figure)
        assert "Social: 10 items (3 negative, 2 neutral, 4 positive, 1 mixed), 2 in this issue" in text
        assert "Adidas: 11 ESG items over the last 91 days, 3 of them in this issue" in text

    def test_the_legend_ring_swatch_is_filled(self):
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
        legend = by_class(svg, "dc-legend")
        assert any(el.get("fill") == charts.OTHER for el in legend)

    # #367: the legend and caption name the mixed mark only on a chart that draws one.
    def _legend(self, pack, brand):
        figure, svg = parse(charts.brand_context_svg(pack, DAYS, brand))
        legend = by_class(svg, "dc-legend")
        labels = [t.text for t in by_class(svg, "dc-legend-label")]
        return caption(figure), legend, labels, svg

    @staticmethod
    def _mixed_swatches(legend):
        # The mixed swatch's outline: the legend's one rect with no fill, a 2-unit stroke and no rx
        # (neutral's swatch and the ring's have rx)
        return [el for el in legend if el.tag == "rect" and el.get("fill") == "none"
                and el.get("stroke-width") == "2" and el.get("rx") is None]

    @pytest.mark.parametrize("brand_items, brand", [
        ({"Adidas": ADIDAS, "Under Armour": UNDER_ARMOUR}, "Under Armour"),
        ({"Adidas": [i for i in ADIDAS if i["sentiment"] != "conflicting"]}, "Adidas"),
    ])
    def test_a_chart_with_no_mixed_item_has_no_mixed_key(self, brand_items, brand):
        text, legend, labels, svg = self._legend(chart_pack(brand_items=brand_items), brand)
        assert labels == ["negative", "neutral", "positive", "in this issue"]
        assert self._mixed_swatches(legend) == []
        assert by_class(svg, "dc-half") == []  # no data mark is mixed, so any half fill is the legend's
        assert "mixed" not in text and "half-filled" not in text
        assert "a blue circle positive; a ring marks this issue's items." in text

    @pytest.mark.parametrize("brand_items", [
        {"Adidas": ADIDAS},  # the mixed item in the first row, outside the window
        # the only mixed item in a later row (Governance), in the window
        {"Adidas": [i for i in ADIDAS if i["sentiment"] != "conflicting"]
                   + [_item("a12", "2026-12-02", "governance", "conflicting", True)]},
    ])
    def test_a_chart_with_a_mixed_item_keeps_the_mixed_key(self, brand_items):
        text, legend, labels, svg = self._legend(chart_pack(brand_items=brand_items), "Adidas")
        assert labels == ["negative", "neutral", "positive", "mixed", "in this issue"]
        elements = list(svg.iter())
        outlined = self._mixed_swatches(legend)
        assert len(outlined) == 1
        half = elements[elements.index(outlined[0]) + 1]
        assert half.get("class") == "dc-half" and half.get("fill") == charts.POSITIVE
        assert "a blue circle positive, a half-filled square mixed; a ring marks this issue's items." in text

    def test_the_mixed_key_follows_the_chart_not_the_pack(self):
        # Adidas draws a mixed mark; Under Armour, in the same pack, does not
        pack = chart_pack()
        assert "mixed" in self._legend(pack, "Adidas")[2]
        assert "mixed" not in self._legend(pack, "Under Armour")[2]

    def test_the_brand_is_in_the_visible_title(self):
        _, svg = parse(charts.brand_context_svg(chart_pack(), DAYS, "Under Armour"))
        assert any(t.text == "Under Armour · last 91 days" for t in svg.iter("text"))

    def test_a_brand_with_no_items_is_refused(self):
        with pytest.raises(DigestInputError, match="no items"):
            charts.brand_context_svg(chart_pack(), DAYS, "Puma")

    @pytest.mark.parametrize("bad", [dict(ADIDAS[0], sentiment="mixed"), "oops", dict(ADIDAS[0], in_window="yes")])
    def test_a_malformed_item_is_refused(self, bad):
        with pytest.raises(DigestInputError):
            charts.brand_context_svg(chart_pack(brand_items={"Adidas": [bad]}), DAYS, "Adidas")

    def test_many_items_wrap_inside_the_canvas(self):
        many = [_item(f"m{i:03d}", "2026-10-01", "social", "negative") for i in range(40)]
        _, svg = parse(charts.brand_context_svg(chart_pack(brand_items={"Nike": many}), DAYS, "Nike"))
        marks = by_class(svg, "dc-mark")
        assert len(marks) == 40
        assert max(num(m.get("x")) for m in marks) + charts.SQ <= charts.WIDTH
        assert len({m.get("y") for m in marks}) == 3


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
        for token in ("{{", "{%", "{:", "$$", "<style", "<!--", "<desc"):
            assert token not in block
        assert not re.search(r":[\w+-]+:", re.sub(r"<[^>]*>", "", block))  # jemoji shortcodes
        assert "/>" not in block.replace(" />", "")  # void elements as kramdown writes them
        figure, svg = parse(block)
        for el in figure.iter():
            if el.get("id"):
                assert el.get("id").startswith("digest-chart-")
        assert svg.get("aria-labelledby") == svg.find("title").get("id")

    @pytest.mark.parametrize("chart_id", ["funnel", "weekly", "brand:Adidas"])
    def test_legible_at_phone_width_and_not_huge_on_a_desktop(self, chart_id):
        _, svg = parse(charts.render_blocks(chart_pack(), DAYS)[chart_id])
        assert svg.get("viewBox").split()[2] == str(charts.WIDTH)
        assert f"max-width:{charts.MAX_WIDTH_PX}px" in svg.get("style")
        sizes = [int(t.get("font-size")) for t in svg.iter("text")]
        assert min(sizes) * charts.PHONE_PX / charts.WIDTH >= 11
        assert max(sizes) * charts.MAX_WIDTH_PX / charts.WIDTH <= 17
        assert charts.SQ * charts.PHONE_PX / charts.WIDTH >= 10

    def test_names_are_escaped(self):
        items = {brand: [_item("x", "2026-11-30", "social", "negative", True)] for brand in [*BRANDS, "A&B <C>"]}
        blocks = charts.render_blocks(chart_pack(brand_items=items), DAYS)
        assert "A&amp;B &lt;C&gt;" in blocks["brand:A&B <C>"]
        for brand in [*BRANDS, "A&B <C>"]:
            _, svg = parse(blocks["brand:" + brand])
            assert svg.find("title").text == f"{brand} · last {DAYS} days"

    def test_only_fixed_colors_and_current_color(self):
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
        allowed = set(charts.FIXED_COLORS) | {"currentColor", "none"}
        for block in charts.render_blocks(chart_pack(), DAYS).values():
            _, svg = parse(block)
            for el in svg.iter():
                for attr in ("fill", "stroke"):
                    if el.get(attr) is not None:
                        assert el.get(attr) in allowed, (el.tag, attr, el.get(attr))
                if el.tag == "text":
                    assert el.get("fill") == "currentColor"

    def test_a_1_0_pack_is_refused(self):
        with pytest.raises(DigestInputError, match="no chart data"):
            charts.render_blocks(make_pack(trend_days=(DAYS,)), DAYS)

    def test_a_1_1_pack_missing_a_section_is_refused(self):
        pack = chart_pack()
        del pack["trends"][str(DAYS)]["weekly"]
        with pytest.raises(DigestInputError, match="has no weekly"):
            charts.render_blocks(rehash(pack), DAYS)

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


@pytest.fixture
def expected():
    return charts.render_blocks(chart_pack(), DAYS)


class TestMarkers:
    def test_fill_then_verify_round_trip(self, expected):
        text, missing = charts.fill(marked(*ALL), expected)
        assert missing == []
        assert charts.verify(text, expected, require_all=True) == []
        assert charts.fill(text, expected) == (text, [])  # idempotent

    def test_fill_leaves_every_byte_outside_the_markers(self, expected):
        source = marked("funnel", "weekly", before="Before  \n\n  odd spacing\t", after="After.\n\n\n")
        text, _ = charts.fill(source, expected)
        block = re.compile(r"<!-- digest-chart: [^>]* -->\n.*?<!-- /digest-chart -->", re.DOTALL)
        assert block.split(text) == block.split(source)
        assert len(block.findall(text)) == 2

    def test_fill_reports_missing_charts(self, expected):
        _, missing = charts.fill(marked("funnel"), expected)
        assert missing == ["weekly", "brand:Adidas", "brand:Under Armour"]

    @pytest.mark.parametrize("edit", [
        lambda t: re.sub(r'(class="dc-week-other"[^>]* height=")[\d.]+', r"\g<1>99", t, count=1),
        lambda t: t.replace("mentioned a brand we track", "mentioned a brand", 1),
        lambda t: t.replace("From news coverage to ESG news", "From news to ESG news", 1),
        lambda t: t.replace('<figure class="digest-figure" id="digest-chart-funnel">',
                            '<figure class="digest-figure" id="digest-chart-funnel" hidden>', 1),
        lambda t: t.replace("</figcaption>\n</figure>", "</figcaption> \n</figure>", 1),
    ], ids=["bar-height", "caption", "title", "figure-line", "trailing-space"])
    def test_any_change_to_a_block_is_caught(self, expected, edit):
        text, _ = charts.fill(marked(*ALL), expected)
        tampered = edit(text)
        assert tampered != text
        findings = charts.verify(tampered, expected, require_all=True)
        assert len(findings) == 1 and "does not match the pack" in findings[0]

    def test_an_empty_block_is_a_finding_only_in_a_post(self, expected):
        assert charts.verify(marked("funnel"), expected, require_all=False) == []
        assert any("chart funnel is empty" in f for f in charts.verify(marked("funnel"), expected, require_all=True))

    def test_unknown_ids_and_brands_without_items(self, expected):
        findings = charts.verify(marked("brand:Puma", "pie"), expected, require_all=False)
        assert any("brand:Puma names a brand with no items" in f for f in findings)
        assert any("unknown chart id 'pie'" in f for f in findings)
        with pytest.raises(DigestInputError, match="brand:Puma"):
            charts.fill(marked("brand:Puma"), expected)

    def test_require_all_reports_missing_only_for_a_post(self, expected):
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
        ("<!-- digest-chart: funnel -->\n<!-- /digest-chart -->\n\n<!-- digest-chart: funnel -->\n<!-- /digest-chart -->\n", "marked twice"),
        ("<!--digest-chart: funnel-->\n", "not in the form"),
        ("text <!-- digest-chart: funnel -->\n", "not in the form"),
        ("<!-- digest-chart: funnel -->\n<!-- note -->\n<!-- /digest-chart -->\n", "HTML comment inside chart funnel"),
        ("Para.\n<!-- digest-chart: funnel -->\n<!-- /digest-chart -->\n", "needs a blank line before it"),
        ("<!-- digest-chart: funnel -->\n<!-- /digest-chart -->\nPara.\n", "needs a blank line after its closing marker"),
    ])
    def test_structure_findings(self, expected, text, finding):
        _, findings = charts.parse_markers(text)
        assert any(finding in f for f in findings), findings
        with pytest.raises(DigestInputError):
            charts.fill(text, expected)

    def test_excise_blanks_blocks_and_keeps_line_numbers(self, expected):
        text, _ = charts.fill(marked(*ALL), expected)
        cut = charts.excise(text)
        assert cut.count("\n") == text.count("\n")
        assert "<svg" not in cut and "digest-chart" not in cut
        assert cut.startswith("Intro.") and cut.rstrip().endswith("Outro.")


class TestCheckCharts:
    def test_a_post_on_a_1_1_pack_needs_every_chart(self):
        findings = charts.check_charts(marked(), chart_pack(), DAYS, post=True)
        assert len(findings) == 4 and all("has no marker" in f for f in findings)

    def test_a_draft_holding_some_charts_is_verified_without_the_rest(self, expected):
        text, _ = charts.fill(marked("funnel"), expected)
        assert charts.check_charts(text, chart_pack(), DAYS, post=False) == []
        assert charts.check_charts(text, chart_pack(), DAYS, post=True) == [
            "chart weekly has no marker in the post",
            "chart brand:Adidas has no marker in the post",
            "chart brand:Under Armour has no marker in the post",
        ]

    def test_a_drafts_empty_pair_still_has_its_id_checked(self):
        findings = charts.check_charts(marked("funnel", "brand:Nobody", "bogus"), chart_pack(), DAYS, post=False)
        assert len(findings) == 2
        assert any("brand:Nobody names a brand with no items" in f for f in findings)
        assert any("unknown chart id 'bogus'" in f for f in findings)
        assert charts.check_charts(marked(*ALL), chart_pack(), DAYS, post=False) == []

    def test_a_drafts_empty_pairs_count_as_absent(self):
        # As the render step writes them for prompt v0.3.0 (#360); a raw draft is never filled
        assert charts.check_charts(marked(*ALL), chart_pack(), None, post=False) == []

    def test_a_draft_without_markers_has_nothing_to_check(self):
        assert charts.check_charts(marked(), chart_pack(), None, post=False) == []

    def test_a_filled_marker_needs_the_files_trend_days(self, expected):
        text, _ = charts.fill(marked("funnel"), expected)
        with pytest.raises(DigestInputError, match="digest_trend_days"):
            charts.check_charts(text, chart_pack(), None, post=False)

    def test_a_1_0_pack_admits_no_marker(self):
        pack = make_pack(trend_days=(DAYS,))
        assert charts.check_charts(marked(), pack, None, post=True) == []
        assert any("no chart data" in f for f in charts.check_charts(marked("funnel"), pack, None, post=True))

    def test_a_1_1_pack_missing_a_section_fails_closed_for_a_post(self):
        pack = chart_pack()
        del pack["trends"][str(DAYS)]["brand_items"]
        with pytest.raises(DigestInputError, match="has no brand_items"):
            charts.check_charts(marked(), rehash(pack), DAYS, post=True)


# ---------------------------------------------------------------- the CLI


def write_post(tmp_path, pack, body, trend_days=DAYS, name="post.md"):
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(render_pack(pack), encoding="utf-8")
    lines = ["---", "layout: post", 'title: "T"', f'digest_pack_sha256: "{pack["content_sha256"]}"']
    if trend_days is not None:
        lines.append(f"digest_trend_days: {trend_days}")
    post = tmp_path / name
    post.write_text("\n".join(lines) + "\n---\n\n" + body, encoding="utf-8")
    return post, pack_path


def write_raw_draft(tmp_path, pack, body):
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(render_pack(pack), encoding="utf-8")
    draft = tmp_path / "draft.raw.md"
    draft.write_text(
        f'---\ndigest_pack_sha256: "{pack["content_sha256"]}"\ndigest_trend_days: {DAYS}\n---\n\n' + body,
        encoding="utf-8",
    )
    return draft, pack_path


TABLES = {182: ([(90 + i, 30 + i, i // 3) for i in range(26)], {"Adidas": ADIDAS[:3], "Nike": UNDER_ARMOUR})}


class TestChartsCommand:
    def _charts(self, post, pack_path, *extra):
        return digest_issue.main(["charts", "--pack", str(pack_path), "--post", str(post), *extra])

    def test_write_fills_the_post_and_check_passes(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        assert self._charts(post, pack_path) == 1
        assert self._charts(post, pack_path, "--write") == 0
        assert "Charts written into" in capsys.readouterr().out
        assert "<svg" in post.read_text()
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 0
        assert "Charts: 0 finding(s)" in capsys.readouterr().out

    def test_a_second_write_says_nothing_was_written(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        self._charts(post, pack_path, "--write")
        capsys.readouterr()
        self._charts(post, pack_path, "--write")
        assert "already match" in capsys.readouterr().out

    def test_no_markers_says_nothing_was_written(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), "Body.\n")
        assert self._charts(post, pack_path, "--write") == 1
        out = capsys.readouterr().out
        assert "No chart markers" in out and "Charts written" not in out

    def test_the_trend_table_is_the_posts(self, tmp_path):
        pack = chart_pack(tables=TABLES)
        post, pack_path = write_post(tmp_path, pack, marked("funnel", "weekly", "brand:Adidas", "brand:Nike"), trend_days=182)
        assert self._charts(post, pack_path, "--write") == 0
        blocks_182, blocks_91 = charts.render_blocks(pack, 182), charts.render_blocks(pack, DAYS)
        assert blocks_182["weekly"] != blocks_91["weekly"]
        assert blocks_182["weekly"] in post.read_text()

    def test_a_post_filled_from_another_table_fails_check(self, tmp_path):
        pack = chart_pack(tables=TABLES)
        body, _ = charts.fill(marked(*ALL), charts.render_blocks(pack, DAYS))
        post, pack_path = write_post(tmp_path, pack, body, trend_days=182)
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1

    def test_the_write_is_atomic_and_keeps_the_files_mode(self, tmp_path, monkeypatch):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        os.chmod(post, 0o644)
        calls = []
        real_replace = os.replace
        monkeypatch.setattr(digest_issue.os, "replace", lambda src, dst: (calls.append((src, dst)), real_replace(src, dst)))
        assert self._charts(post, pack_path, "--write") == 0
        assert len(calls) == 1 and calls[0][1] == post and os.path.dirname(calls[0][0]) == str(post.parent)
        assert stat.S_IMODE(post.stat().st_mode) == 0o644

    def test_a_failed_write_leaves_the_post_and_no_temp_file(self, tmp_path, monkeypatch):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        before = post.read_bytes()

        class Broken:
            def __init__(self, fd, *args, **kwargs):
                os.close(fd)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def write(self, text):
                raise OSError("disk full")

        monkeypatch.setattr(digest_issue.os, "fdopen", Broken)
        assert self._charts(post, pack_path, "--write") == 2
        assert post.read_bytes() == before
        assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    def test_a_symlinked_post_is_refused(self, tmp_path):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        link = tmp_path / "link.md"
        link.symlink_to(post)
        assert self._charts(link, pack_path, "--write") == 2
        assert link.is_symlink()

    def test_a_missing_marker_exits_1_after_writing_the_rest(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked("funnel", "weekly"))
        assert self._charts(post, pack_path, "--write") == 1
        assert "CHART chart brand:Adidas has no marker in the post" in capsys.readouterr().out
        assert post.read_text().count("<svg") == 2

    def test_check_reports_a_tampered_chart(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        self._charts(post, pack_path, "--write")
        post.write_text(post.read_text().replace(">159<", ">160<", 1))
        capsys.readouterr()
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        assert "CHART line" in capsys.readouterr().out

    def test_check_still_reports_raw_html_outside_a_chart(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL, after="<span>Nike</span> cut jobs."))
        self._charts(post, pack_path, "--write")
        capsys.readouterr()
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        out = capsys.readouterr().out
        assert "UNPARSED" in out and "Charts: 0 finding(s)" in out

    def test_check_reports_syntax_by_the_files_line_after_a_chart(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL, after="{% include x.html %}"))
        self._charts(post, pack_path, "--write")
        capsys.readouterr()
        digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)])
        lines = post.read_text().split("\n")
        expected_line = next(i for i, line in enumerate(lines, start=1) if "{% include" in line)
        assert f"SYNTAX (line {expected_line})" in capsys.readouterr().out

    def test_a_post_without_charts_on_a_1_1_pack_fails_check(self, tmp_path, capsys):
        post, pack_path = write_post(tmp_path, chart_pack(), "Body.\n")
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        assert "Charts: 4 finding(s)" in capsys.readouterr().out

    def test_a_raw_draft_with_empty_pairs_or_some_charts_passes(self, tmp_path, capsys):
        draft, pack_path = write_raw_draft(tmp_path, chart_pack(), marked(*ALL))
        assert digest_issue.main(["check", "--draft", str(draft), "--pack", str(pack_path)]) == 0
        assert "Charts: 0 finding(s)" in capsys.readouterr().out
        body, _ = charts.fill(marked("funnel", "weekly"), charts.render_blocks(chart_pack(), DAYS))
        draft, pack_path = write_raw_draft(tmp_path, chart_pack(), body)
        assert digest_issue.main(["check", "--draft", str(draft), "--pack", str(pack_path)]) == 0

    def test_other_pack_refused(self, tmp_path, capsys):
        post, _ = write_post(tmp_path, chart_pack(), marked(*ALL))
        other = tmp_path / "other.json"
        other.write_text(render_pack(chart_pack(collected=200)), encoding="utf-8")
        assert self._charts(post, other, "--write") == 2
        assert "records digest_pack_sha256" in capsys.readouterr().err

    def test_no_trend_days_refused(self, tmp_path):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL), trend_days=None)
        assert self._charts(post, pack_path) == 2
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 2

    def test_bad_structure_writes_nothing(self, tmp_path):
        post, pack_path = write_post(tmp_path, chart_pack(), "<!-- digest-chart: funnel -->\nno close\n")
        before = post.read_bytes()
        assert self._charts(post, pack_path, "--write") == 2
        assert post.read_bytes() == before

    def test_a_malformed_pack_is_refused_not_a_traceback(self, tmp_path):
        pack = chart_pack()
        pack["trends"][str(DAYS)]["brand_items"]["Adidas"] = "oops"
        post, pack_path = write_post(tmp_path, rehash(pack), marked(*ALL))
        assert self._charts(post, pack_path, "--write") == 2

    def test_preview_shows_each_chart_in_both_themes_and_at_phone_width(self, tmp_path):
        post, pack_path = write_post(tmp_path, chart_pack(), marked(*ALL))
        page = tmp_path / "preview.html"
        self._charts(post, pack_path, "--preview", str(page))
        text = page.read_text()
        assert text.count("background:#1c1c1d") == 4
        assert text.count(f"width:{charts.PHONE_PX}px") == 4
        assert text.count("<svg") == 12


def _span(text_el):
    """A label's extent under the same conservative glyph bound, from its own anchor."""
    width = len(text_el.text) * 0.62 * int(text_el.get("font-size"))
    x, anchor = num(text_el.get("x")), text_el.get("text-anchor")
    return {"start": (x, x + width), "end": (x - width, x), "middle": (x - width / 2, x + width / 2)}[anchor]


@pytest.mark.parametrize("n", [1, 2, 13, 14, 26, 52])
def test_weekly_labels_never_overlap_and_stay_on_the_canvas(n):
    weeks = [(300 + i, 100 + 7 * i, i) for i in range(n)]  # three-digit values
    _, svg = parse(charts.weekly_svg(chart_pack(weeks=weeks), DAYS))
    bars = by_class(svg, "dc-week-other")
    for cls in ("dc-date", "dc-value"):
        spans = sorted(_span(t) for t in by_class(svg, cls))
        assert all(a[1] + 4 <= b[0] for a, b in zip(spans, spans[1:])), (cls, spans)
        assert all(0 <= lo and hi <= charts.WIDTH for lo, hi in spans), (cls, spans)
    dates = by_class(svg, "dc-date")
    # The last week is always labeled, under its own bar
    last = bars[-1]
    lo, hi = _span(dates[-1])
    assert lo <= num(last.get("x")) + num(last.get("width")) and hi >= num(last.get("x"))
    assert dates[-1].text == charts._short(date(2026, 12, 6))
    # Values on every bar or on none
    assert len(by_class(svg, "dc-value")) in (0, n)


def test_values_are_dropped_when_a_bar_is_too_narrow_and_kept_at_13_weeks():
    _, svg13 = parse(charts.weekly_svg(chart_pack(), DAYS))
    assert len(by_class(svg13, "dc-value")) == 13
    _, svg26 = parse(charts.weekly_svg(chart_pack(weeks=[(60, 20 + i, 0) for i in range(26)]), DAYS))
    assert by_class(svg26, "dc-value") == []


@pytest.mark.parametrize("n", [13, 14, 26, 52])
def test_each_date_label_sits_under_its_own_week(n):
    weeks = [(300 + i, 100 + 7 * i, i) for i in range(n)]
    _, svg = parse(charts.weekly_svg(chart_pack(weeks=weeks), DAYS))
    bars = by_class(svg, "dc-week-other")
    first = date(2026, 12, 6) - timedelta(weeks=n - 1)
    index = {charts._short(first + timedelta(weeks=i)): i for i in range(n)}
    assert len(index) == n  # every week's label is distinct, so a label names one bar
    dates = by_class(svg, "dc-date")
    assert dates[-1].text == charts._short(date(2026, 12, 6))
    for label in dates:
        bar = bars[index[label.text]]
        x, lo, hi = num(label.get("x")), num(bar.get("x")), num(bar.get("x")) + num(bar.get("width"))
        anchor = label.get("text-anchor")
        if anchor == "middle":
            assert abs(x - (lo + hi) / 2) <= 0.0101, (label.text, x, lo, hi)
        elif anchor == "start":
            assert abs(x - lo) <= 0.0051, (label.text, x, lo)
        else:
            assert anchor == "end" and abs(x - hi) <= 0.0101, (label.text, x, hi)


# ---------------------------------------------------------------- guards added for the acceptance gate's survivors


def test_the_verb_after_of_those_agrees_with_the_labeled_count():
    figure, _ = parse(charts.funnel_svg(chart_pack(collected=50, judged=20, labeled=1)))
    assert "20 were about the brands themselves, and 1 of those was about" in caption(figure)


def test_a_small_esg_part_is_drawn_at_least_two_units_tall():
    weeks = [(300, 200, 1)] + [(60 + i, 20 + i, 0) for i in range(12)]  # scale 0.7: one article is 0.7 units
    _, svg = parse(charts.weekly_svg(chart_pack(weeks=weeks), DAYS))
    assert by_class(svg, "dc-week-esg")[0].get("height") == str(charts.MIN_PART)


def test_values_are_all_or_none_when_their_widths_differ():
    # At 14 weeks a two-digit value fits a slot and a three-digit one does not
    weeks = [(300, 95 + i, 0) for i in range(14)]
    _, svg = parse(charts.weekly_svg(chart_pack(weeks=weeks), DAYS))
    assert len(by_class(svg, "dc-value")) in (0, 14)


def test_marks_within_a_sentiment_group_run_by_date():
    # a02 is the latest positive by date (Dec 1) but the earliest by article id
    items = [dict(i, in_window=True) if i["article_id"] == "a02" else i for i in ADIDAS]
    _, svg = parse(charts.brand_context_svg(chart_pack(brand_items={"Adidas": items}), DAYS, "Adidas"))
    rings = sorted((num(r.get("y")), num(r.get("x"))) for r in by_class(svg, "dc-ring"))
    x0 = charts.PAD + charts.RING
    first_row = [x for y, x in rings if y == rings[0][0]]
    # 3 negatives, 2 neutrals, then positives a09, a10, a11, a02: a02 in column 8
    assert first_row == [x0 + 2 * 20 - 3, x0 + 4 * 20 - 3, x0 + 8 * 20 - 3]


def test_zero_counts_are_left_out_of_the_caption():
    figure, _ = parse(charts.brand_context_svg(chart_pack(), DAYS, "Adidas"))
    assert "Governance: 1 item (1 negative), 1 in this issue, too few to call a trend." in caption(figure)


def test_brand_chart_ids_are_alphabetical_ignoring_case():
    pack = chart_pack(brand_items={"ASICS": UNDER_ARMOUR, "Adidas": ADIDAS})
    assert charts.expected_ids(pack, DAYS) == [charts.FUNNEL, charts.WEEKLY, "brand:Adidas", "brand:ASICS"]


class TestTooFew:
    """Below the pack's min_n a category row says there are too few to call a trend (#360, D065)."""

    def _caption(self, n, min_n=5):
        items = [_item(f"s{i:02d}", f"2026-10-{i + 1:02d}", "social", "negative") for i in range(n)]
        pack = chart_pack(brand_items={"Nike": items})
        pack["provenance"]["arguments"]["min_n"] = min_n
        figure, _ = parse(charts.brand_context_svg(rehash(pack), DAYS, "Nike"))
        return caption(figure)

    def test_a_row_at_min_n_states_counts_only(self):
        text = self._caption(5)
        assert text.endswith("Social: 5 items (5 negative).") and charts.TOO_FEW not in text

    def test_a_row_one_below_min_n_is_too_few(self):
        assert self._caption(4).endswith("Social: 4 items (4 negative), too few to call a trend.")

    def test_the_gate_is_the_packs_min_n(self):
        assert charts.TOO_FEW not in self._caption(4, min_n=4)
        assert charts.TOO_FEW in self._caption(5, min_n=6)

    def test_the_too_few_wording_is_the_specs(self):
        assert charts.TOO_FEW == "too few to call a trend"


def test_the_footer_and_the_funnel_caption_share_one_wording():
    from src.digest.draft import methods_footer, load_prompt

    pack = chart_pack()
    figure, _ = parse(charts.funnel_svg(pack))
    assert caption(figure) == charts.funnel_caption(pack)
    assert charts.funnel_caption(pack) in methods_footer(pack, load_prompt("v0.3.0"), DAYS)


@pytest.mark.parametrize("edit", [
    lambda t: t.replace('\n<figure class="digest-figure" id="digest-chart-funnel">',
                        '\n    <figure class="digest-figure" id="digest-chart-funnel">', 1),
    lambda t: t.replace("</figure>\n<!-- /digest-chart -->", "</figure>\n\n<!-- /digest-chart -->", 1),
], ids=["indented-figure", "blank-line-before-close"])
def test_a_whitespace_change_at_a_blocks_edge_is_caught(expected, edit):
    # An indented <figure> line is a code block to kramdown; the block must equal the generated bytes
    text, _ = charts.fill(marked(*ALL), expected)
    tampered = edit(text)
    assert tampered != text
    assert any("does not match the pack" in f for f in charts.verify(tampered, expected, require_all=True))


def test_a_draft_with_a_broken_marker_and_no_trend_days_is_not_passed():
    with pytest.raises(DigestInputError, match="digest_trend_days"):
        charts.check_charts("<!-- digest-chart: funnel -->\nx\n", chart_pack(), None, post=False)


def test_the_charts_categories_are_the_packs():
    # Moved here from src/digest/card.py with #365 (D069): card depends on charts, never the reverse
    from src.digest.pack import CATEGORIES as PACK_CATEGORIES

    assert {key for key, _ in charts.CATEGORIES} == {key for key, _, _ in PACK_CATEGORIES}
    assert charts.CATEGORY_LABELS["digital_transformation"] == "Digital"


def test_charts_refuses_to_import_when_its_categories_drift_from_the_packs():
    # The import-time check itself, not only the invariant above: run in a fresh interpreter so the
    # patched pack categories cannot leak into this process's modules
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import src.digest.pack as pack\n"
        "pack.CATEGORIES = pack.CATEGORIES[:-1]\n"
        "try:\n"
        "    import src.digest.charts\n"
        "except ImportError as e:\n"
        "    print('refused:', e)\n"
        "else:\n"
        "    print('imported')\n"
    )
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("refused: src.digest.charts.CATEGORIES does not match"), done.stdout
