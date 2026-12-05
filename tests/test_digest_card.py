"""The digest issue's OG-card brief from its pack (#343, D060): src/digest/card.py and `digest_issue.py card`."""

import importlib.util
import tomllib
from pathlib import Path

import pytest

from src.digest.card import card_brief
from src.digest.changes import DigestInputError
from src.digest.pack import render_pack
from tests.test_digest_changes import _counts, make_pack, rehash
from tests.test_digest_issue import digest_issue

ROOT = Path(__file__).resolve().parent.parent


def _load_renderer():
    # Pillow is imported plainly by the renderer: a missing one fails this test loudly, never skips it
    spec = importlib.util.spec_from_file_location("render_og_card", ROOT / "tooling" / "render-og-card.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def card_pack(categories=None, share=None, trend_days=(90,), **funnel):
    """A pack whose window funnel and trend categories the card reads; min_n is 5."""
    pack = make_pack(start="2026-11-20", end="2026-12-03", min_n=5, trend_days=trend_days)
    categories = categories if categories is not None else {
        "environmental": _counts(positive=6),
        "social": _counts(negative=10, positive=7),
        "governance": _counts(neutral=4),
        "digital_transformation": _counts(positive=6),
    }
    for table in pack["trends"].values():
        table["tallies"]["categories"] = categories
    pack["funnel"] = {"collected": funnel.get("collected", 170)}
    pack["esg_share"] = share if share is not None else {
        "judged_articles": 83, "labeled_judged_articles": 9, "share": 0.108434,
    }
    pack["dedup"]["after"] = funnel.get("after", 8)
    return rehash(pack)


def brief(pack, trend_days=None):
    return tomllib.loads(card_brief(pack, trend_days, share_min_labeled=3))


def rows(parsed, index):
    return [list(row) for row in parsed["panel"][index]["rows"]]


class TestFunnelPanel:
    def test_each_row_is_one_pack_field_in_the_posts_wording(self):
        parsed = brief(card_pack())
        assert rows(parsed, 0) == [
            ["Articles collected", "170"],
            ["Judged sportswear", "83"],
            ["With ESG content", "9 of 83"],
            ["Labeled, deduplicated", "8"],
        ]
        assert parsed["panel"][0]["sublabel"] == "14 days"

    def test_the_share_is_counts_never_a_percent(self):
        text = card_brief(card_pack(), None, 3)
        assert "%" not in text and "0.108" not in text

    def test_a_null_share_says_none_judged(self):
        parsed = brief(card_pack(share={"judged_articles": 0, "labeled_judged_articles": 0, "share": None}))
        assert rows(parsed, 0)[2] == ["With ESG content", "none judged"]

    def test_a_missing_field_is_refused(self):
        pack = card_pack()
        del pack["dedup"]["after"]
        with pytest.raises(DigestInputError, match="after"):
            card_brief(rehash(pack), None, 3)

    def test_a_count_that_is_not_a_count_is_refused(self):
        pack = card_pack()
        pack["funnel"]["collected"] = "170"
        with pytest.raises(DigestInputError, match="funnel.collected"):
            card_brief(rehash(pack), None, 3)


class TestTrendPanel:
    def test_rows_reaching_min_n_show_their_items_in_card_order(self):
        parsed = brief(card_pack())
        assert rows(parsed, 1) == [
            ["Environmental", "6 items"],
            ["Social", "17 items"],
            ["Governance", ""],  # 4 < min_n 5: the post does not report it
            ["Digital", "6 items"],
        ]
        assert parsed["panel"][1]["sublabel"] == "90 days · n ≥ 5"

    def test_digital_transformation_shows_as_digital(self):
        parsed = brief(card_pack(categories={"digital_transformation": _counts(neutral=5)}))
        assert ["Digital", "5 items"] in rows(parsed, 1)

    def test_a_category_absent_from_the_pack_is_blank(self):
        parsed = brief(card_pack(categories={"social": _counts(negative=5)}))
        assert rows(parsed, 1) == [["Environmental", ""], ["Social", "5 items"], ["Governance", ""], ["Digital", ""]]

    def test_no_row_reaching_min_n_says_so(self):
        parsed = brief(card_pack(categories={"social": _counts(negative=4)}))
        assert rows(parsed, 1) == [["No category reached n ≥ 5", ""], ["", ""], ["", ""], ["", ""]]

    def test_the_posts_trend_table_is_used(self):
        pack = card_pack(trend_days=(60, 90))
        pack["trends"]["60"]["tallies"]["categories"] = {"social": _counts(negative=5)}
        pack = rehash(pack)
        assert rows(brief(pack, 60), 1)[1] == ["Social", "5 items"]
        assert rows(brief(pack, 90), 1)[1] == ["Social", "17 items"]
        assert brief(pack, 60)["panel"][1]["sublabel"].startswith("60 days")

    def test_several_tables_without_trend_days_are_refused(self):
        with pytest.raises(DigestInputError, match="choose one with --trend-days"):
            card_brief(card_pack(trend_days=(60, 90)), None, 3)

    def test_a_trend_days_the_pack_lacks_is_refused(self):
        with pytest.raises(DigestInputError, match="no 30-day trend table"):
            card_brief(card_pack(trend_days=(60, 90)), 30, 3)


class TestBrief:
    def test_title_and_subhead_name_the_window(self):
        card = brief(card_pack())["card"]
        assert card["title"] == ["Sportswear Sustainability", "Review · Dec 3, 2026"]
        assert card["subhead"] == "ESG news on about 50 sportswear brands, Nov 20 – Dec 3, 2026"
        assert card["series_mark"] == "Sportswear Sustainability Review"

    def test_a_window_crossing_a_year_names_both_years(self):
        pack = card_pack()
        pack["window"] = {"start": "2026-12-24", "end": "2027-01-06", "days": 14}
        assert brief(rehash(pack))["card"]["subhead"].endswith("Dec 24, 2026 – Jan 6, 2027")

    def test_the_brief_records_its_pack(self):
        pack = card_pack()
        assert pack["content_sha256"] in card_brief(pack, None, 3).splitlines()[0]

    def test_same_pack_same_bytes(self):
        assert card_brief(card_pack(), None, 3) == card_brief(card_pack(), None, 3)

    def test_a_tampered_pack_is_refused(self):
        pack = card_pack()
        pack["funnel"]["collected"] = 999
        with pytest.raises(DigestInputError, match="content_sha256"):
            card_brief(pack, None, 3)

    def test_a_window_date_that_is_not_a_date_is_refused(self):
        pack = card_pack()
        pack["window"]["start"] = 'bad"date'
        with pytest.raises(DigestInputError, match="YYYY-MM-DD"):
            card_brief(rehash(pack), None, 3)

    def test_toml_strings_escape_quotes_and_backslashes(self):
        from src.digest.card import _rows_toml, _toml_string

        assert tomllib.loads(f'x = "{_toml_string(chr(34) + chr(92))}"')["x"] == '"\\'
        assert tomllib.loads("r = " + _rows_toml([['a"b', "c\\d"]]))["r"] == [['a"b', "c\\d"]]

    def test_an_unfilled_placeholder_is_refused(self):
        template = '[card]\ntitle = ["{end}", "{unknown}"]\n'
        with pytest.raises(DigestInputError, match="unknown"):
            card_brief(card_pack(), None, 3, template=template)

    def test_the_renderer_accepts_the_brief(self):
        renderer = _load_renderer()
        svg = renderer.build_svg(brief(card_pack()))
        assert "Review · Dec 3, 2026" in svg and "9 of 83" in svg and "17 items" in svg
        assert "{{" not in svg

    def test_the_renderer_accepts_the_no_row_brief(self):
        renderer = _load_renderer()
        renderer.build_svg(brief(card_pack(categories={})))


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
        pack = card_pack()
        out = tmp_path / "images" / "slug" / "og-card.toml"
        code = digest_issue.main(["card", "--pack", str(self._pack_file(tmp_path, pack)), "--out", str(out)])
        assert code == 0
        assert tomllib.loads(out.read_text(encoding="utf-8"))["panel"][0]["rows"][2] == ["With ESG content", "9 of 83"]
        assert "render-og-card.py" in capsys.readouterr().out

    def test_an_existing_out_is_refused_without_force(self, tmp_path, capsys):
        out = tmp_path / "og-card.toml"
        out.write_text("kept", encoding="utf-8")
        pack_path = self._pack_file(tmp_path, card_pack())
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out)]) == 2
        assert out.read_text(encoding="utf-8") == "kept"
        assert "--force" in capsys.readouterr().err
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out), "--force"]) == 0
        assert out.read_text(encoding="utf-8") != "kept"

    def test_several_tables_without_trend_days_are_refused(self, tmp_path):
        out = tmp_path / "og-card.toml"
        pack_path = self._pack_file(tmp_path, card_pack(trend_days=(60, 90)))
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out)]) == 2
        assert not out.exists()
        assert digest_issue.main(["card", "--pack", str(pack_path), "--out", str(out), "--trend-days", "90"]) == 0
