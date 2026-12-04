"""Digest views fixed by prompt version, and view 2's trend levels (#312 PR2, D054). No network.

The golden tests pin each version's full request (``request_sha256``) on a fixed pair of packs, so
a change to what a version sends, by its prompt files or by the code that builds its view, fails
here. The round-trip tests in test_draft_digest.py build the request twice with the same code and
cannot see such a change.
"""

import copy
import json
import string

import pytest

from src.digest.changes import (
    DigestInputError,
    check_predecessor,
    prompt_view,
    prompt_view_v2,
    trend_changes,
    trend_levels,
)
from src.digest.draft import DigestPrompt, build_request, load_prompt, methods_footer, request_sha256
from src.digest.pack import DEFAULT_MIN_N, DEFAULT_TREND_DAYS, canonical_json, content_hash

# request_sha256 of each version over golden_pack() with and without golden_previous().
# v0.1.0's were computed on the code PR1 merged (336ed0d), before views existed; v0.2.0's on its
# first version, after checking its levels block against the fixture by hand; v0.2.1 is v0.2.0's
# view with revised rules.
GOLDEN = {
    ("v0.1.0", True): "ebc6f842cfe315da405f93564d5e001286256c2d400fc612c34881e328069531",
    ("v0.1.0", False): "9fb25c8987dab4e033c45dfa155db74326ef9b3070a5d14728492550278f2294",
    ("v0.2.0", True): "22dc84e0bcfdb86210339879c4123219fbb3749a4ef143595f3ff586352c31fb",
    ("v0.2.0", False): "85a87a8232ef5dfb058124fe6169e98f971842f06a962b2dd4bea374082ff0ce",
    ("v0.2.1", True): "7b500af9870db68f31674f41ac5b25730485c611422a3ce7713f0811b5470a42",
    ("v0.2.1", False): "cfed79e537868e03619fa722c99caa59547f54c3b0bb594cb833e8de6b1e18aa",
}


def _row(positive=0, neutral=0, negative=0, conflicting=0):
    n = positive + neutral + negative + conflicting
    return {"conflicting": conflicting, "n": n, "negative": negative, "neutral": neutral, "positive": positive}


def _golden(start, end, nike_social, adidas_social):
    """A fixed schema-1.0 pack with every trend-table field view 1 and view 2 read."""
    brands = {
        "Adidas": {"articles": 3, "categories": {"social": adidas_social}},
        "Nike": {
            "articles": 6,
            "categories": {"governance": _row(negative=2), "social": nike_social},
        },
    }
    categories = {
        "governance": _row(negative=2),
        "social": {
            k: nike_social[k] + adidas_social[k] for k in ("conflicting", "n", "negative", "neutral", "positive")
        },
    }
    tallies = {"brands": brands, "categories": categories}
    trend = {
        "start": "2026-09-04",
        "end": end,
        "days": 90,
        "dedup": {"after": 8, "before": 12, "removed": 4, "removed_pairs": [{"kept": "a", "removed": "b"}]},
        "tallies": tallies,
        "label_duplicates": {"collapsed": [], "conflicts": [], "label_rows_collapsed": 0},
        "prompt_versions": {"versions": ["v1.14.0"], "spans_promotion": False},
        "esg_share": {"judged_articles": 400, "labeled_judged_articles": 40, "share": 0.1},
        "esg_share_by_brand": {
            "Adidas": {"judged_articles": 100, "labeled_judged_articles": 12, "share": 0.12},
            "Hoka": {"judged_articles": 20, "labeled_judged_articles": 2, "share": 0.1},
            "Nike": {"judged_articles": 250, "labeled_judged_articles": 25, "share": 0.1},
            "Puma": {"judged_articles": 30, "labeled_judged_articles": 3, "share": 0.1},
        },
        "below_min_n": {"ASICS": 2, "Brooks": 1},
        "rank_movement": {"brands": {"Nike": {"from": 2, "to": 1}}},
    }
    body = {
        "schema_version": "1.0",
        "window": {"start": start, "end": end, "days": 14},
        "funnel": {"collected": 150, "by_status": {"labeled": 9}},
        "esg_share": {"judged_articles": 80, "labeled_judged_articles": 9, "share": 0.1125},
        "dedup": {"after": 5, "before": 6, "removed": 1, "removed_pairs": []},
        "articles": [],
        "tallies": tallies,
        "label_duplicates": {"collapsed": [], "conflicts": [], "label_rows_collapsed": 0},
        "positive_items": {"fallback": False, "fallback_days": None, "items": []},
        "trends": {"90": trend},
        "provenance": {
            "arguments": {"min_n": 5},
            "row_counts": {"articles": 150},
            "prompt_versions": {"versions": ["v1.14.0"]},
        },
    }
    return {**body, "content_sha256": content_hash(body)}


def golden_pack():
    return _golden("2026-11-19", "2026-12-02", _row(negative=4, positive=2), _row(neutral=3, negative=1))


def golden_previous():
    return _golden("2026-11-05", "2026-11-18", _row(negative=5, positive=1), _row(neutral=2, negative=1))


@pytest.mark.parametrize("version", ["v0.1.0", "v0.2.0", "v0.2.1"])
@pytest.mark.parametrize("with_previous", [True, False])
def test_golden_request_sha(version, with_previous):
    previous = golden_previous() if with_previous else None
    request = build_request(load_prompt(version), golden_pack(), previous, 90)
    assert request_sha256(request) == GOLDEN[(version, with_previous)]


def _levels(previous=None, pack=None, share_min_labeled=3):
    return trend_levels(previous, pack or golden_pack(), 90, share_min_labeled)


def _with_trend(pack, **fields):
    """The pack with its 90-day trend table's fields replaced, rehashed."""
    body = copy.deepcopy({k: v for k, v in pack.items() if k != "content_sha256"})
    body["trends"]["90"].update(fields)
    return {**body, "content_sha256": content_hash(body)}


class TestTrendLevels:
    def test_rows_at_min_n_are_kept_and_one_below_is_dropped(self):
        pack = golden_pack()
        brands = copy.deepcopy(pack["trends"]["90"]["tallies"]["brands"])
        brands["Nike"]["categories"]["social"] = _row(negative=5)  # n = 5 = min_n
        brands["Adidas"]["categories"]["social"] = _row(negative=4)  # n = 4
        # Category rows at min_n (5) and one below it (4)
        tallies = {"brands": brands, "categories": {"social": _row(negative=5), "governance": _row(negative=4)}}
        levels = _levels(pack=_with_trend(pack, tallies=tallies))
        assert levels["brand_category"] == [{
            "brand": "Nike", "category": "social", "brand_items_deduplicated": 5,
            "by_sentiment": {"positive": 0, "neutral": 0, "negative": 5, "conflicting": 0},
        }]
        assert [r["category"] for r in levels["industry_by_category"]] == ["social"]
        assert levels["below_gates"]["brand_category_rows_below_min_n"] == 2

    def test_min_n_is_the_packs_not_a_code_default(self):
        pack = golden_pack()
        body = copy.deepcopy({k: v for k, v in pack.items() if k != "content_sha256"})
        body["provenance"]["arguments"]["min_n"] = 7
        body["trends"]["90"]["tallies"]["categories"]["governance"] = _row(negative=6)
        levels = _levels(pack={**body, "content_sha256": content_hash(body)})
        assert levels["min_n"] == 7
        assert levels["brand_category"] == []  # Nike social is 6
        # Social (10) reaches 7; governance (6) would pass a default of 5 but not the pack's 7
        assert [r["category"] for r in levels["industry_by_category"]] == ["social"]

    def test_industry_rows_are_the_tally_categories_in_brand_items(self):
        # An article naming Nike and Adidas in social is one item for each brand: the category
        # row reads the tally's own count, never a re-sum or a distinct-article count
        pack = _with_trend(
            golden_pack(),
            tallies={
                "brands": {"Nike": {"articles": 1, "categories": {"social": _row(negative=1)}}},
                "categories": {"social": _row(negative=6)},
            },
        )
        (row,) = _levels(pack=pack)["industry_by_category"]
        assert row == {
            "category": "social",
            "brand_items_deduplicated": 6,
            "by_sentiment": {"positive": 0, "neutral": 0, "negative": 6, "conflicting": 0},
        }

    def test_brand_share_gate_is_the_versions_labeled_minimum(self):
        assert [b["brand"] for b in _levels(share_min_labeled=3)["brand_esg_share"]] == ["Adidas", "Nike", "Puma"]
        levels = _levels(share_min_labeled=4)
        assert [b["brand"] for b in levels["brand_esg_share"]] == ["Adidas", "Nike"]
        assert levels["below_gates"]["brands_labeled_below_share_min"] == 2

    def test_shares_carry_both_counts_in_named_units(self):
        levels = _levels()
        assert levels["industry_esg_share"] == {"judged_articles": 400, "labeled_articles": 40, "share": 0.1}
        assert levels["brand_esg_share"][0] == {
            "brand": "Adidas", "judged_articles": 100, "labeled_articles": 12, "share": 0.12,
        }
        assert "by_sentiment" not in levels["industry_esg_share"]

    def test_below_gates_count_each_population(self):
        assert _levels()["below_gates"] == {
            "brands_judged_below_min_n": 2,
            "brands_labeled_below_share_min": 1,
            "brand_category_rows_below_min_n": 2,
        }

    def test_previous_contributes_only_its_window(self):
        assert _levels()["previous_issue"] is None
        assert _levels(previous=golden_previous())["previous_issue"] == {"window": golden_previous()["window"]}
        # The previous pack's counts never reach the levels
        assert {k: v for k, v in _levels(previous=golden_previous()).items() if k != "previous_issue"} == {
            k: v for k, v in _levels().items() if k != "previous_issue"
        }

    def test_previous_with_another_min_n_is_accepted(self):
        # Levels compare nothing, so the change view's equal-min_n rule does not apply
        prev = golden_previous()
        body = copy.deepcopy({k: v for k, v in prev.items() if k != "content_sha256"})
        body["provenance"]["arguments"]["min_n"] = 3
        _levels(previous={**body, "content_sha256": content_hash(body)})

    def test_a_previous_window_not_before_the_current_is_refused(self):
        with pytest.raises(DigestInputError, match="not before"):
            _levels(previous=golden_pack())

    def test_a_tampered_previous_pack_is_refused(self):
        prev = {**golden_previous(), "funnel": {"collected": 1}}
        with pytest.raises(DigestInputError, match="content_sha256"):
            _levels(previous=prev)

    @pytest.mark.parametrize(
        "path",
        [
            ("esg_share_by_brand",),
            ("below_min_n",),
            ("tallies", "categories"),
            ("tallies", "brands"),
            ("esg_share", "judged_articles"),
            ("esg_share", "share"),
            ("esg_share_by_brand", "Nike", "labeled_judged_articles"),
            ("tallies", "brands", "Nike", "categories", "social", "n"),
            ("tallies", "brands", "Nike", "categories", "social", "negative"),
            ("tallies", "categories", "social", "n"),
            ("tallies", "categories", "social", "conflicting"),
            ("days",),
            ("start",),
        ],
    )
    def test_a_trend_table_missing_a_field_it_reads_is_refused(self, path):
        # A missing field is refused, never read as an empty list or a null count
        pack = golden_pack()
        body = copy.deepcopy({k: v for k, v in pack.items() if k != "content_sha256"})
        node = body["trends"]["90"]
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]
        with pytest.raises(DigestInputError, match=path[-1]):
            _levels(pack={**body, "content_sha256": content_hash(body)})


class TestPromptViews:
    def test_view_2_leaves_out_the_raw_trend_counts(self):
        trend = prompt_view_v2(golden_pack(), 90)["trends"]["90"]
        for key in ("tallies", "esg_share", "esg_share_by_brand", "below_min_n", "rank_movement"):
            assert key not in trend
        assert set(trend) == {"start", "end", "days", "dedup", "label_duplicates", "prompt_versions"}

    def test_view_1_keeps_them(self):
        trend = prompt_view(golden_pack(), 90)["trends"]["90"]
        assert {"tallies", "esg_share_by_brand", "below_min_n", "rank_movement"} <= set(trend)

    def test_view_2_request_carries_none_of_them(self):
        request = build_request(load_prompt("v0.2.0"), golden_pack(), golden_previous(), 90)
        user = request["messages"][0]["content"]
        pack_part = user.split("<data_pack>")[1].split("</data_pack>")[0]
        for key in ("esg_share_by_brand", "below_min_n", "rank_movement", "removed_pairs", "row_counts"):
            assert key not in pack_part
        assert '"tallies"' in pack_part  # the 14-day window's own tallies stay
        assert "<trend_levels>" in user and "trend_changes" not in user

    def test_check_predecessor_is_shared_with_the_change_view(self):
        check_predecessor(golden_previous(), golden_pack())
        with pytest.raises(DigestInputError, match="not before"):
            check_predecessor(golden_pack(), golden_previous())

    def test_a_previous_window_ending_on_the_current_start_day_is_refused(self):
        # Windows are inclusive date ranges, so ending on the start day overlaps by one day;
        # the day before (golden_previous ends 2026-11-18, golden_pack starts 2026-11-19) is accepted
        overlapping = _golden("2026-11-06", "2026-11-19", _row(negative=5), _row(neutral=2))
        with pytest.raises(DigestInputError, match="not before"):
            check_predecessor(overlapping, golden_pack())
        with pytest.raises(DigestInputError, match="not before"):
            trend_levels(overlapping, golden_pack(), 90, 3)
        with pytest.raises(DigestInputError, match="not before"):
            trend_changes(overlapping, golden_pack(), 90)
        check_predecessor(golden_previous(), golden_pack())


class TestVersionViews:
    def test_v0_2_0_reads_view_2_with_its_share_gate(self):
        prompt = load_prompt("v0.2.0")
        assert (prompt.view, prompt.share_min_labeled) == (2, 3)
        assert prompt.user_variables == ("window_start", "window_end", "pack_json", "trend_levels_json")
        assert (prompt.model, prompt.max_tokens, prompt.effort) == ("claude-sonnet-5-5", 16000, "medium")

    def test_v0_1_0_reads_view_1(self):
        prompt = load_prompt("v0.1.0")
        assert (prompt.view, prompt.share_min_labeled) == (1, None)

    def _version(self, tmp_path, **config):
        (tmp_path / "v9.0.0").mkdir()
        (tmp_path / "registry.json").write_text(
            '{"production": "v9.0.0", "versions": {"v9.0.0": {}}}', encoding="utf-8"
        )
        (tmp_path / "v9.0.0" / "system.txt").write_text("s")
        (tmp_path / "v9.0.0" / "user.txt").write_text("u")
        (tmp_path / "v9.0.0" / "config.json").write_text(json.dumps({
            "system_prompt_file": "system.txt", "user_prompt_file": "user.txt",
            "model_config": {"model": "claude-sonnet-5-5", "max_tokens": 100}, **config,
        }))
        return load_prompt("v9.0.0", prompts_dir=tmp_path)

    def test_no_view_key_means_view_1(self, tmp_path):
        assert self._version(tmp_path).view == 1

    @pytest.mark.parametrize("view", [3, 0, "2", True, [2], None])
    def test_an_unknown_view_is_refused(self, tmp_path, view):
        with pytest.raises(DigestInputError, match="declares view"):
            self._version(tmp_path, view=view)

    @pytest.mark.parametrize("gate", [None, 0, -1, "3", True, 2.5])
    def test_view_2_needs_a_positive_integer_share_gate(self, tmp_path, gate):
        config = {"view": 2} if gate is None else {"view": 2, "share_min_labeled": gate}
        with pytest.raises(DigestInputError, match="share_min_labeled"):
            self._version(tmp_path, **config)

    def test_a_view_whose_values_a_version_does_not_declare_is_refused(self):
        prompt = DigestPrompt(**{**load_prompt("v0.1.0").__dict__, "view": 2, "share_min_labeled": 3})
        with pytest.raises(DigestInputError, match="declares user variables"):
            build_request(prompt, golden_pack(), None, 90)

    def test_view_2_hands_the_canonical_levels_to_the_template(self):
        request = build_request(load_prompt("v0.2.0"), golden_pack(), golden_previous(), 90)
        expected = canonical_json(trend_levels(golden_previous(), golden_pack(), 90, 3))
        assert expected in request["messages"][0]["content"]

    def test_v0_2_0_template_placeholders_are_its_declared_variables(self):
        prompt = load_prompt("v0.2.0")
        fields = {name for _, name, _, _ in string.Formatter().parse(prompt.user_template) if name}
        assert fields == set(prompt.user_variables)
        assert not [name for _, name, _, _ in string.Formatter().parse(prompt.system_template) if name]


def test_pack_defaults_are_the_settled_trend_window_and_min_n():
    # Decisions 4 and 5 (docs/ESG_DIGEST_SERIES.md, D054); a built pack's own arguments govern it
    assert (DEFAULT_TREND_DAYS, DEFAULT_MIN_N) == ((90,), 5)


def test_the_footer_names_the_trend_windows_labeling_prompts():
    # The trend window's labels can span more labeling prompt versions than the issue's window (D054)
    body = copy.deepcopy({k: v for k, v in golden_pack().items() if k != "content_sha256"})
    body["trends"]["90"]["prompt_versions"] = {"versions": ["v1.10.0", "v1.14.0"], "spans_promotion": True}
    pack = {**body, "content_sha256": content_hash(body)}
    footer = methods_footer(pack, load_prompt("v0.2.1"), 90)
    assert "labeling prompt v1.14.0 in this window; v1.10.0, v1.14.0 across the 90-day trend window" in footer
