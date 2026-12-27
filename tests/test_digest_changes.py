"""Tests for the digest's pack checks, prompt view and trend changes (#312, D053)."""

import copy

import pytest

from src.digest.changes import (
    DigestInputError,
    check_pack,
    prompt_view,
    select_trend_days,
    trend_changes,
)
from src.digest.pack import content_hash


def _counts(positive=0, neutral=0, negative=0, conflicting=0):
    n = positive + neutral + negative + conflicting
    return {"positive": positive, "neutral": neutral, "negative": negative, "conflicting": conflicting, "n": n}


def make_pack(
    start="2026-11-05",
    end="2026-11-18",
    brands=None,
    min_n=3,
    trend_days=(90,),
    versions=("v1.14.0",),
):
    """A minimal schema-1.0 pack with a valid content_sha256."""
    brands = brands if brands is not None else {"Nike": {"social": _counts(negative=3)}}
    tallies = {
        "brands": {
            brand: {"articles": 1, "categories": cats} for brand, cats in brands.items()
        },
        "categories": {},
    }
    duplicates = {"collapsed": [{"article_id": "a"}], "conflicts": [], "label_rows_collapsed": 1}
    dedup = {"after": 4, "before": 5, "removed": 1, "removed_pairs": [{"kept": "a", "removed": "b"}]}
    trends = {
        str(days): {
            "start": "2026-08-21",
            "end": end,
            "days": days,
            "dedup": copy.deepcopy(dedup),
            "tallies": copy.deepcopy(tallies),
            "label_duplicates": copy.deepcopy(duplicates),
            "prompt_versions": {"versions": list(versions), "spans_promotion": False},
            # Read by view 2's trend_levels (D054)
            "esg_share": {"judged_articles": 50, "labeled_judged_articles": 5, "share": 0.1},
            "esg_share_by_brand": {"Nike": {"judged_articles": 30, "labeled_judged_articles": 3, "share": 0.1}},
            "below_min_n": {"Puma": 1},
        }
        for days in trend_days
    }
    body = {
        "schema_version": "1.0",
        "window": {"start": start, "end": end, "days": 14},
        "funnel": {"collected": 40},
        "esg_share": {"share": 0.1},
        "dedup": dedup,
        "articles": [],
        "tallies": tallies,
        "label_duplicates": duplicates,
        "positive_items": {"fallback": False, "fallback_days": None, "items": []},
        "trends": trends,
        "provenance": {
            "arguments": {"min_n": min_n},
            "row_counts": {"articles": 40},
            "prompt_versions": {"versions": list(versions)},
        },
    }
    return {**body, "content_sha256": content_hash(body)}


def rehash(pack):
    body = {k: v for k, v in pack.items() if k != "content_sha256"}
    return {**body, "content_sha256": content_hash(body)}


class TestCheckPack:
    def test_a_built_pack_passes(self):
        pack = make_pack()
        assert check_pack(pack) is pack

    def test_an_unknown_schema_version_is_refused(self):
        pack = rehash({**make_pack(), "schema_version": "2.0"})
        with pytest.raises(DigestInputError, match="schema_version"):
            check_pack(pack)

    def test_schema_1_1_is_read(self):
        # D063: 1.1 adds sections and changes no 1.0 field
        pack = rehash({**make_pack(), "schema_version": "1.1"})
        assert check_pack(pack) is pack

    def test_schema_1_3_is_read(self):
        # D080: 1.3 adds a funnel section and changes no earlier field
        pack = rehash({**make_pack(), "schema_version": "1.3"})
        assert check_pack(pack) is pack

    def test_a_body_edited_after_build_is_refused(self):
        pack = make_pack()
        pack["funnel"]["collected"] = 41
        with pytest.raises(DigestInputError, match="content_sha256"):
            check_pack(pack)


class TestSelectTrendDays:
    def test_the_only_table_is_used(self):
        assert select_trend_days(make_pack(trend_days=(60,)), None) == 60

    def test_several_tables_need_a_choice(self):
        with pytest.raises(DigestInputError, match="choose one"):
            select_trend_days(make_pack(trend_days=(90, 60)), None)
        assert select_trend_days(make_pack(trend_days=(90, 60)), 60) == 60

    def test_a_missing_table_is_refused(self):
        with pytest.raises(DigestInputError, match="no 30-day"):
            select_trend_days(make_pack(trend_days=(90, 60)), 30)


class TestPromptView:
    def test_auditor_only_lists_are_left_out_and_counts_kept(self):
        view = prompt_view(make_pack(trend_days=(90, 60)), 60)
        assert "removed_pairs" not in view["dedup"]
        assert view["dedup"]["after"] == 4
        assert view["label_duplicates"] == {"label_rows_collapsed": 1}
        assert list(view["trends"]) == ["60"]
        assert "removed_pairs" not in view["trends"]["60"]["dedup"]
        assert view["trends"]["60"]["label_duplicates"] == {"label_rows_collapsed": 1}
        assert "row_counts" not in view["provenance"]
        assert "content_sha256" not in view

    def test_the_pack_itself_is_not_changed(self):
        pack = make_pack()
        before = copy.deepcopy(pack)
        prompt_view(pack, 90)
        assert pack == before


class TestTrendChanges:
    def previous(self, brands, **kw):
        return make_pack(start="2026-10-22", end="2026-11-04", brands=brands, **kw)

    def current(self, brands, **kw):
        return make_pack(start="2026-11-05", end="2026-11-18", brands=brands, **kw)

    def test_no_previous_pack_gives_an_explicit_null(self):
        result = trend_changes(None, self.current({}), 90)
        assert result["previous"] is None
        assert result["changed"] == [] and result["crossed_min_n"] == []
        assert result["min_n"] == 3

    def test_a_change_at_exactly_min_n_on_both_sides_is_kept(self):
        prev = self.previous({"Nike": {"social": _counts(negative=3)}})
        cur = self.current({"Nike": {"social": _counts(negative=1, positive=2)}})
        result = trend_changes(prev, cur, 90)
        assert [(r["brand"], r["category"]) for r in result["changed"]] == [("Nike", "social")]
        row = result["changed"][0]
        assert row["previous"]["negative"] == 3 and row["current"]["positive"] == 2
        assert result["crossed_min_n"] == []

    @pytest.mark.parametrize("bucket", ["positive", "neutral", "negative", "conflicting"])
    def test_a_change_in_any_one_bucket_is_a_change(self, bucket):
        # Every bucket is compared, not just some: only `bucket` moves between the two packs
        prev = self.previous({"Nike": {"social": _counts(**{"positive": 3, "neutral": 3, "negative": 3, "conflicting": 3})}})
        moved = {"positive": 3, "neutral": 3, "negative": 3, "conflicting": 3}
        moved[bucket] = 6
        cur = self.current({"Nike": {"social": _counts(**moved)}})
        rows = trend_changes(prev, cur, 90)["changed"]
        assert [(r["brand"], r["previous"][bucket], r["current"][bucket]) for r in rows] == [("Nike", 3, 6)]

    def test_an_unchanged_distribution_is_not_a_change(self):
        same = {"Nike": {"social": _counts(negative=3)}}
        assert trend_changes(self.previous(same), self.current(same), 90)["changed"] == []

    def test_one_below_min_n_is_a_crossing_not_a_change(self):
        prev = self.previous({"Nike": {"social": _counts(negative=2)}})
        cur = self.current({"Nike": {"social": _counts(positive=3)}})
        result = trend_changes(prev, cur, 90)
        assert result["changed"] == []
        assert [(r["brand"], r["direction"]) for r in result["crossed_min_n"]] == [("Nike", "entered")]

    def test_a_row_missing_on_one_side_counts_zero(self):
        prev = self.previous({"Puma": {"governance": _counts(neutral=4)}})
        cur = self.current({"Adidas": {"social": _counts(negative=5)}})
        rows = trend_changes(prev, cur, 90)["crossed_min_n"]
        assert [(r["brand"], r["direction"], r["previous"]["n"], r["current"]["n"]) for r in rows] == [
            ("Adidas", "entered", 0, 5),
            ("Puma", "left", 4, 0),
        ]

    def test_both_below_min_n_is_left_out(self):
        prev = self.previous({"Nike": {"social": _counts(negative=1)}})
        cur = self.current({"Nike": {"social": _counts(positive=2)}})
        result = trend_changes(prev, cur, 90)
        assert result["changed"] == [] and result["crossed_min_n"] == []

    def test_both_sides_provenance_is_carried(self):
        prev = self.previous({}, versions=("v1.13.0",))
        cur = self.current({})
        result = trend_changes(prev, cur, 90)
        assert result["previous"]["prompt_versions"]["versions"] == ["v1.13.0"]
        assert result["current"]["prompt_versions"]["versions"] == ["v1.14.0"]
        assert result["previous"]["content_sha256"] == prev["content_sha256"]
        assert result["previous"]["window"]["end"] == "2026-11-04"

    def test_labels_may_differ_when_the_version_lists_differ(self):
        result = trend_changes(self.previous({}, versions=("v1.13.0", "v1.14.0")), self.current({}), 90)
        assert result["labels_may_differ"] is True

    def test_labels_may_differ_is_false_for_the_same_versions_in_another_order(self):
        result = trend_changes(
            self.previous({}, versions=("v1.14.0", "v1.13.0")), self.current({}, versions=("v1.13.0", "v1.14.0")), 90
        )
        assert result["labels_may_differ"] is False

    def test_spans_promotion_on_both_sides_alone_does_not_set_the_flag(self):
        prev, cur = self.previous({}, versions=("v1.13.0", "v1.14.0")), self.current({}, versions=("v1.13.0", "v1.14.0"))
        for pack in (prev, cur):
            pack["trends"]["90"]["prompt_versions"]["spans_promotion"] = True
        prev, cur = rehash(prev), rehash(cur)
        assert trend_changes(prev, cur, 90)["labels_may_differ"] is False

    def test_no_previous_pack_means_no_relabel_flag(self):
        assert trend_changes(None, self.current({}), 90)["labels_may_differ"] is False

    def test_packs_built_with_different_min_n_are_refused(self):
        with pytest.raises(DigestInputError, match="min_n"):
            trend_changes(self.previous({}, min_n=5), self.current({}, min_n=3), 90)

    def test_a_previous_window_that_does_not_end_before_this_one_is_refused(self):
        prev = make_pack(start="2026-11-05", end="2026-11-18", brands={})
        with pytest.raises(DigestInputError, match="not before"):
            trend_changes(prev, self.current({}), 90)

    def test_a_previous_pack_without_the_trend_table_is_refused(self):
        with pytest.raises(DigestInputError, match="previous pack has no 90-day"):
            trend_changes(self.previous({}, trend_days=(60,)), self.current({}, trend_days=(90, 60)), 90)

    def test_a_tampered_previous_pack_is_refused(self):
        prev = self.previous({})
        prev["funnel"]["collected"] = 1
        with pytest.raises(DigestInputError, match="previous pack: content_sha256"):
            trend_changes(prev, self.current({}), 90)
