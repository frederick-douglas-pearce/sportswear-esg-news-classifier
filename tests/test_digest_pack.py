"""Tests for the digest data pack (#311, D052).

The unit tier builds packs from plain records with an injected embedder, so nothing downloads
the sentence-transformer. The database tier (RUN_DB_TESTS=1) writes fixture rows dated March
2001, a window no other test writes articles or scorecard snapshots into, and reads them back
through ``load_pack_inputs``.
"""

import json
import os
import random
import re
import sys
import uuid
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from src.data_collection import models
from src.data_collection.models import (
    MANUAL_SKIP_REASON,
    SKIP_INSUFFICIENT_CONTENT,
    SKIP_NO_ESG_CATEGORIES,
)
from src.data_collection.provenance import HUMAN_RULINGS
from src.digest.pack import (
    CONFLICTING,
    SCHEMA_VERSION,
    SPORTSWEAR_CONTENT_TYPES,
    ArticleRecord,
    EvidenceRecord,
    JudgmentRecord,
    LabelRecord,
    PackInputs,
    PackParams,
    SnapshotRecord,
    build_pack,
    canonical_brand,
    content_hash,
    load_pack_inputs,
    rank_movement,
    render_pack,
)

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

START = date(2001, 3, 1)
END = date(2001, 3, 14)


def one_hot_embed(texts: list[str]) -> np.ndarray:
    """Identical texts embed identically; distinct texts are orthogonal."""
    vocab = {t: i for i, t in enumerate(sorted(set(texts)))}
    out = np.zeros((len(texts), len(vocab)))
    for row, text in enumerate(texts):
        out[row, vocab[text]] = 1.0
    return out


def story_embed(texts: list[str]) -> np.ndarray:
    """Like ``one_hot_embed``, keyed on a ``STORY-<x>`` marker when the text has one, so two rows
    with different titles (the database's title index is unique) can still be one story."""
    return one_hot_embed([m.group(0) if (m := re.search(r"STORY-\w+", t)) else t for t in texts])


def label(brand="Nike", prompt_version="v1.14.0", evidence=(), labeled_by="claude-sonnet",
          **cats) -> LabelRecord:
    """A label; ``cats`` maps a category to its sentiment, e.g. ``social=-1``."""
    fields = {
        "environmental": False, "social": False, "governance": False,
        "digital_transformation": False, "environmental_sentiment": None,
        "social_sentiment": None, "governance_sentiment": None, "digital_sentiment": None,
    }
    sentiment_attr = {"environmental": "environmental_sentiment", "social": "social_sentiment",
                      "governance": "governance_sentiment",
                      "digital_transformation": "digital_sentiment"}
    for category, sentiment in cats.items():
        fields[category] = True
        fields[sentiment_attr[category]] = sentiment
    return LabelRecord(brand=brand, prompt_version=prompt_version, evidence=tuple(evidence),
                       labeled_by=labeled_by, **fields)


def article(status="labeled", day=5, labels=(), title=None, reason=None, id=None) -> ArticleRecord:
    return ArticleRecord(
        id=id or str(uuid.uuid4()),
        title=title or f"title {uuid.uuid4()}",
        description=None,
        full_content=None,
        source_name="Source",
        url="https://example.com/a",
        published_at=datetime(2001, 3, day, 12, tzinfo=timezone.utc),
        labeling_status=status,
        labeling_error=reason,
        brand_labels=tuple(labels),
    )


def at(a: ArticleRecord, moment: datetime) -> ArticleRecord:
    return replace(a, published_at=moment)


def judged(a: ArticleRecord, brand="Nike", content_type="business") -> JudgmentRecord:
    return JudgmentRecord(a.id, brand, content_type, "v1.14.0")


def snap(day, ranks, period_days=14, month=3):
    return SnapshotRecord(str(uuid.uuid4()), period_days, date(2001, month, day),
                          datetime(2001, month, day, tzinfo=timezone.utc), 0.56, True, ranks)


def build(articles=(), judgments=(), snapshots=(), null_published_at=0, **params):
    params = PackParams(start=params.pop("start", START), end=params.pop("end", END),
                        trend_days=params.pop("trend_days", (30,)), **params)
    inputs = PackInputs(tuple(articles), tuple(judgments), tuple(snapshots), null_published_at)
    return build_pack(inputs, params, embed=one_hot_embed, embedding_model="one-hot")


class TestFunnel:
    def test_counts_every_status_and_splits_skips_by_who_judged_them(self):
        articles = [
            article("labeled", labels=[label(social=1)]),
            article("skipped", reason=SKIP_NO_ESG_CATEGORIES),
            article("skipped", reason=MANUAL_SKIP_REASON),
            article("skipped", reason=SKIP_INSUFFICIENT_CONTENT),
            article("skipped", reason="Some old free-text reason"),
            article("false_positive"),
            article("unlabelable"),
            article("pending"),
            article("labeled", day=20),  # outside the window
        ]
        funnel = build(articles, null_published_at=3)["funnel"]
        assert funnel["collected"] == 8
        assert funnel["by_status"] == {
            "labeled": 1, "skipped": 4, "false_positive": 1, "unlabelable": 1, "pending": 1,
        }
        assert sum(funnel["by_status"].values()) == funnel["collected"]
        assert funnel["skipped"] == {"judged": 2, "unjudged": 1, "unattributed": 1}
        assert funnel["null_published_at_outside_every_window"] == 3

    def test_a_human_ruled_skip_with_a_free_text_reason_counts_judged(self):
        ruled = next(i for i, status in HUMAN_RULINGS.items() if status == "skipped")
        funnel = build([article("skipped", reason="free text", id=ruled)])["funnel"]
        assert funnel["skipped"] == {"judged": 1, "unjudged": 0, "unattributed": 0}

    def test_an_article_with_no_status_is_refused_by_id(self):
        broken = article(None)
        with pytest.raises(ValueError, match=broken.id):
            build([broken])


class TestWindowBounds:
    def test_window_and_trend_bounds_are_inclusive_utc_days(self):
        utc = timezone.utc
        rows = [
            at(article("pending"), datetime(2001, 3, 1, 0, 0, tzinfo=utc)),  # start, in
            at(article("pending"), datetime(2001, 3, 14, 23, 59, 59, tzinfo=utc)),  # end, in
            at(article("pending"), datetime(2001, 3, 15, 0, 0, tzinfo=utc)),  # end + 1, out
            at(article("pending"), datetime(2001, 2, 28, 23, 59, 59, tzinfo=utc)),  # out
            at(article("labeled", labels=[label(social=1)]),
               datetime(2001, 2, 13, 0, 0, tzinfo=utc)),  # trend start, in the trend only
            at(article("labeled", labels=[label("Puma", social=1)]),
               datetime(2001, 2, 12, 23, 59, 59, tzinfo=utc)),  # before the trend, out
        ]
        pack = build(rows)
        assert pack["window"] == {"start": "2001-03-01", "end": "2001-03-14", "days": 14}
        assert pack["funnel"]["collected"] == 2
        trend = pack["trends"]["30"]
        assert (trend["start"], trend["end"], trend["days"]) == ("2001-02-13", "2001-03-14", 30)
        assert set(trend["tallies"]["brands"]) == {"Nike"}


class TestBrandsFromLabeledArticlesOnly:
    def test_a_stale_label_on_a_non_labeled_row_is_counted_nowhere(self):
        # #311 AC3. The query layer attaches labels to labeled articles only; build_pack must
        # not count a label on another status even if one reaches it: not in the window, not in
        # a trend table, not as a fallback positive.
        stale_window = article("unlabelable", day=6, labels=[label("On Running", social=1)])
        stale_trend = article("unlabelable", day=1, labels=[label("Vans", environmental=1)])
        negative = article("labeled", day=6, labels=[label("Nike", social=-1)])
        pack = build([stale_window, stale_trend, negative], start=date(2001, 3, 5),
                     trend_days=(30,))
        assert set(pack["tallies"]["brands"]) == {"Nike"}
        assert set(pack["trends"]["30"]["tallies"]["brands"]) == {"Nike"}
        assert pack["positive_items"] == {"fallback": True, "fallback_days": 30, "items": []}
        assert pack["label_duplicates"]["collapsed"] == []


class TestDistinctTuples:
    def test_duplicate_label_rows_collapse_to_one_tuple_and_are_reported(self):
        dup = article(labels=[label("Nike", social=-1), label("nike ", social=-1, governance=0)])
        pack = build([dup])
        assert pack["tallies"]["brands"]["Nike"]["categories"]["social"] == {
            "n": 1, "positive": 0, "neutral": 0, "negative": 1, CONFLICTING: 0,
        }
        assert pack["tallies"]["categories"]["social"]["n"] == 1
        assert pack["label_duplicates"]["collapsed"] == [
            {"article_id": dup.id, "brand": "Nike", "label_rows": 2}
        ]
        assert pack["label_duplicates"]["label_rows_collapsed"] == 1
        assert pack["label_duplicates"]["conflicts"] == []

    def test_disagreeing_duplicates_count_as_conflicting_not_either_side(self):
        dup = article(labels=[label("Nike", social=-1), label("Nike", social=1)])
        pack = build([dup])
        social = pack["tallies"]["brands"]["Nike"]["categories"]["social"]
        assert social["n"] == 1 and social[CONFLICTING] == 1
        assert social["positive"] == social["negative"] == 0
        assert pack["label_duplicates"]["conflicts"] == [
            {"article_id": dup.id, "brand": "Nike", "category": "social", "sentiments": [-1, 1]}
        ]
        assert pack["articles"][0]["brands"]["Nike"]["social"]["sentiment"] == CONFLICTING

    def test_duplicates_collapsed_only_in_a_trend_table_are_reported_there(self):
        # #311 AC5: a duplicate outside the window but inside the trend window
        dup = article(day=1, labels=[label("Nike", social=-1), label("Nike", social=1)])
        pack = build([dup], start=date(2001, 3, 8))
        assert pack["label_duplicates"]["collapsed"] == []
        trend = pack["trends"]["30"]["label_duplicates"]
        assert trend["collapsed"] == [{"article_id": dup.id, "brand": "Nike", "label_rows": 2}]
        assert trend["label_rows_collapsed"] == 1
        assert [c["category"] for c in trend["conflicts"]] == ["social"]

    def test_a_category_with_no_sentiment_is_not_counted(self):
        pack = build([article(labels=[label("Nike", social=None)])])
        assert pack["tallies"]["categories"] == {}

    def test_brands_display_under_their_brands_list_name(self):
        assert canonical_brand(" lululemon ") == "Lululemon"
        assert canonical_brand("Unlisted Co") == "Unlisted Co"


class TestEsgShare:
    def test_numerator_is_the_labeled_articles_inside_the_judged_denominator(self):
        labeled = article("labeled", labels=[label(social=1), label("Puma", governance=-1)])
        unjudged_labeled = article("labeled", labels=[label(social=0)])
        contradicted = article("labeled", labels=[label(governance=0)])
        judged_skip = article("skipped", reason=SKIP_NO_ESG_CATEGORIES)
        not_sportswear = article("skipped", reason=SKIP_NO_ESG_CATEGORIES)
        stale = article("false_positive")
        judgments = [
            judged(labeled), judged(judged_skip, content_type="product"),
            judged(not_sportswear, content_type="other_entity"),
            judged(contradicted, content_type="mention_only"),
            judged(stale, content_type="business"),  # left behind by a hand move
        ]
        share = build(
            [labeled, unjudged_labeled, contradicted, judged_skip, not_sportswear, stale],
            judgments,
        )["esg_share"]
        assert share["judged_articles"] == 2
        assert share["labeled_judged_articles"] == 1
        assert share["share"] == 0.5
        assert share["labeled_without_judgment"] == 1
        assert share["labeled_judged_not_sportswear"] == 1
        assert share["numerator_tuples_by_sentiment"]["n"] == 2
        assert share["numerator_tuples_by_sentiment"]["positive"] == 1
        assert share["numerator_tuples_by_sentiment"]["negative"] == 1

    def test_share_is_null_not_zero_when_nothing_was_judged(self):
        share = build([article("labeled", labels=[label(social=1)])])["esg_share"]
        assert share["judged_articles"] == 0 and share["share"] is None

    def test_sportswear_types_come_from_content_type_rules(self):
        assert SPORTSWEAR_CONTENT_TYPES == {"business", "product", "financial"}

    def test_per_brand_shares_at_min_n_and_the_rest_named_with_n(self):
        nike = [article("labeled", day=d, labels=[label("Nike", social=1)]) for d in (2, 3)]
        nike.append(article("skipped", day=4, reason=SKIP_NO_ESG_CATEGORIES))
        puma = article("skipped", day=5, reason=SKIP_NO_ESG_CATEGORIES)
        judgments = [judged(a, "nike") for a in nike] + [judged(puma, "Puma", "financial")]
        trend = build(nike + [puma], judgments, min_n=3)["trends"]["30"]
        assert trend["esg_share_by_brand"] == {
            "Nike": {"judged_articles": 3, "labeled_judged_articles": 2, "share": 0.666667}
        }
        assert trend["below_min_n"] == {"Puma": 1}


class TestPromptVersions:
    def test_a_window_spanning_two_prompt_versions_is_flagged(self):
        pack = build([
            article(labels=[label(social=1, prompt_version="v1.13.0")]),
            article(labels=[label(social=1, prompt_version="v1.14.0")]),
        ])
        assert pack["provenance"]["prompt_versions"] == {
            "versions": ["v1.13.0", "v1.14.0"], "spans_promotion": True,
            "unrecorded_llm_rows": 0, "human_label_rows": 0,
        }
        assert pack["trends"]["30"]["prompt_versions"]["spans_promotion"] is True

    def test_one_prompt_version_is_not_flagged(self):
        pack = build([article(labels=[label(social=1)]), article(labels=[label(social=0)])])
        assert pack["provenance"]["prompt_versions"]["spans_promotion"] is False

    def test_human_and_unrecorded_rows_are_counted_not_versions(self):
        pack = build([
            article(labels=[label(social=1)]),
            article(labels=[label(social=1, prompt_version=None, labeled_by="human")]),
            article(labels=[label(social=1, prompt_version="manual", labeled_by="human_correction")]),
            article(labels=[label(social=1, prompt_version=None)]),  # an LLM row, no version
        ])
        assert pack["provenance"]["prompt_versions"] == {
            "versions": ["v1.14.0"], "spans_promotion": False,
            "unrecorded_llm_rows": 1, "human_label_rows": 2,
        }


class TestRankMovement:
    def test_ends_at_the_window_end_or_the_nearest_earlier_and_missing_brands_are_null(self):
        snaps = [snap(2, {"Nike": 1, "Puma": 2}), snap(10, {"Nike": 3}),
                 snap(12, {"nike": 2, "Adidas": 1}), snap(20, {"Nike": 9})]
        moved = rank_movement(snaps, date(2001, 3, 1), date(2001, 3, 14))
        assert moved["from_snapshot"]["period_end"] == "2001-03-02"
        assert moved["to_snapshot"]["period_end"] == "2001-03-12"
        assert moved["brands"] == {
            "Adidas": {"from": None, "to": 1},
            "Nike": {"from": 1, "to": 2},
            "Puma": {"from": 2, "to": None},
        }

    def test_the_snapshot_records_its_own_period(self):
        moved = rank_movement([snap(12, {"Nike": 1}, period_days=7)],
                              date(2001, 3, 1), date(2001, 3, 14))
        assert moved["to_snapshot"]["period_days"] == 7

    def test_no_snapshot_in_the_window_is_null(self):
        assert rank_movement([snap(20, {"Nike": 1})], date(2001, 3, 1), date(2001, 3, 14)) is None

    @pytest.mark.parametrize("ranks", [{"Nike": 1, "nike": 5}, {"nike": 5, "Nike": 1}])
    def test_two_spellings_of_one_brand_are_refused_whatever_their_order(self, ranks):
        with pytest.raises(ValueError, match="two spellings"):
            rank_movement([snap(12, ranks)], date(2001, 3, 1), date(2001, 3, 14))


class TestDedupAndItems:
    def test_duplicates_are_removed_and_the_pair_recorded(self):
        newer = article(day=6, title="Same story", labels=[label(social=1, evidence=[
            EvidenceRecord("social", "x", 0.5, 0.5)])])
        older = article(day=4, title="Same story", labels=[label(social=1, evidence=[
            EvidenceRecord("social", "y", 0.5, 0.5)])])
        other = article(day=5, title="Another story", labels=[label(social=1)])
        pack = build([older, newer, other])
        assert pack["dedup"]["before"] == 3 and pack["dedup"]["after"] == 2
        assert pack["dedup"]["removed_pairs"] == [
            {"kept_id": newer.id, "removed_id": older.id, "similarity": 1.0}
        ]
        assert pack["dedup"]["embedding_model"] == "one-hot"
        assert [a["id"] for a in pack["articles"]] == [other.id, newer.id]
        assert pack["tallies"]["categories"]["social"]["n"] == 2

    def test_excerpts_rank_by_rerank_then_relevance_and_are_capped(self):
        evidence = [
            EvidenceRecord("social", "no rerank", None, 0.99),
            EvidenceRecord("social", "low", 0.1, 0.9),
            EvidenceRecord("social", "high", 0.9, 0.1),
            EvidenceRecord("social", "tie b", 0.5, 0.2),
            EvidenceRecord("social", "tie a", 0.5, 0.8),
            EvidenceRecord("governance", "other category", 1.0, 1.0),
        ]
        pack = build([article(labels=[label(social=1, evidence=evidence)])], top_evidence=3)
        assert pack["articles"][0]["brands"]["Nike"]["social"]["excerpts"] == ["high", "tie a", "tie b"]

    def test_positive_items_fall_back_to_the_longest_trend_window(self):
        early_positive = article(day=1, labels=[label(environmental=1)])
        window_negative = article(day=10, labels=[label(social=-1)])
        pack = build([early_positive, window_negative], start=date(2001, 3, 8), trend_days=(30, 10))
        positives = pack["positive_items"]
        assert positives["fallback"] is True and positives["fallback_days"] == 30
        assert [p["article_id"] for p in positives["items"]] == [early_positive.id]

    def test_positive_items_from_the_window_are_not_a_fallback(self):
        pack = build([article(labels=[label(social=1)])])
        assert pack["positive_items"]["fallback"] is False
        assert len(pack["positive_items"]["items"]) == 1


class TestSchema:
    def test_the_key_sets_are_frozen(self):
        # D052 §5: no build time or builder commit in the hashed body. Adding a key is a schema
        # change, made here on purpose and with SCHEMA_VERSION in mind.
        pack = build([article(labels=[label(social=1)])], trend_days=(90, 60))
        assert pack["schema_version"] == SCHEMA_VERSION
        assert set(pack) == {
            "schema_version", "window", "funnel", "esg_share", "dedup", "articles", "tallies",
            "label_duplicates", "positive_items", "trends", "provenance",
        }
        assert set(pack["provenance"]) == {
            "arguments", "query", "row_counts", "prompt_versions", "notes",
        }
        assert set(pack["provenance"]["arguments"]) == {
            "start", "end", "trend_days", "min_n", "top_evidence",
        }
        assert set(pack["dedup"]) == {
            "before", "after", "removed", "similarity_threshold", "require_label_match",
            "embedding_model", "removed_pairs",
        }
        assert set(pack["trends"]) == {"90", "60"}
        assert set(pack["trends"]["60"]) == {
            "start", "end", "days", "dedup", "tallies", "label_duplicates", "esg_share",
            "esg_share_by_brand", "below_min_n", "rank_movement", "prompt_versions",
        }
        assert set(pack["esg_share"]) == {
            "judged_articles", "labeled_judged_articles", "share", "labeled_without_judgment",
            "labeled_judged_not_sportswear", "numerator_tuples_by_sentiment",
        }
        assert set(pack["articles"][0]) == {"id", "title", "source", "url", "published_at", "brands"}


class TestDeterminism:
    def _articles(self):
        same_time = datetime(2001, 3, 9, 12, tzinfo=timezone.utc)
        return [
            article(day=d, title=f"story {d % 3}",
                    labels=[label("Nike", social=1, evidence=[EvidenceRecord("social", f"e{d}", 0.5, None)])])
            for d in range(1, 9)
        ] + [
            # one story published twice at the same instant: the lower id must be kept
            at(article(title="tied story", labels=[label("Puma", social=0)],
                       id="00000000-0000-0000-0000-00000000000a"), same_time),
            at(article(title="tied story", labels=[label("Puma", social=0)],
                       id="00000000-0000-0000-0000-00000000000b"), same_time),
            # duplicate label rows, one pair agreeing and one conflicting
            article(day=10, labels=[label("Nike", governance=-1), label("nike", governance=-1)]),
            article(day=11, labels=[label("Adidas", social=1), label("Adidas", social=-1)]),
            article(day=12, labels=[label("Puma", governance=1, prompt_version="v1.13.0")]),
            article("skipped", day=3, reason=SKIP_NO_ESG_CATEGORIES),
        ]

    def test_same_inputs_give_the_same_bytes_whatever_the_input_order(self):
        articles = self._articles()
        judgments = [judged(a) for a in articles]
        first = render_pack(build(articles, judgments))
        for seed in range(5):
            shuffled, shuffled_judgments = articles[:], judgments[:]
            random.Random(seed).shuffle(shuffled)
            random.Random(seed + 100).shuffle(shuffled_judgments)
            assert render_pack(build(shuffled, shuffled_judgments)) == first
        pack = json.loads(first)
        assert pack["content_sha256"] == content_hash(pack)
        tied = [p for p in pack["dedup"]["removed_pairs"] if p["kept_id"].startswith("00000000")]
        assert tied == [{
            "kept_id": "00000000-0000-0000-0000-00000000000a",
            "removed_id": "00000000-0000-0000-0000-00000000000b",
            "similarity": 1.0,
        }]

    def test_a_changed_value_changes_the_hash(self):
        articles = self._articles()
        before = json.loads(render_pack(build(articles)))["content_sha256"]
        # the newest article is kept by dedup, so its URL is in the pack
        changed = articles[:-2] + [replace(articles[-2], url="https://example.com/changed")] + articles[-1:]
        assert json.loads(render_pack(build(changed)))["content_sha256"] != before

    def test_the_hash_reads_the_canonical_form(self):
        # key order does not matter; floats count to FLOAT_DIGITS (6) places
        assert content_hash({"a": 1, "b": {"c": 2, "d": 3}}) == content_hash({"b": {"d": 3, "c": 2}, "a": 1})
        assert content_hash({"x": 0.1234567}) == content_hash({"x": 0.123457})
        assert content_hash({"x": 0.12345}) != content_hash({"x": 0.123457})
        # a tampered body no longer matches its recorded hash
        rendered = json.loads(render_pack(build(self._articles())))
        tampered = {**rendered, "window": {**rendered["window"], "days": 99}}
        assert content_hash(tampered) != rendered["content_sha256"]


class TestCli:
    NOW = datetime(2001, 3, 15, 2, 0, tzinfo=timezone.utc)

    def test_end_defaults_to_the_last_complete_utc_day(self):
        import build_digest_pack

        args = build_digest_pack.parse_args([], now=self.NOW)
        assert (args.start, args.end) == (date(2001, 3, 1), date(2001, 3, 14))
        # 2001-03-14 18:00 at UTC-8 is 2001-03-15 02:00 UTC: the UTC date decides
        pacific = self.NOW.astimezone(timezone(timedelta(hours=-8)))
        assert build_digest_pack.parse_args([], now=pacific).end == date(2001, 3, 14)

    def test_the_default_clock_is_utc(self, monkeypatch):
        import build_digest_pack

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return TestCli.NOW.astimezone(tz) if tz else TestCli.NOW.replace(tzinfo=None) - timedelta(hours=8)

        monkeypatch.setattr(build_digest_pack, "datetime", Clock)
        assert build_digest_pack.last_complete_day() == date(2001, 3, 14)

    def test_an_end_that_is_not_a_complete_utc_day_is_refused(self):
        import build_digest_pack

        for end in ("2001-03-15", "2001-03-16"):
            with pytest.raises(SystemExit):
                build_digest_pack.parse_args(["--end", end], now=self.NOW)
        assert build_digest_pack.parse_args(["--end", "2001-03-14"], now=self.NOW).end == END

    def test_start_after_end_and_start_with_days_are_refused(self):
        import build_digest_pack

        with pytest.raises(SystemExit):
            build_digest_pack.parse_args(["--start", "2001-03-10", "--end", "2001-03-01"], now=self.NOW)
        with pytest.raises(SystemExit):
            build_digest_pack.parse_args(["--start", "2001-03-01", "--days", "7"], now=self.NOW)
        args = build_digest_pack.parse_args(["--days", "7", "--end", "2001-03-14"], now=self.NOW)
        assert args.start == date(2001, 3, 8)

    def test_the_default_output_is_a_draft(self, monkeypatch, tmp_path, capsys):
        import build_digest_pack

        drafts, published = tmp_path / "packs" / "drafts", tmp_path / "packs"
        monkeypatch.setattr(build_digest_pack, "DRAFTS_DIR", drafts)
        monkeypatch.setattr(build_digest_pack, "PUBLISHED_DIR", published)
        assert build_digest_pack.default_output(END) == drafts / "2001-03-14.json"
        # main writes there: an existing draft is refused before any database access
        drafts.mkdir(parents=True)
        (drafts / "2001-03-14.json").write_text("draft")
        assert build_digest_pack.main(["--end", "2001-03-14"]) == 1
        assert str(drafts / "2001-03-14.json") in capsys.readouterr().err

    def test_an_existing_output_is_not_overwritten(self, tmp_path):
        import build_digest_pack

        out = tmp_path / "pack.json"
        out.write_text("published")
        assert build_digest_pack.main(["--end", "2001-03-14", "-o", str(out)]) == 1
        assert out.read_text() == "published"


requires_postgres = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="Database tests require PostgreSQL. Set RUN_DB_TESTS=1 to run.",
)


@requires_postgres
class TestLoadFromDatabase:
    @pytest.fixture
    def database(self):
        from src.data_collection.database import Database

        # Never DATABASE_URL: it may point at production
        db = Database(
            database_url=os.environ.get(
                "TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5434/esg_news_test"
            )
        )
        db.init_db()
        created = {"articles": [], "runs": [], "snapshots": []}
        yield db, created
        with db.get_session() as session:
            for article_id in created["articles"]:
                session.query(models.Article).filter(models.Article.id == article_id).delete()
            for snapshot_id in created["snapshots"]:
                session.query(models.ScorecardSnapshot).filter(
                    models.ScorecardSnapshot.id == snapshot_id).delete()
            for run_id in created["runs"]:
                session.query(models.LabelingRun).filter(models.LabelingRun.id == run_id).delete()

    def _seed(self, db, created):
        def row(status, day, reason=None, content=None):
            return models.Article(
                article_id=f"test-{uuid.uuid4()}", url=f"https://example.com/{uuid.uuid4()}",
                title=f"t {uuid.uuid4()}", labeling_status=status, labeling_error=reason,
                full_content=content, published_at=datetime(2001, 3, day, 9),
                brands_mentioned=["Nike"],
            )

        def brand_label(a, brand, prompt_version, labeled_by="claude-sonnet", **cats):
            fields = {}
            for category, sentiment in cats.items():
                fields[category] = True
                fields[{"social": "social_sentiment", "governance": "governance_sentiment",
                        "environmental": "environmental_sentiment"}[category]] = sentiment
            return models.BrandLabel(article_id=a.id, brand=brand, labeled_by=labeled_by,
                                     prompt_version=prompt_version, **fields)

        def snapshot(period_days, period_end, rank):
            s = models.ScorecardSnapshot(
                period_days=period_days, period_end=period_end,
                period_start=period_end - timedelta(days=period_days),
            )
            s.brand_scores = [models.ScorecardBrandScore(brand="Nike", rank_position=rank)]
            return s

        with db.get_session() as session:
            run = models.LabelingRun()
            labeled = row("labeled", 3, content="STORY-A as one outlet ran it")
            duplicate = row("labeled", 4, content="STORY-A as another outlet ran it")
            twice = row("labeled", 5)
            stale = row("unlabelable", 6)
            skipped = row("skipped", 7, reason=SKIP_NO_ESG_CATEGORIES)
            unjudged = row("skipped", 8, reason=SKIP_INSUFFICIENT_CONTENT)
            fp = row("false_positive", 9)
            outside = row("labeled", 20)
            articles = [labeled, duplicate, twice, stale, skipped, unjudged, fp, outside]
            session.add_all([run, *articles])
            session.flush()
            session.add_all([
                brand_label(labeled, "Nike", "v1.13.0", social=1),
                brand_label(duplicate, "Nike", "v1.13.0", social=1),
                brand_label(duplicate, "Puma", None, labeled_by="human", social=1),
                brand_label(twice, "Nike", "v1.14.0", governance=-1),
                brand_label(twice, "nike", "v1.14.0", governance=-1),
                brand_label(stale, "On Running", "v1.14.0", social=-1),
                brand_label(outside, "Puma", "v1.14.0", social=1),
            ])
            for a, content_type in ((labeled, "business"), (twice, "business"),
                                    (skipped, "product"), (fp, "other_entity")):
                session.add(models.BrandJudgment(
                    article_id=a.id, labeling_run_id=run.id, brand="Nike",
                    content_type=content_type, reasoning="r", prompt_version="v1.14.0",
                    model="m",
                ))
            fortnight = snapshot(14, date(2001, 3, 13), rank=1)
            month = snapshot(30, date(2001, 3, 14), rank=7)  # another period, left out
            session.add_all([fortnight, month])
            session.flush()
            created["articles"].extend(a.id for a in articles)
            created["runs"].append(run.id)
            created["snapshots"].extend([fortnight.id, month.id])
            return {name: str(a.id) for name, a in (
                ("labeled", labeled), ("duplicate", duplicate), ("twice", twice),
                ("stale", stale))}

    def _params(self):
        return PackParams(start=START, end=END, trend_days=(14,))

    def _build(self, db):
        with db.get_session() as session:
            inputs = load_pack_inputs(session, self._params())
        return build_pack(inputs, self._params(), embed=story_embed, embedding_model="one-hot")

    def test_funnel_denominators_dedup_duplicates_and_prompt_flag(self, database):
        db, created = database
        ids = self._seed(db, created)
        pack = self._build(db)

        assert pack["funnel"]["by_status"] == {
            "labeled": 3, "unlabelable": 1, "skipped": 2, "false_positive": 1,
        }
        assert pack["funnel"]["skipped"] == {"judged": 1, "unjudged": 1, "unattributed": 0}
        # #311 AC3: the stale On Running label on the unlabelable row is not counted, and the
        # query never loads it (build_pack's own filter would hide a query that did)
        assert set(pack["tallies"]["brands"]) == {"Nike", "Puma"}
        assert pack["provenance"]["row_counts"]["brand_labels"] == 5
        # #311 AC5: two label rows for one brand collapse to one tuple, and are reported
        assert pack["label_duplicates"]["collapsed"] == [
            {"article_id": ids["twice"], "brand": "Nike", "label_rows": 2}
        ]
        assert pack["tallies"]["categories"]["governance"]["n"] == 1
        # dedup: the older duplicate story is removed
        assert pack["dedup"]["removed_pairs"] == [
            {"kept_id": ids["duplicate"], "removed_id": ids["labeled"], "similarity": 1.0}
        ]
        assert {a["id"] for a in pack["articles"]} == {ids["duplicate"], ids["twice"]}
        # denominator: judged sportswear among labeled/skipped (not the other_entity negative)
        assert pack["esg_share"]["judged_articles"] == 3
        assert pack["esg_share"]["labeled_judged_articles"] == 2
        assert pack["esg_share"]["labeled_without_judgment"] == 1
        assert pack["provenance"]["prompt_versions"] == {
            "versions": ["v1.13.0", "v1.14.0"], "spans_promotion": True,
            "unrecorded_llm_rows": 0, "human_label_rows": 1,
        }
        # only the 14-day snapshot is read
        moved = pack["trends"]["14"]["rank_movement"]
        assert moved["to_snapshot"]["period_end"] == "2001-03-13"
        assert moved["to_snapshot"]["period_days"] == 14
        assert moved["brands"] == {"Nike": {"from": 1, "to": 1}}

    def test_labels_are_loaded_for_labeled_articles_only(self, database):
        db, created = database
        ids = self._seed(db, created)
        with db.get_session() as session:
            inputs = load_pack_inputs(session, self._params())
        by_id = {a.id: a for a in inputs.articles}
        assert by_id[ids["stale"]].brand_labels == ()
        assert all(not a.brand_labels for a in inputs.articles if a.labeling_status != "labeled")

    def test_the_loader_reads_one_repeatable_read_snapshot(self, database):
        from sqlalchemy import text

        db, _ = database
        with db.get_session() as session:
            load_pack_inputs(session, self._params())
            assert session.execute(text("SHOW transaction_isolation")).scalar() == "repeatable read"
            assert session.execute(text("SHOW transaction_read_only")).scalar() == "on"

    def test_same_database_and_arguments_give_the_same_bytes(self, database):
        db, created = database
        self._seed(db, created)
        assert render_pack(self._build(db)) == render_pack(self._build(db))
