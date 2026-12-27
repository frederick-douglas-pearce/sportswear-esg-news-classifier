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
    SKIP_INCOMPLETE_JUDGMENT,
    SKIP_INSUFFICIENT_CONTENT,
    SKIP_NO_BRANDS,
    SKIP_NO_ESG_CATEGORIES,
    SKIP_NO_ESG_CONTENT,
    SKIP_NO_SPORTSWEAR_BRAND,
    UNJUDGED_SKIP_REASONS,
)
from src.data_collection.provenance import HUMAN, HUMAN_RULINGS, LLM, PRE_CLASSIFIER, UNATTRIBUTED, UNJUDGED
from src.digest import charts
from src.digest.pack import (
    CONFLICTING,
    DEFAULT_TREND_DAYS,
    SCHEMA_1_1_KEYS,
    SCHEMA_1_1_TREND_KEYS,
    SCHEMA_1_2_ARTICLE_KEYS,
    SCHEMA_1_3_FUNNEL_KEYS,
    SCHEMA_VERSION,
    SKIPS_OUTSIDE_JUDGED_CLASSES,
    UNJUDGED_SKIP_CLASSES,
    _skip_class,
    DESCRIPTION_MAX_CHARS,
    LEDE_MAX_CHARS,
    capped_text,
    STORY_GROUP_THRESHOLD,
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


def vector_embed(vectors: dict[str, tuple[float, float]]):
    """An embedder keyed on a ``V-<name>`` marker in the text, so a test sets each pair's cosine
    similarity; a text with no marker gets its own orthogonal direction."""
    def embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 2 + len(texts)))
        for row, text in enumerate(texts):
            if m := re.search(r"V-(\w+)", text):
                out[row, :2] = vectors[m.group(1)]
            else:
                out[row, 2 + row] = 1.0
        return out
    return embed


def guarded(brand="Nike", **cats) -> LabelRecord:
    """A label with one evidence row per category: the dedup's label guard reads evidence rows
    (``get_article_labels``, #324), so two such labels on different categories differ for it."""
    return label(brand, evidence=[EvidenceRecord(c, f"{brand} {c}", 0.5, 0.5) for c in cats], **cats)


def unit(similarity: float) -> tuple[float, float]:
    """A unit vector at cosine ``similarity`` to (1, 0)."""
    return (similarity, (1 - similarity ** 2) ** 0.5)


def build(articles=(), judgments=(), snapshots=(), null_published_at=0, embed=one_hot_embed, **params):
    params = PackParams(start=params.pop("start", START), end=params.pop("end", END),
                        trend_days=params.pop("trend_days", (30,)), **params)
    inputs = PackInputs(tuple(articles), tuple(judgments), tuple(snapshots), null_published_at)
    return build_pack(inputs, params, embed=embed, embedding_model="one-hot")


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


class TestSkipsOutsideJudged:
    """Schema 1.3's funnel.skips_outside_judged (#420, D080)."""

    def test_each_skip_with_no_sportswear_row_is_classed_by_who_judged_it_then_its_reason(self):
        ruled = next(i for i, status in HUMAN_RULINGS.items() if status == "skipped")
        inside = article("skipped", reason=SKIP_NO_ESG_CONTENT)  # a sportswear row: judged, not here
        not_sportswear = article("skipped", reason=SKIP_INCOMPLETE_JUDGMENT)  # its only row is not sportswear
        rows = [
            article("skipped", reason=SKIP_INSUFFICIENT_CONTENT),
            article("skipped", reason=SKIP_NO_BRANDS),
            article("skipped", reason=SKIP_NO_ESG_CONTENT),
            article("skipped", reason=SKIP_NO_SPORTSWEAR_BRAND),
            not_sportswear,
            article("skipped", reason=MANUAL_SKIP_REASON),
            # A human ruling wins over an unjudged stored reason: who judged it comes first
            article("skipped", reason=SKIP_INSUFFICIENT_CONTENT, id=ruled),
            article("skipped", reason=SKIP_NO_ESG_CATEGORIES),
            article("skipped", reason="Some old free-text reason"),
            article("skipped", reason=None),
            inside,
            article("labeled", labels=[label(social=1)]),  # not a skip
            article("false_positive"),
        ]
        judgments = [judged(inside), judged(not_sportswear, content_type="other_entity")]
        pack = build(rows, judgments)
        assert pack["funnel"]["skips_outside_judged"] == {
            "insufficient_content": 1,
            "no_brands_mentioned": 1,
            "no_verdict": 2,
            "brand_unjudged": 1,
            "human_ruled": 2,
            "llm_judged_without_row": 1,
            "unattributed": 2,
        }
        # The classes add up to the skips the ESG share's denominator leaves out
        share = pack["esg_share"]
        outside = pack["funnel"]["by_status"]["skipped"] - (
            share["judged_articles"] - share["labeled_judged_articles"]
        )
        assert sum(pack["funnel"]["skips_outside_judged"].values()) == outside == 10

    def test_every_class_is_present_when_none_is_held(self):
        pack = build([article("labeled", labels=[label(social=1)]), article("unlabelable")])
        assert pack["funnel"]["skips_outside_judged"] == dict.fromkeys(SKIPS_OUTSIDE_JUDGED_CLASSES, 0)

    def test_only_the_window_is_classed(self):
        # The funnel is the window's; a trend-only skip is in no class (trend tables are out of
        # #420's scope)
        pack = build([article("skipped", day=1, reason=SKIP_NO_ESG_CONTENT)], start=date(2001, 3, 2))
        assert sum(pack["funnel"]["skips_outside_judged"].values()) == 0

    def test_the_unjudged_classes_cover_every_unjudged_reason_exactly(self):
        # A later unjudged reason must be given a class, never fall into another one
        assert set(UNJUDGED_SKIP_CLASSES) == set(UNJUDGED_SKIP_REASONS)

    @pytest.mark.parametrize("source, expected", [
        (HUMAN, "human_ruled"),
        # funnel() passes no FP action, so it sees PRE_CLASSIFIER; LLM is the same class for a
        # caller that passes one (derive_label_source's llm_era)
        (LLM, "llm_judged_without_row"),
        (PRE_CLASSIFIER, "llm_judged_without_row"),
        (UNATTRIBUTED, "unattributed"),
    ])
    def test_a_judged_or_unattributed_skip_is_classed_by_its_source_alone(self, source, expected):
        # The stored reason does not decide these classes, even an unjudged one
        assert _skip_class(source, SKIP_INSUFFICIENT_CONTENT, "a-skip") == expected

    def test_an_unjudged_reason_with_no_class_is_refused_by_id(self):
        with pytest.raises(ValueError, match="a-skip"):
            _skip_class(UNJUDGED, "A reason no class has", "a-skip")

    def test_the_classes_are_the_ones_the_funnel_check_pins_for_1_3(self):
        assert SCHEMA_VERSION == "1.3"
        assert set(SKIPS_OUTSIDE_JUDGED_CLASSES) == charts.SKIP_CLASSES_BY_SCHEMA["1.3"]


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

    def test_a_digital_only_labeled_article_counts_in_the_numerator(self):
        # The funnel caption names "digital" for the third count because of this (#386)
        digital = article("labeled", labels=[label(digital_transformation=1)])
        share = build([digital], [judged(digital)])["esg_share"]
        assert share["judged_articles"] == 1
        assert share["labeled_judged_articles"] == 1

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


class TestStoryGroups:
    """D063 §3: the window's kept articles, similarity alone, anchor-based, threshold 0.70."""

    def test_the_threshold_is_pinned_at_0_70(self):
        assert STORY_GROUP_THRESHOLD == 0.70

    def _pair(self, similarity, **article_fields):
        newer = article(day=8, title="V-a verdict", labels=[guarded("Adidas", social=-1)])
        older = article(day=6, title="V-b verdict", labels=[guarded("Adidas", governance=-1)])
        if article_fields:
            newer, older = replace(newer, **article_fields), replace(older, **article_fields)
        pack = build([older, newer], embed=vector_embed({"a": unit(1.0), "b": unit(similarity)}))
        return newer, older, pack

    def test_one_story_under_two_label_sets_is_one_group(self):
        # The label guard keeps both (different categories); the story group joins them
        newer, older, pack = self._pair(0.781234)
        assert pack["dedup"]["after"] == 2
        groups = pack["story_groups"]
        assert (groups["threshold"], groups["label_guard"]) == (0.70, False)
        assert groups["embedding_model"] == "one-hot"
        # similarities rounded to SIMILARITY_DIGITS (4)
        assert groups["groups"] == [
            {"anchor_id": newer.id, "members": [{"id": older.id, "similarity": 0.7812}]}
        ]

    def test_the_threshold_is_the_one_compared(self):
        # either side of 0.70, not at it: the exact boundary is a float coin toss
        assert len(self._pair(0.705)[2]["story_groups"]["groups"]) == 1
        assert self._pair(0.695)[2]["story_groups"]["groups"] == []

    def test_a_pair_exactly_at_the_threshold_is_grouped(self, monkeypatch):
        # (1, 0) and (0.6, 0.8) have cosine exactly 0.6 in float: with the threshold set there, only
        # an at-or-above comparison groups the pair
        import src.digest.pack as pack_module

        monkeypatch.setattr(pack_module, "STORY_GROUP_THRESHOLD", 0.6)
        newer = article(day=8, title="V-a", labels=[guarded(social=-1)])
        older = article(day=6, title="V-b", labels=[guarded(governance=-1)])
        pack = build([older, newer], embed=vector_embed({"a": (1.0, 0.0), "b": (0.6, 0.8)}))
        assert pack["story_groups"]["groups"] == [
            {"anchor_id": newer.id, "members": [{"id": older.id, "similarity": 0.6}]}
        ]

    def test_a_pair_the_dedup_keeps_apart_below_the_threshold_is_not_grouped(self):
        # 0.65: at or above the dedup's 0.56 (so only the guard keeps them apart), below 0.70
        _, _, pack = self._pair(0.65)
        assert pack["dedup"]["after"] == 2
        assert pack["story_groups"]["groups"] == []

    def test_long_content_embeds_by_the_one_text_rule(self):
        # every pass reads vectors embed_once made from embedding_text; a pass building its text
        # another way (e.g. a shorter content cut) would miss the lookup and raise
        _, _, pack = self._pair(0.78, full_content="x" * 1500, description="d")
        assert len(pack["story_groups"]["groups"]) == 1

    def test_groups_do_not_chain(self):
        # a~b and b~c at 0.75, a~c at about 0.13: the anchor takes b only, and c is left alone
        a = article(day=9, title="V-a", labels=[guarded(social=-1)])
        b = article(day=8, title="V-b", labels=[guarded(governance=-1)])
        c = article(day=7, title="V-c", labels=[guarded(environmental=-1)])
        angle = np.arccos(0.75)
        vectors = {"a": (1.0, 0.0), "b": (np.cos(angle), np.sin(angle)),
                   "c": (np.cos(2 * angle), np.sin(2 * angle))}
        pack = build([c, a, b], embed=vector_embed(vectors))
        assert [(g["anchor_id"], [m["id"] for m in g["members"]])
                for g in pack["story_groups"]["groups"]] == [(a.id, [b.id])]

    def test_an_article_joins_one_group_only(self):
        # a (newest) and b each at about 0.77 to c, a~b about 0.17: a takes c; b may not take it again
        a = article(day=9, title="V-a", labels=[guarded(social=-1)])
        b = article(day=8, title="V-b", labels=[guarded(governance=-1)])
        c = article(day=7, title="V-c", labels=[guarded(environmental=-1)])
        angle = np.radians(40)
        vectors = {"a": (np.cos(angle), np.sin(angle)), "b": (np.cos(angle), -np.sin(angle)),
                   "c": (1.0, 0.0)}
        pack = build([a, b, c], embed=vector_embed(vectors))
        assert pack["dedup"]["after"] == 3
        assert [(g["anchor_id"], [m["id"] for m in g["members"]])
                for g in pack["story_groups"]["groups"]] == [(a.id, [c.id])]

    def test_groups_sort_by_anchor_and_members_oldest_first(self):
        early = [article(day=d, title=f"V-{n}", labels=[guarded(**{cat: 1})])
                 for d, n, cat in ((3, "x", "social"), (2, "y", "governance"))]
        late = [article(day=d, title=f"V-{n}", labels=[guarded(**{cat: 1})])
                for d, n, cat in ((12, "p", "social"), (10, "q", "governance"), (11, "r", "environmental"))]
        vectors = {"x": (1.0, 0.0), "y": (1.0, 0.0), "p": (0.0, 1.0), "q": (0.0, 1.0), "r": (0.0, 1.0)}
        pack = build(late + early, embed=vector_embed(vectors))
        groups = pack["story_groups"]["groups"]
        assert [g["anchor_id"] for g in groups] == [early[0].id, late[0].id]
        assert [m["id"] for m in groups[1]["members"]] == [late[1].id, late[2].id]

    def test_only_the_windows_kept_articles_are_grouped(self):
        # a trend-only article on the same story is not a window story
        window = article(day=8, title="V-a", labels=[guarded(social=-1)])
        trend_only = at(article(title="V-b", labels=[guarded(governance=-1)]),
                        datetime(2001, 2, 20, 12, tzinfo=timezone.utc))
        pack = build([window, trend_only], embed=vector_embed({"a": unit(1.0), "b": unit(0.9)}))
        assert pack["story_groups"]["groups"] == []

    def test_a_removed_duplicate_and_a_skip_are_not_grouped(self):
        # the dedup removes the older of two same-story, same-label articles; a skipped article on
        # the story is not labeled. Only the kept article is left, so no group
        kept = article(day=8, title="V-a dup", labels=[guarded(social=-1)])
        removed = article(day=6, title="V-a dup", labels=[guarded(social=-1)])
        skip = article("skipped", day=7, title="V-a skip", reason=SKIP_NO_ESG_CATEGORIES)
        pack = build([kept, removed, skip], embed=vector_embed({"a": unit(1.0)}))
        assert pack["dedup"]["after"] == 1
        assert pack["story_groups"]["groups"] == []


class TestEmbedOnce:
    """D063 §2: one embed call per build over every distinct text in the trend window, in id order."""

    def test_every_pass_reads_one_call(self):
        calls: list[list[str]] = []

        def counting(texts):
            calls.append(list(texts))
            return one_hot_embed(texts)

        rows = [article(day=d, title=f"story {d % 3}", labels=[label(social=1)]) for d in range(1, 10)]
        rows += [article("skipped", day=4, title="skip"), article("false_positive", day=5, title="fp")]
        rows += [at(article(title="old", labels=[label(social=1)]),
                    datetime(2001, 2, 20, tzinfo=timezone.utc))]
        build(rows, [judged(a) for a in rows], embed=counting, trend_days=(30, 20))
        assert len(calls) == 1
        by_id = sorted(rows, key=lambda a: a.id)
        expected: list[str] = []
        for a in by_id:
            if f"{a.title} " not in expected:
                expected.append(f"{a.title} ")
        assert calls[0] == expected

    def test_no_articles_no_call(self):
        def refuse(texts):
            raise AssertionError("embed called")

        assert build([], embed=refuse)["story_groups"]["groups"] == []

    def test_embedding_text_is_the_title_and_the_start_of_the_content(self):
        from src.scorecard.dedup import embedding_text

        a = replace(article(title="T"), full_content="x" * 1500, description="d")
        assert embedding_text(a) == "T " + "x" * 1000
        assert embedding_text(replace(a, full_content=None)) == "T d"
        assert embedding_text(replace(a, full_content=None, description=None)) == "T "


class TestOneDedupPass:
    """D063 §2: the labeled articles are deduplicated once, over the longest trend table; the window
    and every trend table read their kept sets, counts and removed pairs off that pass."""

    def _rows(self):
        utc = timezone.utc
        self.window_new = article(day=8, title="story A", labels=[label(social=1)])
        self.feb_twin = at(article(title="story A", labels=[label(social=1)]), datetime(2001, 2, 20, tzinfo=utc))
        self.dup_new = article(day=6, title="story B", labels=[label(social=1)])
        self.dup_old = article(day=3, title="story B", labels=[label(social=1)])
        self.other = article(day=5, title="story C", labels=[label(governance=1)])
        return [self.window_new, self.feb_twin, self.dup_new, self.dup_old, self.other]

    def test_one_labeled_pass_for_every_table(self, monkeypatch):
        import src.digest.pack as pack_module

        real, labeled_calls = pack_module.deduplicate_articles, []

        def spy(articles, **kw):
            if any(a.labeling_status == "labeled" for a in articles):
                labeled_calls.append(len(articles))
            return real(articles, **kw)

        monkeypatch.setattr(pack_module, "deduplicate_articles", spy)
        build(self._rows(), trend_days=(30, 20))
        assert labeled_calls == [5]  # the 30-day table's labeled articles, once

    def test_each_range_is_the_pass_restricted_to_it(self):
        from src.scorecard.dedup import deduplicate_articles

        rows = self._rows()
        pack = build(rows, trend_days=(30, 20))
        # the window: what a pass over the window alone keeps, with its own pair only
        window = [a for a in rows if a.published_at >= datetime(2001, 3, 1, tzinfo=timezone.utc)]
        alone, _ = deduplicate_articles(
            sorted(window, key=lambda a: (-a.published_at.timestamp(), a.id)),
            similarity_threshold=0.56, require_label_match=True, embed=one_hot_embed,
        )
        assert {a["id"] for a in pack["articles"]} == {a.id for a in alone}
        assert (pack["dedup"]["before"], pack["dedup"]["after"], pack["dedup"]["removed"]) == (4, 3, 1)
        assert [(p["kept_id"], p["removed_id"]) for p in pack["dedup"]["removed_pairs"]] == [
            (self.dup_new.id, self.dup_old.id)
        ]
        # the 30-day table also removes the February twin, against the window's article
        thirty = pack["trends"]["30"]["dedup"]
        assert (thirty["before"], thirty["after"], thirty["removed"]) == (5, 3, 2)
        assert {(p["kept_id"], p["removed_id"]) for p in thirty["removed_pairs"]} == {
            (self.dup_new.id, self.dup_old.id), (self.window_new.id, self.feb_twin.id),
        }
        # the 20-day table starts 2001-02-23, after the twin
        twenty = pack["trends"]["20"]["dedup"]
        assert (twenty["before"], twenty["after"]) == (4, 3)


    def test_a_removed_pairs_similarity_is_rounded(self):
        # removed_pairs record the similarity to SIMILARITY_DIGITS (4), in the window and the trend
        newer = article(day=8, title="V-a", labels=[label(social=1)])
        older = article(day=6, title="V-b", labels=[label(social=1)])
        pack = build([older, newer], embed=vector_embed({"a": unit(1.0), "b": unit(0.912345)}))
        for dedup in (pack["dedup"], pack["trends"]["30"]["dedup"]):
            assert dedup["removed_pairs"] == [
                {"kept_id": newer.id, "removed_id": older.id, "similarity": 0.9123}
            ]


class TestTrendLength:
    def test_a_trend_window_shorter_than_the_window_is_refused(self):
        with pytest.raises(ValueError, match="at least the window"):
            PackParams(start=START, end=END, trend_days=(30, 13))
        PackParams(start=START, end=END, trend_days=(14,))

    def test_the_default_trend_window_is_13_weeks(self):
        assert DEFAULT_TREND_DAYS == (91,)
        assert PackParams(start=START, end=END).trend_days == (91,)


class TestBrandItems:
    """D063 §4: deduplicated (article, brand, category) items, every window brand, window marked."""

    def _pack(self):
        utc = timezone.utc
        self.feb = at(article(labels=[label("Nike", social=1, governance=0)]), datetime(2001, 2, 20, tzinfo=utc))
        self.window_nike = article(day=5, labels=[label("Nike", social=-1), label("Puma", social=1)])
        self.hoka = article(day=6, labels=[label("Hoka", environmental=1)])
        self.adidas_trend_only = at(article(labels=[label("Adidas", social=1)]), datetime(2001, 2, 21, tzinfo=utc))
        self.removed = article(day=3, title="dup", labels=[label("Hoka", environmental=1)])
        self.kept_dup = article(day=4, title="dup", labels=[label("Hoka", environmental=1)])
        return build([self.feb, self.window_nike, self.hoka, self.adidas_trend_only, self.removed,
                      self.kept_dup], min_n=5)

    def test_every_window_brand_below_min_n_included_and_no_other(self):
        items = self._pack()["trends"]["30"]["brand_items"]
        assert list(items) == ["Hoka", "Nike", "Puma"]  # Adidas has no window item

    def test_items_mark_the_window_by_id_and_sort_by_date(self):
        items = self._pack()["trends"]["30"]["brand_items"]
        assert items["Nike"] == [
            {"article_id": self.feb.id, "date": "2001-02-20", "category": "governance",
             "sentiment": "neutral", "in_window": False},
            {"article_id": self.feb.id, "date": "2001-02-20", "category": "social",
             "sentiment": "positive", "in_window": False},
            {"article_id": self.window_nike.id, "date": "2001-03-05", "category": "social",
             "sentiment": "negative", "in_window": True},
        ]
        # the removed duplicate is not an item
        assert [i["article_id"] for i in items["Hoka"]] == [self.kept_dup.id, self.hoka.id]

    def test_one_days_items_sort_by_article_id_not_the_pass_order(self):
        # the dedup pass hands items over newest first; the lower id is the older article here, so
        # only a sort on article_id puts it first
        utc = timezone.utc
        early = at(article(labels=[label("Nike", social=1)], id="00000000-0000-0000-0000-000000000001"),
                   datetime(2001, 3, 7, 6, tzinfo=utc))
        late = at(article(labels=[label("Nike", social=1)], id="00000000-0000-0000-0000-000000000002"),
                  datetime(2001, 3, 7, 18, tzinfo=utc))
        items = build([late, early])["trends"]["30"]["brand_items"]["Nike"]
        assert [i["article_id"] for i in items] == [early.id, late.id]

    def test_items_aggregate_to_the_trend_and_window_tallies(self):
        pack = self._pack()
        trend = pack["trends"]["30"]
        for brand, rows in trend["brand_items"].items():
            for scope, tallies, keep in (("trend", trend["tallies"], lambda r: True),
                                         ("window", pack["tallies"], lambda r: r["in_window"])):
                counts: dict = {}
                for r in filter(keep, rows):
                    counts.setdefault(r["category"], {}).setdefault(r["sentiment"], 0)
                    counts[r["category"]][r["sentiment"]] += 1
                expected = {
                    cat: {b: n for b, n in c.items() if b != "n" and n}
                    for cat, c in tallies["brands"][brand]["categories"].items()
                }
                assert counts == expected, (brand, scope)


class TestWeekly:
    """D063 §5: weeks ending Sunday, after near-duplicate removal, nested by construction."""

    def _pack(self):
        utc = timezone.utc
        esg = article(day=5, labels=[label(social=1)])
        labeled_unjudged = article(day=6, labels=[label(social=1)])
        skip_old = article("skipped", day=6, title="dup skip", reason=SKIP_NO_ESG_CATEGORIES)
        skip_new = article("skipped", day=7, title="dup skip", reason=SKIP_NO_ESG_CATEGORIES)
        # same text as the judged skips and newer: a mixed pass would remove them; its own class does not
        fp_same_text = article("false_positive", day=8, title="dup skip")
        feb_fp = at(article("false_positive"), datetime(2001, 2, 20, 12, tzinfo=utc))
        unjudged_skip = article("skipped", day=12, reason=SKIP_INSUFFICIENT_CONTENT)
        # two judged ESG articles on one story with one label set: the labeled class is deduplicated
        esg_dup_old = article(day=2, title="esg dup", labels=[label(governance=-1)])
        esg_dup_new = article(day=3, title="esg dup", labels=[label(governance=-1)])
        # two false positives on one story: the rest class is deduplicated
        fp_dup_a = article("false_positive", day=9, title="fp dup")
        fp_dup_b = article("false_positive", day=10, title="fp dup")
        # judged, but not sportswear: collected only
        mention_labeled = article(day=13, labels=[label(social=1)])
        mention_skip = article("skipped", day=14, reason=SKIP_NO_ESG_CATEGORIES)
        # judged in the trend-only stretch, outside the window's judgments
        feb_esg = at(article(labels=[label(social=1)]), datetime(2001, 2, 21, 12, tzinfo=utc))
        feb_skip = at(article("skipped", reason=SKIP_NO_ESG_CATEGORIES), datetime(2001, 2, 22, 12, tzinfo=utc))
        rows = [esg, labeled_unjudged, skip_old, skip_new, fp_same_text, feb_fp, unjudged_skip,
                esg_dup_old, esg_dup_new, fp_dup_a, fp_dup_b, mention_labeled, mention_skip,
                feb_esg, feb_skip]
        judgments = [judged(a) for a in (esg, skip_old, skip_new, esg_dup_old, esg_dup_new, feb_esg, feb_skip)]
        judgments += [judged(mention_labeled, content_type="mention_only"),
                      judged(mention_skip, content_type="mention_only")]
        return build(rows, judgments)

    def test_every_week_ending_sunday_is_listed_with_its_days(self):
        weekly = self._pack()["trends"]["30"]["weekly"]
        # trend 2001-02-13 (Tue) .. 2001-03-14 (Wed); window from 2001-03-01 (Thu)
        assert [(w["week_end"], w["days_in_trend"], w["days_in_window"]) for w in weekly] == [
            ("2001-02-18", 6, 0), ("2001-02-25", 7, 0), ("2001-03-04", 7, 4),
            ("2001-03-11", 7, 7), ("2001-03-18", 3, 3),
        ]
        assert sum(w["days_in_trend"] for w in weekly) == 30
        assert sum(w["days_in_window"] for w in weekly) == 14

    def test_counts_after_dedup_per_class(self):
        weekly = {w["week_end"]: w for w in self._pack()["trends"]["30"]["weekly"]}
        assert {k: (w["collected"], w["judged"], w["labeled"]) for k, w in weekly.items()} == {
            "2001-02-18": (0, 0, 0),  # an empty week is a zero, not a gap
            # the February false positive, ESG article and judged skip
            "2001-02-25": (3, 2, 1),
            # the kept one of the two judged ESG duplicates
            "2001-03-04": (1, 1, 1),
            # esg; labeled without a judgment (collected only); one of the two judged skips;
            # the false positive sharing their text, deduplicated in its own class; one of the
            # two duplicate false positives
            "2001-03-11": (5, 2, 1),
            # the unjudged skip, and the two judged not sportswear (collected only)
            "2001-03-18": (3, 0, 0),
        }

    def test_the_series_nest_in_every_week(self):
        for w in self._pack()["trends"]["30"]["weekly"]:
            assert w["labeled"] <= w["judged"] <= w["collected"]

    def test_labeled_counts_after_dedup_unlike_the_esg_share(self):
        # esg_share counts before dedup: esg, both ESG duplicates and the February one; the weekly
        # series removes one of the duplicates
        trend = self._pack()["trends"]["30"]
        assert trend["esg_share"]["labeled_judged_articles"] == 4
        assert sum(w["labeled"] for w in trend["weekly"]) == 3

    def test_a_window_ending_sunday_is_13_whole_weeks(self):
        utc = timezone.utc
        sunday_late = at(article("pending"), datetime(2001, 3, 11, 23, 59, 59, tzinfo=utc))
        monday_early = at(article("pending"), datetime(2001, 3, 12, 0, 0, tzinfo=utc))
        pack = build([sunday_late, monday_early], end=date(2001, 3, 18), trend_days=(91,))
        weekly = pack["trends"]["91"]["weekly"]
        assert len(weekly) == 13 and all(w["days_in_trend"] == 7 for w in weekly)
        assert (weekly[0]["week_end"], weekly[-1]["week_end"]) == ("2000-12-24", "2001-03-18")
        by_week = {w["week_end"]: w["collected"] for w in weekly}
        assert (by_week["2001-03-11"], by_week["2001-03-18"]) == (1, 1)


class TestSchema:
    def test_the_key_sets_are_frozen(self):
        # D052 §5: no build time or builder commit in the hashed body. Adding a key is a schema
        # change, made here on purpose and with SCHEMA_VERSION in mind.
        pack = build([article(labels=[label(social=1)])], trend_days=(90, 60))
        assert pack["schema_version"] == SCHEMA_VERSION == "1.3"
        # 1.1, 1.2 and 1.3 add keys and change no earlier one (D063, D065, D080): the 1.0 sets
        # below are frozen
        assert set(pack) - set(SCHEMA_1_1_KEYS) == {
            "schema_version", "window", "funnel", "esg_share", "dedup", "articles", "tallies",
            "label_duplicates", "positive_items", "trends", "provenance",
        }
        assert set(SCHEMA_1_1_KEYS) == {"story_groups"} <= set(pack)
        assert set(pack["story_groups"]) == {
            "threshold", "label_guard", "embedding_model", "embedding_text", "groups",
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
        assert set(pack["trends"]["60"]) - set(SCHEMA_1_1_TREND_KEYS) == {
            "start", "end", "days", "dedup", "tallies", "label_duplicates", "esg_share",
            "esg_share_by_brand", "below_min_n", "rank_movement", "prompt_versions",
        }
        assert set(SCHEMA_1_1_TREND_KEYS) == {"brand_items", "weekly"} <= set(pack["trends"]["60"])
        assert set(pack["trends"]["60"]["brand_items"]["Nike"][0]) == {
            "article_id", "date", "category", "sentiment", "in_window",
        }
        assert set(pack["trends"]["60"]["weekly"][0]) == {
            "week_end", "days_in_trend", "days_in_window", "collected", "judged", "labeled",
        }
        assert set(pack["esg_share"]) == {
            "judged_articles", "labeled_judged_articles", "share", "labeled_without_judgment",
            "labeled_judged_not_sportswear", "numerator_tuples_by_sentiment",
        }
        assert set(pack["articles"][0]) - set(SCHEMA_1_2_ARTICLE_KEYS) == {
            "id", "title", "source", "url", "published_at", "brands",
        }
        assert set(SCHEMA_1_2_ARTICLE_KEYS) == {"description", "lede"} <= set(pack["articles"][0])
        assert set(pack["funnel"]) - set(SCHEMA_1_3_FUNNEL_KEYS) == {
            "collected", "by_status", "skipped", "null_published_at_outside_every_window", "note",
        }
        assert set(SCHEMA_1_3_FUNNEL_KEYS) == {"skips_outside_judged"} <= set(pack["funnel"])
        assert set(pack["funnel"]["skips_outside_judged"]) == set(SKIPS_OUTSIDE_JUDGED_CLASSES)


class TestArticleText:
    """Schema 1.2's description and lede (#360, D065): bounded third-party text per article."""

    def _article(self, description=None, full_content=None):
        return replace(article(labels=[label(social=1)]), description=description, full_content=full_content)

    def _item(self, **fields):
        return build([self._article(**fields)])["articles"][0]

    def test_absent_text_is_none(self):
        item = self._item()
        assert item["description"] is None and item["lede"] is None
        assert self._item(description="  \n ", full_content="\n\n")["lede"] is None

    def test_the_lede_keeps_whole_paragraphs_that_fit(self):
        first, second = "A" * 500 + ".", "B" * 500 + "."
        third = "C" * 400 + "."
        item = self._item(full_content=f"{first}\n\n{second}\n\n{third}")
        assert item["lede"] == f"{first}\n\n{second}"
        assert len(item["lede"]) <= LEDE_MAX_CHARS < len(f"{first}\n\n{second}\n\n{third}")

    def test_the_lede_leaves_out_a_cookie_notice(self):
        notice = "We use cookies to improve your experience. Accept all cookies."
        item = self._item(full_content=f"{notice}\n\nNike cut 500 jobs.")
        assert item["lede"] == "Nike cut 500 jobs."

    def test_a_long_first_paragraph_is_cut_at_a_sentence(self):
        sentences = [f"Sentence {i} " + "x" * 90 + "." for i in range(20)]
        item = self._item(full_content=" ".join(sentences))
        assert item["lede"] == " ".join(sentences[: len(item["lede"].split(". "))])
        assert item["lede"].endswith(".") and len(item["lede"]) <= LEDE_MAX_CHARS
        assert len(item["lede"]) + 1 + len(sentences[0]) > LEDE_MAX_CHARS

    def test_a_long_first_sentence_is_cut_at_a_word_with_an_ellipsis(self):
        item = self._item(full_content="word " * 400)
        assert item["lede"].endswith("word…") and len(item["lede"]) <= LEDE_MAX_CHARS

    def test_whitespace_inside_a_paragraph_is_collapsed(self):
        assert self._item(full_content="Nike  cut\n500\tjobs.")["lede"] == "Nike cut 500 jobs."

    def test_the_description_has_its_own_cap(self):
        item = self._item(description="Nike said. " * 100)
        assert item["description"].startswith("Nike said.") and len(item["description"]) <= DESCRIPTION_MAX_CHARS
        assert DESCRIPTION_MAX_CHARS < LEDE_MAX_CHARS

    def test_mojibake_is_repaired_as_in_the_title(self):
        assert self._item(description="Nike\u00e2\u0080\u0099s plan")["description"] == "Nike\u2019s plan"

    def test_paragraphs_joined_to_exactly_the_cap_are_kept_and_one_over_is_not(self):
        first = "A" * 600
        assert capped_text(first + "\n\n" + "B" * (LEDE_MAX_CHARS - 602), LEDE_MAX_CHARS) == first + "\n\n" + "B" * (LEDE_MAX_CHARS - 602)
        assert capped_text(first + "\n\n" + "B" * (LEDE_MAX_CHARS - 601), LEDE_MAX_CHARS) == first

    def test_sentences_ending_exactly_at_the_cap_are_kept_and_one_over_is_not(self):
        one, two = "One two.", "Three four."  # 8 + 1 + 11 = 20 characters
        assert capped_text(f"{one} {two} Five.", 20) == f"{one} {two}"
        assert capped_text(f"{one} {two} Five.", 19) == one

    @pytest.mark.parametrize("text,expected", [
        ('He said "go now." Then she left. ' + "x" * 30, 'He said "go now." Then she left.'),
        ("It grew (by 5%.) Then it fell. " + "x" * 30, "It grew (by 5%.) Then it fell."),
        ("“Quoted.” Next one. " + "x" * 30, "“Quoted.” Next one."),
    ])
    def test_a_cut_sentence_keeps_its_closing_quote_or_bracket(self, text, expected):
        assert capped_text(text, len(expected) + 5) == expected

    def test_the_last_sentence_that_fits_may_end_in_a_closing_quote(self):
        # Without the closer in the sentence end, '."' before a space is no cut point and only "One." fits
        assert capped_text('One. He said "go." Three is long enough to exceed the cap here', 20) == 'One. He said "go."'

    @pytest.mark.parametrize("cap", [1, 5, 40])
    def test_never_longer_than_the_cap(self, cap):
        for text in ("abc def ghi jkl", "x" * 100, "One. Two. Three.", "a\n\nb\n\nc"):
            out = capped_text(text, cap)
            assert out is None or len(out) <= cap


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

    def test_a_trend_window_shorter_than_the_window_is_refused(self):
        import build_digest_pack

        with pytest.raises(SystemExit):
            build_digest_pack.parse_args(["--end", "2001-03-14", "--trend-days", "91,7"], now=self.NOW)
        with pytest.raises(SystemExit):  # one day short of the 14-day window
            build_digest_pack.parse_args(["--end", "2001-03-14", "--trend-days", "13"], now=self.NOW)
        args = build_digest_pack.parse_args(["--end", "2001-03-14", "--trend-days", "14"], now=self.NOW)
        assert args.trend_days == (14,)
        assert build_digest_pack.parse_args([], now=self.NOW).trend_days == (91,)

    def test_the_summary_lists_each_story_group_for_the_owner(self):
        import build_digest_pack

        newer = article(day=8, title="V-a Adidas verdict", labels=[guarded("Adidas", social=-1)])
        older = article(day=6, title="V-b Adidas ruling", labels=[guarded("Adidas", governance=-1)])
        pack = build([older, newer], embed=vector_embed({"a": unit(1.0), "b": unit(0.78)}))
        text = build_digest_pack.summary(pack)
        assert "Story groups (similarity >= 0.7, no label guard): 1" in text
        assert "  V-a Adidas verdict\n    0.7800  V-b Adidas ruling" in text

    def test_the_summary_shows_the_skips_outside_judged_and_the_funnels_refusal(self):
        # At the go/no-go, before the draft step, which refuses the same pack before any call (#420)
        import build_digest_pack

        labeled = article(labels=[label(social=1)])
        readable = build([labeled, article("skipped", reason=SKIP_INSUFFICIENT_CONTENT)], [judged(labeled)])
        text = build_digest_pack.summary(readable)
        assert "  skipped with no sportswear judgment row (by class): insufficient_content 1, no_brands_mentioned 0," in text
        assert "REFUSED" not in text
        refused = build([labeled, article("skipped", reason=SKIP_NO_ESG_CONTENT)], [judged(labeled)])
        text = build_digest_pack.summary(refused)
        assert "no_verdict 1" in text
        assert "REFUSED: the funnel chart, methods footer and OG card cannot use this pack:" in text
        assert "holds 1 no_verdict:" in text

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
