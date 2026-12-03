"""Tests for the digest data pack (#311, D052).

The unit tier builds packs from plain records with an injected embedder, so nothing downloads
the sentence-transformer. The database tier (RUN_DB_TESTS=1) writes fixture rows in a window
in 2001, which no other test uses, and reads them back through ``load_pack_inputs``.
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


def story_embed(texts: list[str]) -> np.ndarray:
    """Like ``one_hot_embed``, keyed on a ``STORY-<x>`` marker when the text has one, so two rows
    with different titles (the database's title index is unique) can still be one story."""
    return one_hot_embed([m.group(0) if (m := re.search(r"STORY-\w+", t)) else t for t in texts])


def one_hot_embed(texts: list[str]) -> np.ndarray:
    """Identical texts embed identically; distinct texts are orthogonal."""
    vocab = {t: i for i, t in enumerate(sorted(set(texts)))}
    out = np.zeros((len(texts), len(vocab)))
    for row, text in enumerate(texts):
        out[row, vocab[text]] = 1.0
    return out


def label(brand="Nike", prompt_version="v1.14.0", evidence=(), **cats) -> LabelRecord:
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
    return LabelRecord(brand=brand, prompt_version=prompt_version, evidence=tuple(evidence), **fields)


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


def judged(a: ArticleRecord, brand="Nike", content_type="business") -> JudgmentRecord:
    return JudgmentRecord(a.id, brand, content_type, "v1.14.0")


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


class TestBrandsFromLabeledArticlesOnly:
    def test_a_stale_label_on_a_non_labeled_row_is_not_counted(self):
        # The query layer attaches labels to labeled articles only; build_pack must not count a
        # label on another status even if one reaches it.
        stale = article("unlabelable", labels=[label("On Running", social=-1)])
        pack = build([stale, article("labeled", labels=[label("Nike", social=1)])])
        assert set(pack["tallies"]["brands"]) == {"Nike"}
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
        judged_skip = article("skipped", reason=SKIP_NO_ESG_CATEGORIES)
        not_sportswear = article("skipped", reason=SKIP_NO_ESG_CATEGORIES)
        stale = article("false_positive")
        judgments = [
            judged(labeled), judged(judged_skip, content_type="product"),
            judged(not_sportswear, content_type="other_entity"),
            judged(stale, content_type="business"),  # left behind by a hand move
        ]
        share = build([labeled, unjudged_labeled, judged_skip, not_sportswear, stale], judgments)[
            "esg_share"
        ]
        assert share["judged_articles"] == 2
        assert share["labeled_judged_articles"] == 1
        assert share["share"] == 0.5
        assert share["labeled_without_judgment"] == 1
        assert share["numerator_tuples_by_sentiment"]["n"] == 2
        assert share["numerator_tuples_by_sentiment"]["positive"] == 1
        assert share["numerator_tuples_by_sentiment"]["negative"] == 1

    def test_share_is_null_not_zero_when_nothing_was_judged(self):
        share = build([article("labeled", labels=[label(social=1)])])["esg_share"]
        assert share["judged_articles"] == 0 and share["share"] is None

    def test_sportswear_types_come_from_content_type_rules(self):
        assert SPORTSWEAR_CONTENT_TYPES == {"business", "product", "financial"}

    def test_per_brand_shares_only_at_min_n_and_the_rest_named_with_n(self):
        nike = [article("labeled", day=d, labels=[label("Nike", social=1)]) for d in (2, 3)]
        nike.append(article("skipped", day=4, reason=SKIP_NO_ESG_CATEGORIES))
        puma = article("skipped", day=5, reason=SKIP_NO_ESG_CATEGORIES)
        judgments = [judged(a, "nike") for a in nike] + [judged(puma, "Puma", "financial")]
        trend = build(nike + [puma], judgments, min_n=3)["trends"]["30"]
        assert trend["esg_share_by_brand"] == {
            "Nike": {"judged_articles": 3, "labeled_judged_articles": 2, "share": 0.666667}
        }
        assert trend["below_min_n"] == {"Puma": 1}


class TestTrendsAndSchema:
    def test_trend_tables_are_keyed_by_brand_then_category(self):
        pack = build([article(labels=[label("Nike", social=1, governance=-1)])], trend_days=(90, 60))
        assert pack["schema_version"] == SCHEMA_VERSION
        assert set(pack["trends"]) == {"90", "60"}
        nike = pack["trends"]["60"]["tallies"]["brands"]["Nike"]
        assert nike["articles"] == 1
        assert set(nike["categories"]) == {"social", "governance"}

    def test_a_window_spanning_two_prompt_versions_is_flagged(self):
        pack = build([
            article(labels=[label(social=1, prompt_version="v1.13.0")]),
            article(labels=[label(social=1, prompt_version="v1.14.0")]),
        ])
        assert pack["provenance"]["prompt_versions"] == {
            "versions": ["v1.13.0", "v1.14.0"], "spans_promotion": True,
        }
        assert pack["trends"]["30"]["prompt_versions"]["spans_promotion"] is True

    def test_one_prompt_version_is_not_flagged(self):
        pack = build([article(labels=[label(social=1)]), article(labels=[label(social=0)])])
        assert pack["provenance"]["prompt_versions"]["spans_promotion"] is False


class TestRankMovement:
    def _snap(self, day, ranks):
        return SnapshotRecord(str(uuid.uuid4()), date(2001, 3, day),
                              datetime(2001, 3, day, tzinfo=timezone.utc), 0.56, True, ranks)

    def test_ends_at_the_window_end_or_the_nearest_earlier_and_missing_brands_are_null(self):
        snaps = [self._snap(2, {"Nike": 1, "Puma": 2}), self._snap(10, {"Nike": 3}),
                 self._snap(12, {"Nike": 2, "Adidas": 1}), self._snap(20, {"Nike": 9})]
        moved = rank_movement(snaps, date(2001, 3, 1), date(2001, 3, 14))
        assert moved["from_snapshot"]["period_end"] == "2001-03-02"
        assert moved["to_snapshot"]["period_end"] == "2001-03-12"
        assert moved["brands"] == {
            "Adidas": {"from": None, "to": 1},
            "Nike": {"from": 1, "to": 2},
            "Puma": {"from": 2, "to": None},
        }

    def test_no_snapshot_in_the_window_is_null(self):
        assert rank_movement([self._snap(20, {"Nike": 1})], date(2001, 3, 1), date(2001, 3, 14)) is None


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


class TestDeterminism:
    def _articles(self):
        return [
            article(day=d, title=f"story {d % 3}",
                    labels=[label("Nike", social=1, evidence=[EvidenceRecord("social", f"e{d}", 0.5, None)])])
            for d in range(1, 15)
        ] + [article("skipped", day=3, reason=SKIP_NO_ESG_CATEGORIES)]

    def test_same_inputs_give_the_same_bytes_whatever_the_input_order(self):
        articles = self._articles()
        judgments = [judged(a) for a in articles]
        first = render_pack(build(articles, judgments))
        shuffled = articles[:]
        random.Random(7).shuffle(shuffled)
        assert render_pack(build(shuffled, list(reversed(judgments)))) == first
        assert json.loads(first)["content_sha256"] == content_hash(json.loads(first))

    def test_a_changed_value_changes_the_hash(self):
        articles = self._articles()
        before = json.loads(render_pack(build(articles)))["content_sha256"]
        # the newest article is kept by dedup, so its URL is in the pack
        changed = articles[:13] + [replace(articles[13], url="https://example.com/changed")] + articles[14:]
        assert json.loads(render_pack(build(changed)))["content_sha256"] != before

    def test_hash_covers_the_canonical_form(self):
        rendered = json.loads(render_pack(build(self._articles())))
        tampered = {**rendered, "window": {**rendered["window"], "days": 99}}
        assert content_hash(tampered) != rendered["content_sha256"]


class TestCli:
    def test_end_defaults_to_yesterday_and_days_sets_the_start(self):
        import build_digest_pack

        args = build_digest_pack.parse_args([])
        assert args.end == datetime.now(timezone.utc).date() - timedelta(days=1)
        assert (args.end - args.start).days == 13

    def test_start_after_end_is_refused(self):
        import build_digest_pack

        with pytest.raises(SystemExit):
            build_digest_pack.parse_args(["--start", "2001-03-10", "--end", "2001-03-01"])

    def test_default_output_is_a_draft_not_the_published_directory(self):
        import build_digest_pack

        assert build_digest_pack.DRAFTS_DIR != build_digest_pack.PUBLISHED_DIR
        assert build_digest_pack.DRAFTS_DIR.parent == build_digest_pack.PUBLISHED_DIR

    def test_an_existing_output_is_not_overwritten(self, tmp_path, capsys):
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
        def row(status, day, title=None, reason=None, content=None):
            return models.Article(full_content=content,
                article_id=f"test-{uuid.uuid4()}", url=f"https://example.com/{uuid.uuid4()}",
                title=title or f"t {uuid.uuid4()}", labeling_status=status, labeling_error=reason,
                published_at=datetime(2001, 3, day, 9), brands_mentioned=["Nike"],
            )

        def brand_label(a, brand, prompt_version, **cats):
            fields = {}
            for category, sentiment in cats.items():
                fields[category] = True
                fields[{"social": "social_sentiment", "governance": "governance_sentiment",
                        "environmental": "environmental_sentiment"}[category]] = sentiment
            return models.BrandLabel(article_id=a.id, brand=brand, labeled_by="claude",
                                     prompt_version=prompt_version, **fields)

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
            snapshot = models.ScorecardSnapshot(period_days=14, period_start=date(2001, 2, 27),
                                                period_end=date(2001, 3, 13))
            snapshot.brand_scores = [models.ScorecardBrandScore(brand="Nike", rank_position=1)]
            session.add(snapshot)
            session.flush()
            created["articles"].extend(a.id for a in articles)
            created["runs"].append(run.id)
            created["snapshots"].append(snapshot.id)
            return {name: str(a.id) for name, a in (
                ("labeled", labeled), ("duplicate", duplicate), ("twice", twice))}

    def _build(self, db):
        params = PackParams(start=START, end=END, trend_days=(14,))
        with db.get_session() as session:
            inputs = load_pack_inputs(session, params)
        return build_pack(inputs, params, embed=story_embed, embedding_model="one-hot")

    def test_funnel_denominators_dedup_duplicates_and_prompt_flag(self, database):
        db, created = database
        ids = self._seed(db, created)
        pack = self._build(db)

        mine = set(ids.values())
        assert pack["funnel"]["by_status"] == {
            "labeled": 3, "unlabelable": 1, "skipped": 2, "false_positive": 1,
        }
        assert pack["funnel"]["skipped"] == {"judged": 1, "unjudged": 1, "unattributed": 0}
        # AC3: the stale On Running label on the unlabelable row is not counted
        assert set(pack["tallies"]["brands"]) == {"Nike"}
        # AC5: two label rows for one brand collapse to one tuple, and are reported
        assert pack["label_duplicates"]["collapsed"] == [
            {"article_id": ids["twice"], "brand": "Nike", "label_rows": 2}
        ]
        assert pack["tallies"]["categories"]["governance"]["n"] == 1
        # dedup: the older duplicate story is removed
        assert pack["dedup"]["removed_pairs"] == [
            {"kept_id": ids["duplicate"], "removed_id": ids["labeled"], "similarity": 1.0}
        ]
        assert {a["id"] for a in pack["articles"]} == {ids["duplicate"], ids["twice"]} <= mine
        # denominator: judged sportswear among labeled/skipped (not the other_entity negative)
        assert pack["esg_share"]["judged_articles"] == 3
        assert pack["esg_share"]["labeled_judged_articles"] == 2
        assert pack["esg_share"]["labeled_without_judgment"] == 1
        assert pack["provenance"]["prompt_versions"] == {
            "versions": ["v1.13.0", "v1.14.0"], "spans_promotion": True,
        }
        moved = pack["trends"]["14"]["rank_movement"]
        assert moved["to_snapshot"]["period_end"] == "2001-03-13"
        assert moved["brands"] == {"Nike": {"from": 1, "to": 1}}

    def test_same_database_and_arguments_give_the_same_bytes(self, database):
        db, created = database
        self._seed(db, created)
        assert render_pack(self._build(db)) == render_pack(self._build(db))
