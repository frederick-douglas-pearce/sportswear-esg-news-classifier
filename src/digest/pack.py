"""Build the digest data pack: one JSON file per issue, holding every number the post states (#311, D052).

The prompt that drafts an issue (#312) receives numbers and never computes them, and the claim
check reads this file. Two layers:

- ``load_pack_inputs`` queries the database and returns plain records (``PackInputs``);
- ``build_pack`` is a pure function of those records and the arguments, so the same database
  state, arguments and environment give the same dict, and ``render_pack`` the same bytes and
  hash. The environment is the embedding model and library versions, ``DEDUP_*`` and
  ``NOVELTY_EMBEDDING_MODEL``: dedup compares float similarities with the threshold, so a pair
  near it can flip across machines; each ``dedup`` section records the pairs it removed. Within
  one build every article is embedded once (``embed_once``), and the labeled articles are
  deduplicated once, over the longest trend table: the window and every trend table read their
  kept sets off that one pass (``_restrict``).

Schema 1.1 (#358, D063) adds ``story_groups`` (the window's articles on one story, by similarity
alone) and, in each trend table, ``brand_items`` (each window brand's deduplicated items, the
window's marked) and ``weekly`` (collected, judged and ESG articles per week ending Sunday, after
near-duplicate removal).

Schema 1.2 (#360, D065) adds each window article's feed ``description`` and ``lede`` (the opening of
its scraped text without a cookie notice), each capped (``DESCRIPTION_MAX_CHARS``,
``LEDE_MAX_CHARS``) and ``None`` when absent, so the digest prompt can say what a story is about.

Schema 1.3 (#420, D080) adds ``funnel.skips_outside_judged``: the window's ``skipped`` articles with
no sportswear ``brand_judgments`` row (outside ``esg_share.judged_articles``), counted by reason
class (``SKIPS_OUTSIDE_JUDGED_CLASSES``), every class present. A class is assigned from who judged
the skip (``derive_label_source``) first, then, for an unjudged skip, from its stored reason, so
every such skip is in exactly one class. The funnel caption's remainder sentence describes two of
them, and ``charts.funnel_values`` refuses a pack holding any other. No prompt view sends it.

Counting unit (D052): categories and sentiments come from the ``brand_labels`` columns of
``labeled`` articles only. Every tally counts distinct ``(article, brand, category)`` tuples,
brands matched by ``normalize_brand`` and shown under their ``BRANDS`` name. An article has no
single sentiment. Duplicate label rows for one brand (#201) are collapsed and reported; a tuple
whose collapsed rows disagree is counted ``conflicting``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import numpy as np

from src.data_collection.brand_match import without_consent_notice
from src.data_collection.config import BRANDS
from src.data_collection.models import (
    SKIP_INCOMPLETE_JUDGMENT,
    SKIP_INSUFFICIENT_CONTENT,
    SKIP_NO_BRANDS,
    SKIP_NO_ESG_CONTENT,
    SKIP_NO_SPORTSWEAR_BRAND,
    UNJUDGED_SKIP_REASONS,
)
from src.data_collection.provenance import (
    HUMAN,
    LLM,
    PRE_CLASSIFIER,
    UNATTRIBUTED,
    UNJUDGED,
    derive_label_source,
    human_verified_ids,
)
from src.data_collection.text_normalize import normalize_text
from src.labeling.models import CONTENT_TYPE_RULES, normalize_brand
from src.scorecard.dedup import EMBEDDING_TEXT_RULE, deduplicate_articles, embedding_text

# A pack whose schema differs from the reader's must be refused or handled knowingly (#312).
# 1.1 added the keys below and changed no 1.0 field (#358, D063); 1.2 added two fields to each
# window article and changed no earlier field (#360, D065); 1.3 added one funnel section and changed
# no earlier field (#420, D080).
SCHEMA_VERSION = "1.3"
SCHEMA_1_1_KEYS = ("story_groups",)  # top level
SCHEMA_1_1_TREND_KEYS = ("brand_items", "weekly")  # in each trends[<days>] table
SCHEMA_1_2_ARTICLE_KEYS = ("description", "lede")  # in each articles[] entry
SCHEMA_1_3_FUNNEL_KEYS = ("skips_outside_judged",)  # in funnel

# funnel.skips_outside_judged's classes (#420, D080). A published pack's class names are read by the
# committed-post checks for good, so never rename one; a later schema adds classes, it does not
# change these. Judged skips with no sportswear row, by who judged them:
SKIP_CLASS_HUMAN_RULED = "human_ruled"  # a human ruling (derive_label_source -> HUMAN)
SKIP_CLASS_LLM_JUDGED_WITHOUT_ROW = "llm_judged_without_row"  # LLM-judged before D038, or no sportswear row
SKIP_CLASS_UNATTRIBUTED = "unattributed"  # a stored reason no writer is known for
# Unjudged skips, by stored reason
SKIP_CLASS_INSUFFICIENT_CONTENT = "insufficient_content"
SKIP_CLASS_NO_BRANDS_MENTIONED = "no_brands_mentioned"
SKIP_CLASS_NO_VERDICT = "no_verdict"
SKIP_CLASS_BRAND_UNJUDGED = "brand_unjudged"
UNJUDGED_SKIP_CLASSES = {
    SKIP_INSUFFICIENT_CONTENT: SKIP_CLASS_INSUFFICIENT_CONTENT,
    SKIP_NO_BRANDS: SKIP_CLASS_NO_BRANDS_MENTIONED,
    SKIP_NO_ESG_CONTENT: SKIP_CLASS_NO_VERDICT,
    SKIP_NO_SPORTSWEAR_BRAND: SKIP_CLASS_NO_VERDICT,
    SKIP_INCOMPLETE_JUDGMENT: SKIP_CLASS_BRAND_UNJUDGED,
}
# A new unjudged reason must be given a class here, never fall into another one
if set(UNJUDGED_SKIP_CLASSES) != set(UNJUDGED_SKIP_REASONS):
    raise ImportError("src.digest.pack.UNJUDGED_SKIP_CLASSES does not cover UNJUDGED_SKIP_REASONS exactly")
SKIPS_OUTSIDE_JUDGED_CLASSES = (
    SKIP_CLASS_INSUFFICIENT_CONTENT,
    SKIP_CLASS_NO_BRANDS_MENTIONED,
    SKIP_CLASS_NO_VERDICT,
    SKIP_CLASS_BRAND_UNJUDGED,
    SKIP_CLASS_HUMAN_RULED,
    SKIP_CLASS_LLM_JUDGED_WITHOUT_ROW,
    SKIP_CLASS_UNATTRIBUTED,
)

# The most third-party text a 1.2 pack holds per article beyond its title and excerpts (D065): the
# feed description and the scraped text's opening, each cut at a paragraph, sentence or word
# boundary at or under its cap
DESCRIPTION_MAX_CHARS = 600
LEDE_MAX_CHARS = 1200

DEFAULT_WINDOW_DAYS = 14  # the scorecard's default period (decision 3)
DEFAULT_TREND_DAYS = (91,)  # 13 weeks ending Sunday (D062, D063; D054 had 90)
DEFAULT_MIN_N = 5  # judged articles for a per-brand share; the digest also gates trend rows on it (D054)
DEFAULT_TOP_EVIDENCE = 3


def window_start(end: date, days: int) -> date:
    """The first day of a ``days``-long window ending ``end`` inclusive: the one window arithmetic
    the pack script and the predecessor check share (#313)."""
    return end - timedelta(days=days - 1)
SNAPSHOT_PERIOD_DAYS = 14  # scorecard snapshots read for rank movement
FLOAT_DIGITS = 6
SIMILARITY_DIGITS = 4
# Story groups: similarity alone, no label guard. Chosen for precision on the validation pairs a
# story group can see (both labeled, different label sets); the measurement and its script are on
# issue #358 (D063 §3).
STORY_GROUP_THRESHOLD = 0.70

# (category, BrandLabel flag attribute, BrandLabel sentiment attribute)
CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("environmental", "environmental", "environmental_sentiment"),
    ("social", "social", "social_sentiment"),
    ("governance", "governance", "governance_sentiment"),
    ("digital_transformation", "digital_transformation", "digital_sentiment"),
)
SENTIMENT_BUCKETS = {1: "positive", 0: "neutral", -1: "negative"}
CONFLICTING = "conflicting"
BUCKETS = ("positive", "neutral", "negative", CONFLICTING)

# Content types whose brand is judged sportswear; the ESG share's denominator (D052 §2)
SPORTSWEAR_CONTENT_TYPES = frozenset(
    content_type.value for content_type, (sportswear, _) in CONTENT_TYPE_RULES.items() if sportswear
)
# derive_label_source's sources for a skip that followed a sportswear judgment
JUDGED_SKIP_SOURCES = frozenset({HUMAN, LLM, PRE_CLASSIFIER})
# brand_labels.labeled_by of a label the labeling pipeline wrote (src/labeling/database.py
# save_brand_labels' default); any other writer is a person, and its row is not a prompt version
LLM_LABEL_WRITER_PREFIX = "claude"

_CANONICAL_BRANDS = {normalize_brand(brand): brand for brand in BRANDS}


def canonical_brand(name: str) -> str:
    """The ``BRANDS`` spelling of a brand name, or the name stripped when it is not listed."""
    return _CANONICAL_BRANDS.get(normalize_brand(name), name.strip())


# ---------------------------------------------------------------------------------------------
# Records


@dataclass(frozen=True)
class EvidenceRecord:
    category: str
    excerpt: str
    rerank_score: float | None
    relevance_score: float | None


@dataclass(frozen=True)
class LabelRecord:
    brand: str
    environmental: bool
    social: bool
    governance: bool
    digital_transformation: bool
    environmental_sentiment: int | None
    social_sentiment: int | None
    governance_sentiment: int | None
    digital_sentiment: int | None
    prompt_version: str | None
    evidence: tuple[EvidenceRecord, ...] = ()
    labeled_by: str = "claude-sonnet"

    @property
    def llm_written(self) -> bool:
        return self.labeled_by.startswith(LLM_LABEL_WRITER_PREFIX)


@dataclass(frozen=True)
class ArticleRecord:
    """An article, with ``brand_labels`` only when it is ``labeled`` (#311 AC3)."""

    id: str
    title: str
    description: str | None
    full_content: str | None
    source_name: str | None
    url: str
    published_at: datetime  # UTC-aware
    labeling_status: str
    labeling_error: str | None
    brand_labels: tuple[LabelRecord, ...] = ()


@dataclass(frozen=True)
class JudgmentRecord:
    article_id: str
    brand: str
    content_type: str
    prompt_version: str


@dataclass(frozen=True)
class SnapshotRecord:
    id: str
    period_days: int
    period_end: date
    created_at: datetime
    similarity_threshold: float
    require_label_match: bool
    ranks: dict[str, int]  # brand as stored -> rank_position


@dataclass(frozen=True)
class PackInputs:
    articles: tuple[ArticleRecord, ...]
    judgments: tuple[JudgmentRecord, ...]
    snapshots: tuple[SnapshotRecord, ...]
    null_published_at: int
    row_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class PackParams:
    start: date
    end: date  # inclusive
    trend_days: tuple[int, ...] = DEFAULT_TREND_DAYS
    min_n: int = DEFAULT_MIN_N
    top_evidence: int = DEFAULT_TOP_EVIDENCE
    similarity_threshold: float = 0.56
    require_label_match: bool = True

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")
        if not self.trend_days or any(d < 1 for d in self.trend_days):
            raise ValueError(f"trend_days must be positive: {self.trend_days}")
        if self.min_n < 1 or self.top_evidence < 1:
            raise ValueError("min_n and top_evidence must be at least 1")
        if any(d < self.window_days for d in self.trend_days):
            # a trend table must contain the window, or its brand items cannot mark the window's
            raise ValueError(
                f"trend_days {self.trend_days} must each be at least the window's {self.window_days} days"
            )

    @property
    def window_days(self) -> int:
        return (self.end - self.start).days + 1

    def trend_start(self, days: int) -> date:
        return self.end - timedelta(days=days - 1)

    @property
    def load_start(self) -> date:
        """Earliest date any section reads."""
        return min(self.start, *(self.trend_start(d) for d in self.trend_days))


def day_start_utc(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------------------------
# Tuples: the counting unit


@dataclass
class _Tuple:
    """One (article, brand, category), with the sentiment of every label row collapsed into it."""

    sentiments: list[int] = field(default_factory=list)
    excerpts: list[EvidenceRecord] = field(default_factory=list)

    @property
    def bucket(self) -> str:
        distinct = set(self.sentiments)
        return SENTIMENT_BUCKETS[distinct.pop()] if len(distinct) == 1 else CONFLICTING


def article_tuples(article: ArticleRecord) -> dict[tuple[str, str], _Tuple]:
    """``(brand, category) -> _Tuple`` for a labeled article, from the label columns (D052 §1)."""
    tuples: dict[tuple[str, str], _Tuple] = {}
    for label in article.brand_labels:
        brand = canonical_brand(label.brand)
        for category, flag, sentiment_attr in CATEGORIES:
            sentiment = getattr(label, sentiment_attr)
            if not getattr(label, flag) or sentiment is None:
                continue
            entry = tuples.setdefault((brand, category), _Tuple())
            entry.sentiments.append(int(sentiment))
            entry.excerpts.extend(ev for ev in label.evidence if ev.category == category)
    return tuples


def _empty_counts() -> dict[str, int]:
    return {"n": 0, **{bucket: 0 for bucket in BUCKETS}}


def _add(counts: dict[str, int], bucket: str) -> None:
    counts["n"] += 1
    counts[bucket] += 1


def tally(articles: Iterable[ArticleRecord]) -> dict[str, Any]:
    """Distinct-tuple counts by brand then category, by category, and by brand."""
    by_brand: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(_empty_counts))
    by_category: dict[str, dict[str, int]] = defaultdict(_empty_counts)
    brand_articles: dict[str, set[str]] = defaultdict(set)
    for article in articles:
        for (brand, category), entry in article_tuples(article).items():
            _add(by_brand[brand][category], entry.bucket)
            _add(by_category[category], entry.bucket)
            brand_articles[brand].add(article.id)
    return {
        "brands": {
            brand: {"articles": len(brand_articles[brand]), "categories": dict(categories)}
            for brand, categories in by_brand.items()
        },
        "categories": dict(by_category),
    }


def label_duplicates(articles: Iterable[ArticleRecord]) -> dict[str, Any]:
    """Every (article, brand) with more than one ``brand_labels`` row, and disagreeing tuples (#201)."""
    collapsed = []
    conflicts = []
    for article in articles:
        rows: dict[str, int] = defaultdict(int)
        for label in article.brand_labels:
            rows[canonical_brand(label.brand)] += 1
        for brand, count in rows.items():
            if count > 1:
                collapsed.append({"article_id": article.id, "brand": brand, "label_rows": count})
        for (brand, category), entry in article_tuples(article).items():
            if entry.bucket == CONFLICTING:
                conflicts.append({
                    "article_id": article.id,
                    "brand": brand,
                    "category": category,
                    "sentiments": sorted(set(entry.sentiments)),
                })
    collapsed.sort(key=lambda r: (r["article_id"], r["brand"]))
    conflicts.sort(key=lambda r: (r["article_id"], r["brand"], r["category"]))
    return {
        "collapsed": collapsed,
        "label_rows_collapsed": sum(r["label_rows"] - 1 for r in collapsed),
        "conflicts": conflicts,
    }


# ---------------------------------------------------------------------------------------------
# Sections


def in_range(article: ArticleRecord, start: date, end: date) -> bool:
    return day_start_utc(start) <= article.published_at < day_start_utc(end + timedelta(days=1))


def sportswear_judged_ids(judgments: Iterable[JudgmentRecord]) -> set[str]:
    """Articles with a sportswear ``brand_judgments`` row: the ESG share's judged rule (D052 §2),
    which the funnel's outside-judged skips are the complement of."""
    return {j.article_id for j in judgments if j.content_type in SPORTSWEAR_CONTENT_TYPES}


def _skip_class(source: str, labeling_error: str | None, article_id: str) -> str:
    """The ``skips_outside_judged`` class of a skip with no sportswear judgment row (#420)."""
    if source == HUMAN:
        return SKIP_CLASS_HUMAN_RULED
    if source in (LLM, PRE_CLASSIFIER):
        return SKIP_CLASS_LLM_JUDGED_WITHOUT_ROW
    if source == UNATTRIBUTED:
        return SKIP_CLASS_UNATTRIBUTED
    if source == UNJUDGED and labeling_error in UNJUDGED_SKIP_CLASSES:
        return UNJUDGED_SKIP_CLASSES[labeling_error]
    raise ValueError(f"No skips_outside_judged class for skip {article_id} ({source!r}, {labeling_error!r})")


def funnel(
    articles: Sequence[ArticleRecord], null_published_at: int, judged_ids: set[str]
) -> dict[str, Any]:
    """Collected articles by status; ``skipped`` split by who judged it (``derive_label_source``);
    the skips outside ``judged_ids`` (``sportswear_judged_ids``) by class (schema 1.3, #420)."""
    by_status: dict[str, int] = defaultdict(int)
    skipped = {"judged": 0, "unjudged": 0, "unattributed": 0}
    outside = dict.fromkeys(SKIPS_OUTSIDE_JUDGED_CLASSES, 0)
    verified = human_verified_ids((a.id, a.labeling_status) for a in articles)
    for article in articles:
        if article.labeling_status is None:
            raise ValueError(f"Article {article.id} has no labeling_status")
        by_status[article.labeling_status] += 1
        if article.labeling_status != "skipped":
            continue
        source = derive_label_source(
            "skipped",
            article.labeling_error,
            None,
            human_verified=article.id in verified,
            article_id=article.id,
        )
        if source in JUDGED_SKIP_SOURCES:
            skipped["judged"] += 1
        elif source == UNJUDGED:
            skipped["unjudged"] += 1
        elif source == UNATTRIBUTED:
            skipped["unattributed"] += 1
        else:
            raise ValueError(f"Unexpected label source {source!r} for skip {article.id}")
        if article.id not in judged_ids:
            outside[_skip_class(source, article.labeling_error, article.id)] += 1
    return {
        "collected": len(articles),
        "by_status": dict(by_status),
        "skipped": skipped,
        "skips_outside_judged": outside,
        "null_published_at_outside_every_window": null_published_at,
        "note": (
            "Collected = articles published in the window, every status. 'judged' skips are judged "
            "by their stored reason or a human ruling; the ESG share's denominator is judged by "
            "brand_judgments rows, a different measure, so the two need not match."
        ),
    }


def _share(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, FLOAT_DIGITS) if denominator else None


def esg_share(articles: Sequence[ArticleRecord], judgments: Sequence[JudgmentRecord]) -> dict[str, Any]:
    """Industry-wide ESG share over judged articles (D052 §2), before dedup."""
    judged = sportswear_judged_ids(judgments)
    any_judgment = {j.article_id for j in judgments}
    denominator = [
        a for a in articles if a.labeling_status in ("labeled", "skipped") and a.id in judged
    ]
    numerator = [a for a in denominator if a.labeling_status == "labeled"]
    sentiment = _empty_counts()
    for article in numerator:
        for entry in article_tuples(article).values():
            _add(sentiment, entry.bucket)
    return {
        "judged_articles": len(denominator),
        "labeled_judged_articles": len(numerator),
        "share": _share(len(numerator), len(denominator)),
        # labeled with no brand_judgments row: labeled before D038, or by a person
        "labeled_without_judgment": sum(
            1 for a in articles if a.labeling_status == "labeled" and a.id not in any_judgment
        ),
        # labeled, yet every judgment says not sportswear: a contradiction, normally 0
        "labeled_judged_not_sportswear": sum(
            1
            for a in articles
            if a.labeling_status == "labeled" and a.id in any_judgment and a.id not in judged
        ),
        "numerator_tuples_by_sentiment": sentiment,
    }


def esg_share_by_brand(
    articles: Sequence[ArticleRecord], judgments: Sequence[JudgmentRecord], min_n: int
) -> tuple[dict[str, Any], dict[str, int]]:
    """Per-brand shares where the brand's judged n reaches ``min_n``; the rest by name with n."""
    by_id = {a.id: a for a in articles}
    judged_by_brand: dict[str, set[str]] = defaultdict(set)
    for j in judgments:
        article = by_id.get(j.article_id)
        if (
            article is not None
            and j.content_type in SPORTSWEAR_CONTENT_TYPES
            and article.labeling_status in ("labeled", "skipped")
        ):
            judged_by_brand[canonical_brand(j.brand)].add(j.article_id)
    shares: dict[str, Any] = {}
    below: dict[str, int] = {}
    for brand, ids in judged_by_brand.items():
        if len(ids) < min_n:
            below[brand] = len(ids)
            continue
        labeled = [
            i for i in ids
            if by_id[i].labeling_status == "labeled"
            and any(b == brand for b, _ in article_tuples(by_id[i]))
        ]
        shares[brand] = {
            "judged_articles": len(ids),
            "labeled_judged_articles": len(labeled),
            "share": _share(len(labeled), len(ids)),
        }
    return shares, below


@dataclass(frozen=True)
class _DedupPass:
    """One run of the scorecard's dedup over the longest trend table's labeled articles."""

    ordered: tuple[ArticleRecord, ...]  # newest first, id breaking ties
    kept_ids: frozenset[str]
    pairs: tuple[tuple[str, str, float], ...]  # (kept id, removed id, similarity)


def _dedup_pass(
    labeled: Sequence[ArticleRecord],
    params: PackParams,
    embed: Callable[[list[str]], np.ndarray],
) -> _DedupPass:
    ordered = _newest_first(labeled)
    pairs: list[tuple[int, int, float]] = []
    kept, _ = deduplicate_articles(
        ordered,
        similarity_threshold=params.similarity_threshold,
        require_label_match=params.require_label_match,
        embed=embed,
        removed_pairs=pairs,
    )
    return _DedupPass(
        ordered=tuple(ordered),
        kept_ids=frozenset(a.id for a in kept),
        pairs=tuple((ordered[i].id, ordered[j].id, sim) for i, j, sim in pairs),
    )


def _restrict(
    dedup: _DedupPass,
    start: date,
    end: date,
    params: PackParams,
    embedding_model: str,
) -> tuple[list[ArticleRecord], dict[str, Any]]:
    """The dedup of the labeled articles in ``start``..``end``, read off the one pass (D063 §2).

    Every range ends at the pack's end and is at most the longest trend table, so its articles are
    a newest-first prefix of the pass's order. The greedy dedup decides an article only from the
    articles before it, so given the same similarities a separate pass over the prefix would keep
    the same articles and remove each one against the same kept twin, which precedes it in the
    newest-first order (no older), so is in the range too. One pass means no
    pair is compared twice, so the window, the trend tables and the weekly totals cannot disagree.
    """
    ordered = [a for a in dedup.ordered if in_range(a, start, end)]
    ids = {a.id for a in ordered}
    kept = [a for a in ordered if a.id in dedup.kept_ids]
    pairs = [p for p in dedup.pairs if p[1] in ids]
    return kept, {
        "before": len(ordered),
        "after": len(kept),
        "removed": len(ordered) - len(kept),
        "similarity_threshold": params.similarity_threshold,
        "require_label_match": params.require_label_match,
        "embedding_model": embedding_model,
        "removed_pairs": sorted(
            (
                {
                    "kept_id": kept_id,
                    "removed_id": removed_id,
                    "similarity": round(sim, SIMILARITY_DIGITS),
                }
                for kept_id, removed_id, sim in pairs
            ),
            key=lambda p: (p["kept_id"], p["removed_id"]),
        ),
    }


def _newest_first(articles: Iterable[ArticleRecord]) -> list[ArticleRecord]:
    """The order every dedup and grouping pass reads: newest first, id breaking ties. The window is
    the newest stretch of each trend window, so it is a prefix of the trend table's order."""
    return sorted(articles, key=lambda a: (-a.published_at.timestamp(), a.id))


def _kept(
    articles: Sequence[ArticleRecord],
    params: PackParams,
    embed: Callable[[list[str]], np.ndarray],
) -> list[ArticleRecord]:
    """The scorecard's dedup over ``articles``, newest first, without the removed-pair record."""
    kept, _ = deduplicate_articles(
        _newest_first(articles),
        similarity_threshold=params.similarity_threshold,
        require_label_match=params.require_label_match,
        embed=embed,
    )
    return list(kept)


def embed_once(
    articles: Iterable[ArticleRecord], embed: Callable[[list[str]], np.ndarray]
) -> Callable[[list[str]], np.ndarray]:
    """One ``embed`` call over every distinct article text, in id order, and a lookup in its place.

    One model call per build, and every pass (the labeled dedup, the weekly classes, the story
    groups) reads the same vector for the same text (D063 §2).
    """
    texts: list[str] = []
    seen: set[str] = set()
    for article in sorted(articles, key=lambda a: a.id):
        text = embedding_text(article)
        if text not in seen:
            seen.add(text)
            texts.append(text)
    vectors = dict(zip(texts, np.asarray(embed(texts)))) if texts else {}

    def lookup(batch: list[str]) -> np.ndarray:
        return np.stack([vectors[text] for text in batch])

    return lookup


def story_groups(
    articles: Sequence[ArticleRecord],
    embed: Callable[[list[str]], np.ndarray],
    embedding_model: str,
) -> dict[str, Any]:
    """Articles that cover one story, by similarity alone (no label guard; D063 §3).

    Anchor-based: newest first, each article not yet grouped takes every later ungrouped article at
    or above ``STORY_GROUP_THRESHOLD`` *to it*, so A~B and B~C never chain A to C. Only groups of
    two or more are listed. With the label guard on and the dedup threshold below this one, two
    kept articles at or above the dedup threshold always differ in labels, so the groups are pairs
    the guard kept apart; at a higher dedup threshold a group can also hold a pair the dedup never
    merged because it fell below that threshold.
    """
    ordered = _newest_first(articles)
    groups: list[tuple[ArticleRecord, dict[str, Any]]] = []
    if len(ordered) > 1:
        from sklearn.metrics.pairwise import cosine_similarity

        sim = cosine_similarity(embed([embedding_text(a) for a in ordered]))
        grouped: set[int] = set()
        for i, anchor in enumerate(ordered):
            if i in grouped:
                continue
            members = [
                j for j in range(i + 1, len(ordered))
                if j not in grouped and sim[i, j] >= STORY_GROUP_THRESHOLD
            ]
            if not members:
                continue
            grouped.update([i, *members])
            groups.append((anchor, {
                "anchor_id": anchor.id,
                "members": [
                    {"id": ordered[j].id, "similarity": round(float(sim[i, j]), SIMILARITY_DIGITS)}
                    for j in sorted(members, key=lambda j: (ordered[j].published_at, ordered[j].id))
                ],
            }))
    groups.sort(key=lambda g: (g[0].published_at, g[0].id))
    return {
        "threshold": STORY_GROUP_THRESHOLD,
        "label_guard": False,
        "embedding_model": embedding_model,
        "embedding_text": EMBEDDING_TEXT_RULE,
        "groups": [group for _, group in groups],
    }


def brand_items(
    trend_kept: Iterable[ArticleRecord], window_kept: Sequence[ArticleRecord]
) -> dict[str, list[dict[str, Any]]]:
    """Every deduplicated (article, brand, category) item in a trend table, for each brand with an
    item in the window, below ``min_n`` included; ``in_window`` marks the window's (D063 §4)."""
    window_ids = {a.id for a in window_kept}
    brands = {brand for a in window_kept for brand, _ in article_tuples(a)}
    items: dict[str, list[dict[str, Any]]] = {brand: [] for brand in sorted(brands)}
    for article in trend_kept:
        for (brand, category), entry in article_tuples(article).items():
            if brand in items:
                items[brand].append({
                    "article_id": article.id,
                    "date": article.published_at.date().isoformat(),
                    "category": category,
                    "sentiment": entry.bucket,
                    "in_window": article.id in window_ids,
                })
    for rows in items.values():
        rows.sort(key=lambda r: (r["date"], r["article_id"], r["category"]))
    return items


def week_end(day: date) -> date:
    """The Sunday that ends ``day``'s ISO week (D061)."""
    return day + timedelta(days=6 - day.weekday())


def _days_in(week: date, start: date, end: date) -> int:
    first = max(week - timedelta(days=6), start)
    last = min(week, end)
    return max((last - first).days + 1, 0)


def weekly(
    in_trend: Sequence[ArticleRecord],
    trend_kept: Sequence[ArticleRecord],
    judged_ids: set[str],
    params: PackParams,
    start: date,
    embed: Callable[[list[str]], np.ndarray],
) -> list[dict[str, Any]]:
    """Weekly totals across all brands, after near-duplicate removal, nested by construction (D063 §5).

    The trend window's collected articles are split into three disjoint classes, each deduplicated
    on its own: labeled (the trend table's kept set), judged skips (a sportswear judgment, not
    labeled) and the rest. Unlabeled articles have no labels, so they dedup on similarity alone.
    ``labeled`` counts kept labeled articles with a sportswear judgment (the membership rule of the
    ESG share's numerator, counted after dedup),
    ``judged`` adds kept judged skips and ``collected`` every kept article, so
    labeled <= judged <= collected in every week. Every calendar week is listed; a partial first or
    last week says so in ``days_in_trend``.
    """
    labeled_ids = {a.id for a in in_trend if a.labeling_status == "labeled"}
    skips = [a for a in in_trend if a.labeling_status == "skipped" and a.id in judged_ids]
    skip_ids = {a.id for a in skips}
    rest = [a for a in in_trend if a.id not in labeled_ids and a.id not in skip_ids]
    kept_skips = _kept(skips, params, embed)
    kept_rest = _kept(rest, params, embed)

    weeks: dict[date, dict[str, Any]] = {}
    week = week_end(start)
    while week <= week_end(params.end):
        weeks[week] = {
            "week_end": week.isoformat(),
            "days_in_trend": _days_in(week, start, params.end),
            "days_in_window": _days_in(week, params.start, params.end),
            "collected": 0,
            "judged": 0,
            "labeled": 0,
        }
        week += timedelta(days=7)

    def bucket(article: ArticleRecord) -> dict[str, Any]:
        return weeks[week_end(article.published_at.date())]

    for article in trend_kept:
        row = bucket(article)
        row["collected"] += 1
        if article.id in judged_ids:
            row["judged"] += 1
            row["labeled"] += 1
    for article in kept_skips:
        row = bucket(article)
        row["collected"] += 1
        row["judged"] += 1
    for article in kept_rest:
        bucket(article)["collected"] += 1
    return list(weeks.values())


def _evidence_key(ev: EvidenceRecord) -> tuple:
    return (
        ev.rerank_score is None,
        -(ev.rerank_score or 0.0),
        ev.relevance_score is None,
        -(ev.relevance_score or 0.0),
        ev.excerpt,
    )


_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")  # as brand_match splits paragraphs
# The end of a sentence: its mark and any closing quotes or brackets, before whitespace
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"'”’)\]]*(?=\s)")


def capped_text(text: str | None, cap: int) -> str | None:
    """``text`` normalized and cut to at most ``cap`` characters, or None when it is empty.

    Whole paragraphs (split on blank lines, each with its whitespace collapsed) are kept while they
    fit, joined by a blank line. When the first paragraph alone is longer than ``cap``, its whole
    sentences are kept while they fit; when its first sentence is too, it is cut at the last space
    at or under ``cap - 1`` characters and ends in "…". Never longer than ``cap``.
    """
    text = normalize_text(text)
    if not text:
        return None
    paragraphs = [" ".join(p.split()) for p in _PARAGRAPH_BREAK.split(text)]
    paragraphs = [p for p in paragraphs if p]
    if not paragraphs:
        return None
    kept: list[str] = []
    for paragraph in paragraphs:
        joined = "\n\n".join([*kept, paragraph])
        if len(joined) > cap:
            break
        kept.append(paragraph)
    if kept:
        return "\n\n".join(kept)
    first = paragraphs[0]
    cuts = [m.end() for m in _SENTENCE_END.finditer(first) if m.end() <= cap]
    if cuts:
        return first[: max(cuts)]
    head = paragraphs[0][: cap - 1]
    space = head.rfind(" ")
    return (head[:space] if space > 0 else head).rstrip() + "…"


def lede(article: ArticleRecord) -> str | None:
    """The opening of an article's scraped text, without its cookie notice (#273), capped."""
    return capped_text(without_consent_notice(article.full_content), LEDE_MAX_CHARS)


def item(article: ArticleRecord, top_evidence: int) -> dict[str, Any]:
    """One labeled article as the post may cite it."""
    brands: dict[str, dict[str, Any]] = defaultdict(dict)
    for (brand, category), entry in article_tuples(article).items():
        excerpts: list[str] = []
        for ev in sorted(entry.excerpts, key=_evidence_key):
            text = normalize_text(ev.excerpt) or ""
            if text and text not in excerpts:
                excerpts.append(text)
            if len(excerpts) == top_evidence:
                break
        brands[brand][category] = {
            "sentiment": entry.bucket,
            "label_rows": len(entry.sentiments),
            "excerpts": excerpts,
        }
    return {
        "id": article.id,
        "title": normalize_text(article.title),
        "source": article.source_name,
        "url": article.url,
        "published_at": article.published_at.isoformat(),
        "description": capped_text(article.description, DESCRIPTION_MAX_CHARS),
        "lede": lede(article),
        "brands": dict(brands),
    }


def prompt_versions(articles: Iterable[ArticleRecord]) -> dict[str, Any]:
    """Prompt versions behind the LLM-written labels; a label a person wrote is not a version.

    ``spans_promotion`` is true when more than one recorded version appears. LLM rows with no
    recorded version, and rows a person wrote, are counted, never treated as versions.
    """
    labels = [label for article in articles for label in article.brand_labels]
    llm = [label for label in labels if label.llm_written]
    versions = sorted({label.prompt_version for label in llm if label.prompt_version})
    return {
        "versions": versions,
        "spans_promotion": len(versions) > 1,
        "unrecorded_llm_rows": sum(1 for label in llm if not label.prompt_version),
        "human_label_rows": len(labels) - len(llm),
    }


def canonical_ranks(snapshot: SnapshotRecord) -> dict[str, int]:
    """A snapshot's ranks under ``BRANDS`` names; two stored spellings of one brand are refused.

    The scorecard ranks raw label spellings, so "Nike" and "nike" could hold two ranks. The pack
    has no basis to pick one, and D052 never resolves a disagreement silently.
    """
    ranks: dict[str, int] = {}
    spelled: dict[str, str] = {}
    for stored in sorted(snapshot.ranks):
        brand = canonical_brand(stored)
        if brand in ranks:
            raise ValueError(
                f"Scorecard snapshot {snapshot.id} ({snapshot.period_end}) ranks {brand} under "
                f"two spellings: {spelled[brand]!r} and {stored!r}"
            )
        ranks[brand] = snapshot.ranks[stored]
        spelled[brand] = stored
    return ranks


def rank_movement(
    snapshots: Sequence[SnapshotRecord], start: date, end: date
) -> dict[str, Any] | None:
    """Brand ranks in the earliest and latest stored snapshot inside ``[start, end]``.

    The latest is the snapshot ending on ``end``, else the nearest earlier one. Snapshots are frozen
    when saved; the rest of the pack is recomputed over current labels, so the two can disagree
    after a relabel.
    """
    inside = sorted(
        (s for s in snapshots if start <= s.period_end <= end),
        key=lambda s: (s.period_end, s.created_at, s.id),
    )
    if not inside:
        return None
    earliest, latest = inside[0], inside[-1]
    first = canonical_ranks(earliest)
    last = canonical_ranks(latest)

    def describe(s: SnapshotRecord) -> dict[str, Any]:
        return {
            "period_end": s.period_end.isoformat(),
            "period_days": s.period_days,
            "similarity_threshold": s.similarity_threshold,
            "require_label_match": s.require_label_match,
        }

    return {
        "from_snapshot": describe(earliest),
        "to_snapshot": describe(latest),
        "brands": {
            brand: {"from": first.get(brand), "to": last.get(brand)}
            for brand in sorted(set(first) | set(last))
        },
        "note": "Frozen scorecard snapshots; a brand absent from a snapshot is null, not last.",
    }


def positive_items(articles: Iterable[ArticleRecord]) -> list[dict[str, Any]]:
    rows = [
        {
            "article_id": article.id,
            "brand": brand,
            "category": category,
            "title": normalize_text(article.title),
            "url": article.url,
        }
        for article in articles
        for (brand, category), entry in article_tuples(article).items()
        if entry.bucket == "positive"
    ]
    return sorted(rows, key=lambda r: (r["article_id"], r["brand"], r["category"]))


# ---------------------------------------------------------------------------------------------
# The pack


def build_pack(
    inputs: PackInputs,
    params: PackParams,
    *,
    embed: Callable[[list[str]], np.ndarray],
    embedding_model: str,
) -> dict[str, Any]:
    """The pack dict, a pure function of ``inputs`` and ``params``; ``render_pack`` hashes it."""
    longest = params.trend_start(max(params.trend_days))
    in_longest = [a for a in inputs.articles if in_range(a, longest, params.end)]
    embed = embed_once(in_longest, embed)
    one_pass = _dedup_pass([a for a in in_longest if a.labeling_status == "labeled"], params, embed)
    window = [a for a in inputs.articles if in_range(a, params.start, params.end)]
    window_judgments = [j for j in inputs.judgments if j.article_id in {a.id for a in window}]
    labeled = [a for a in window if a.labeling_status == "labeled"]
    kept, dedup = _restrict(one_pass, params.start, params.end, params, embedding_model)

    trends: dict[str, Any] = {}
    trend_kept: dict[int, list[ArticleRecord]] = {}
    for days in sorted(set(params.trend_days), reverse=True):
        start = params.trend_start(days)
        in_trend = [a for a in inputs.articles if in_range(a, start, params.end)]
        ids = {a.id for a in in_trend}
        trend_judgments = [j for j in inputs.judgments if j.article_id in ids]
        trend_labeled = [a for a in in_trend if a.labeling_status == "labeled"]
        trend_kept[days], trend_dedup = _restrict(one_pass, start, params.end, params, embedding_model)
        sportswear_ids = sportswear_judged_ids(trend_judgments)
        shares, below = esg_share_by_brand(in_trend, trend_judgments, params.min_n)
        trends[str(days)] = {
            "start": start.isoformat(),
            "end": params.end.isoformat(),
            "days": days,
            "dedup": trend_dedup,
            "tallies": tally(trend_kept[days]),
            "label_duplicates": label_duplicates(trend_labeled),
            "esg_share": esg_share(in_trend, trend_judgments),
            "esg_share_by_brand": shares,
            "below_min_n": below,
            "rank_movement": rank_movement(inputs.snapshots, start, params.end),
            "prompt_versions": prompt_versions(trend_labeled),
            "brand_items": brand_items(trend_kept[days], kept),
            "weekly": weekly(in_trend, trend_kept[days], sportswear_ids, params, start, embed),
        }

    positives = positive_items(kept)
    fallback = not positives
    if fallback:
        positives = positive_items(trend_kept[max(params.trend_days)])

    return {
        "schema_version": SCHEMA_VERSION,
        "window": {
            "start": params.start.isoformat(),
            "end": params.end.isoformat(),
            "days": params.window_days,
        },
        "funnel": funnel(window, inputs.null_published_at, sportswear_judged_ids(window_judgments)),
        "esg_share": esg_share(window, window_judgments),
        "dedup": dedup,
        "articles": [
            item(a, params.top_evidence)
            for a in sorted(kept, key=lambda a: (a.published_at.timestamp(), a.id))
        ],
        "tallies": tally(kept),
        "label_duplicates": label_duplicates(labeled),
        "story_groups": story_groups(kept, embed, embedding_model),
        "positive_items": {
            "fallback": fallback,
            "fallback_days": max(params.trend_days) if fallback else None,
            "items": positives,
        },
        "trends": trends,
        "provenance": {
            "arguments": {
                "start": params.start.isoformat(),
                "end": params.end.isoformat(),
                "trend_days": sorted(set(params.trend_days), reverse=True),
                "min_n": params.min_n,
                "top_evidence": params.top_evidence,
            },
            "query": {
                "window_field": "articles.published_at (UTC), end inclusive",
                "labels": "brand_labels of labeled articles only",
                "sportswear_content_types": sorted(SPORTSWEAR_CONTENT_TYPES),
                "snapshot_period_days": SNAPSHOT_PERIOD_DAYS,
            },
            "row_counts": dict(sorted(inputs.row_counts.items())),
            "prompt_versions": prompt_versions(labeled),
            "notes": [
                "Tallies count distinct (article, brand, category) tuples; the scorecard counts "
                "points per label row, so the two differ wherever a brand has duplicate label rows.",
                "Articles and tallies are deduplicated; the funnel and ESG shares count articles "
                "before dedup.",
            ],
        },
    }


def _round_floats(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, FLOAT_DIGITS)
    if isinstance(value, dict):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v) for v in value]
    return value


def canonical_json(pack: dict[str, Any]) -> str:
    """The hashed form: sorted keys, no whitespace, floats rounded."""
    return json.dumps(
        _round_floats(pack), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def content_hash(pack: dict[str, Any]) -> str:
    body = {k: v for k, v in pack.items() if k != "content_sha256"}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def render_pack(pack: dict[str, Any]) -> str:
    """The file's text: the pack with ``content_sha256`` added, indented, sorted, newline-ended."""
    body = {k: v for k, v in pack.items() if k != "content_sha256"}
    hashed = {**_round_floats(body), "content_sha256": content_hash(body)}
    return json.dumps(hashed, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


# ---------------------------------------------------------------------------------------------
# Query layer


def _as_date(value: date | datetime) -> date:
    """A snapshot's period end as a date; a table built before #267's migration stores a timestamp."""
    return value.date() if isinstance(value, datetime) else value


def load_pack_inputs(session, params: PackParams) -> PackInputs:
    """Read every row ``build_pack`` needs, as plain records ordered by stable keys."""
    from sqlalchemy import func, text
    from sqlalchemy.orm import selectinload

    from src.data_collection.models import (
        Article,
        BrandJudgment,
        BrandLabel,
        ScorecardSnapshot,
    )

    # One snapshot of the database for every statement below: a labeling run committing between
    # them would otherwise give a pack that matches no single database state. It must be the
    # transaction's first statement.
    session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))

    # articles.published_at is a naive column holding UTC
    lo = datetime.combine(params.load_start, time.min)
    hi = datetime.combine(params.end + timedelta(days=1), time.min)
    rows = (
        session.query(
            Article.id,
            Article.title,
            Article.description,
            Article.full_content,
            Article.source_name,
            Article.url,
            Article.published_at,
            Article.labeling_status,
            Article.labeling_error,
        )
        .filter(Article.published_at >= lo, Article.published_at < hi)
        .order_by(Article.published_at, Article.id)
        .all()
    )
    ids = [r.id for r in rows]

    labels = (
        session.query(BrandLabel)
        .join(Article, BrandLabel.article_id == Article.id)
        .filter(Article.id.in_(ids), Article.labeling_status == "labeled")
        .options(selectinload(BrandLabel.evidence))
        .order_by(BrandLabel.article_id, BrandLabel.brand, BrandLabel.id)
        .all()
    ) if ids else []
    labels_by_article: dict[Any, list[LabelRecord]] = defaultdict(list)
    evidence_rows = 0
    for bl in labels:
        evidence = tuple(
            EvidenceRecord(ev.category, ev.excerpt, ev.rerank_score, ev.relevance_score)
            for ev in sorted(bl.evidence, key=lambda e: str(e.id))
        )
        evidence_rows += len(evidence)
        labels_by_article[bl.article_id].append(LabelRecord(
            brand=bl.brand,
            environmental=bool(bl.environmental),
            social=bool(bl.social),
            governance=bool(bl.governance),
            digital_transformation=bool(bl.digital_transformation),
            environmental_sentiment=bl.environmental_sentiment,
            social_sentiment=bl.social_sentiment,
            governance_sentiment=bl.governance_sentiment,
            digital_sentiment=bl.digital_sentiment,
            prompt_version=bl.prompt_version,
            evidence=evidence,
            labeled_by=bl.labeled_by,
        ))

    judgments = (
        session.query(
            BrandJudgment.article_id,
            BrandJudgment.brand,
            BrandJudgment.content_type,
            BrandJudgment.prompt_version,
        )
        .filter(BrandJudgment.article_id.in_(ids))
        .order_by(BrandJudgment.article_id, BrandJudgment.brand, BrandJudgment.id)
        .all()
    ) if ids else []

    snapshots = (
        session.query(ScorecardSnapshot)
        .filter(
            ScorecardSnapshot.period_days == SNAPSHOT_PERIOD_DAYS,
            ScorecardSnapshot.period_end >= params.load_start,
            ScorecardSnapshot.period_end <= params.end,
        )
        .options(selectinload(ScorecardSnapshot.brand_scores))
        .order_by(ScorecardSnapshot.period_end, ScorecardSnapshot.created_at, ScorecardSnapshot.id)
        .all()
    )

    null_published_at = (
        session.query(func.count(Article.id)).filter(Article.published_at.is_(None)).scalar()
    )

    articles = tuple(
        ArticleRecord(
            id=str(r.id),
            title=r.title,
            description=r.description,
            full_content=r.full_content,
            source_name=r.source_name,
            url=r.url,
            published_at=r.published_at.replace(tzinfo=timezone.utc),
            labeling_status=r.labeling_status,
            labeling_error=r.labeling_error,
            brand_labels=tuple(labels_by_article.get(r.id, ())),
        )
        for r in rows
    )
    return PackInputs(
        articles=articles,
        judgments=tuple(
            JudgmentRecord(str(j.article_id), j.brand, j.content_type, j.prompt_version)
            for j in judgments
        ),
        snapshots=tuple(
            SnapshotRecord(
                id=str(s.id),
                period_days=s.period_days,
                period_end=_as_date(s.period_end),
                created_at=s.created_at,
                similarity_threshold=s.similarity_threshold,
                require_label_match=s.require_label_match,
                ranks={
                    bs.brand: bs.rank_position
                    for bs in sorted(s.brand_scores, key=lambda b: (b.brand, str(b.id)))
                },
            )
            for s in snapshots
        ),
        null_published_at=int(null_published_at or 0),
        row_counts={
            "articles": len(rows),
            "brand_labels": len(labels),
            "label_evidence": evidence_rows,
            "brand_judgments": len(judgments),
            "scorecard_snapshots": len(snapshots),
        },
    )
