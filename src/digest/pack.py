"""Build the digest data pack: one JSON file per issue, holding every number the post states (#311, D052).

The prompt that drafts an issue (#312) receives numbers and never computes them, and the claim
check reads this file. Two layers:

- ``load_pack_inputs`` queries the database and returns plain records (``PackInputs``);
- ``build_pack`` is a pure function of those records and the arguments, so the same database
  state, arguments and environment give the same dict, and ``render_pack`` the same bytes and
  hash. The environment is the embedding model and library versions, ``DEDUP_*`` and
  ``NOVELTY_EMBEDDING_MODEL``: dedup compares float similarities with the threshold, so a pair
  near it can flip across machines; each ``dedup`` section records the pairs it removed.

Counting unit (D052): categories and sentiments come from the ``brand_labels`` columns of
``labeled`` articles only. Every tally counts distinct ``(article, brand, category)`` tuples,
brands matched by ``normalize_brand`` and shown under their ``BRANDS`` name. An article has no
single sentiment. Duplicate label rows for one brand (#201) are collapsed and reported; a tuple
whose collapsed rows disagree is counted ``conflicting``.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import numpy as np

from src.data_collection.config import BRANDS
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
from src.scorecard.dedup import deduplicate_articles

# A pack whose schema differs from the reader's must be refused or handled knowingly (#312).
SCHEMA_VERSION = "1.0"

DEFAULT_WINDOW_DAYS = 14  # the scorecard's default period (decision 3)
DEFAULT_TREND_DAYS = (90,)  # decision 5, settled from the back-issue packs (#312, D054)
DEFAULT_MIN_N = 5  # judged articles for a per-brand share; the digest also gates trend rows on it (D054)
DEFAULT_TOP_EVIDENCE = 3


def window_start(end: date, days: int) -> date:
    """The first day of a ``days``-long window ending ``end`` inclusive: the one window arithmetic
    the pack script and the predecessor check share (#313)."""
    return end - timedelta(days=days - 1)
SNAPSHOT_PERIOD_DAYS = 14  # scorecard snapshots read for rank movement
FLOAT_DIGITS = 6
SIMILARITY_DIGITS = 4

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


def funnel(articles: Sequence[ArticleRecord], null_published_at: int) -> dict[str, Any]:
    """Collected articles by status; ``skipped`` split by who judged it (``derive_label_source``)."""
    by_status: dict[str, int] = defaultdict(int)
    skipped = {"judged": 0, "unjudged": 0, "unattributed": 0}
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
    return {
        "collected": len(articles),
        "by_status": dict(by_status),
        "skipped": skipped,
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
    judged = {
        j.article_id for j in judgments if j.content_type in SPORTSWEAR_CONTENT_TYPES
    }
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


def _dedup(
    labeled: Sequence[ArticleRecord],
    params: PackParams,
    embed: Callable[[list[str]], np.ndarray],
    embedding_model: str,
) -> tuple[list[ArticleRecord], dict[str, Any]]:
    """The scorecard's dedup over articles ordered newest first, id breaking ties."""
    ordered = sorted(labeled, key=lambda a: (-a.published_at.timestamp(), a.id))
    pairs: list[tuple[int, int, float]] = []
    kept, removed = deduplicate_articles(
        ordered,
        similarity_threshold=params.similarity_threshold,
        require_label_match=params.require_label_match,
        embed=embed,
        removed_pairs=pairs,
    )
    return list(kept), {
        "before": len(ordered),
        "after": len(kept),
        "removed": removed,
        "similarity_threshold": params.similarity_threshold,
        "require_label_match": params.require_label_match,
        "embedding_model": embedding_model,
        "removed_pairs": sorted(
            (
                {
                    "kept_id": ordered[i].id,
                    "removed_id": ordered[j].id,
                    "similarity": round(sim, SIMILARITY_DIGITS),
                }
                for i, j, sim in pairs
            ),
            key=lambda p: (p["kept_id"], p["removed_id"]),
        ),
    }


def _evidence_key(ev: EvidenceRecord) -> tuple:
    return (
        ev.rerank_score is None,
        -(ev.rerank_score or 0.0),
        ev.relevance_score is None,
        -(ev.relevance_score or 0.0),
        ev.excerpt,
    )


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
    window = [a for a in inputs.articles if in_range(a, params.start, params.end)]
    window_judgments = [j for j in inputs.judgments if j.article_id in {a.id for a in window}]
    labeled = [a for a in window if a.labeling_status == "labeled"]
    kept, dedup = _dedup(labeled, params, embed, embedding_model)

    trends: dict[str, Any] = {}
    trend_kept: dict[int, list[ArticleRecord]] = {}
    for days in sorted(set(params.trend_days), reverse=True):
        start = params.trend_start(days)
        in_trend = [a for a in inputs.articles if in_range(a, start, params.end)]
        ids = {a.id for a in in_trend}
        trend_judgments = [j for j in inputs.judgments if j.article_id in ids]
        trend_labeled = [a for a in in_trend if a.labeling_status == "labeled"]
        trend_kept[days], trend_dedup = _dedup(trend_labeled, params, embed, embedding_model)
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
        "funnel": funnel(window, inputs.null_published_at),
        "esg_share": esg_share(window, window_judgments),
        "dedup": dedup,
        "articles": [
            item(a, params.top_evidence)
            for a in sorted(kept, key=lambda a: (a.published_at.timestamp(), a.id))
        ],
        "tallies": tally(kept),
        "label_duplicates": label_duplicates(labeled),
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
