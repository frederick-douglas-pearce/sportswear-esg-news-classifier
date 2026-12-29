"""Stored titles against the title-storage rule, and the duplicates a rewrite would reveal (#430).

``Database.upsert_article`` stores a title as ``stored_title(title)`` (normalized, then stripped;
#412). Rows stored earlier keep what they were stored as: some are padded, some predate
normalization at insert. A rewrite to ``stored_title`` would change those rows, and where two rows
share PostgreSQL's ``lower()`` of their rewritten titles, the unique index
``ix_articles_title_lower`` would refuse the write: those are duplicates the old title check
missed (a *collision group*).

This module computes the plan and reads, never writes. The candidate title is computed in Python
(``stored_title``: ``str.strip()`` strips all Unicode whitespace, SQL ``btrim`` only spaces), and
grouped by PostgreSQL's ``lower()`` of it, the index's expression in the database's collation, so a
later write meets no group this did not predict. Rewriting the titles is #430's second PR.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, TEXT
from sqlalchemy.orm import Session, selectinload

from src.scorecard.dedup import get_article_labels

from .fetch_failures import GKG_SOURCE
from .models import Article, BrandLabel
from .text_normalize import normalize_text, stored_title

# Why a stored title differs from stored_title(title); a row can be both
NOT_NORMALIZED = "not_normalized"  # normalize_text changes it (mojibake, control characters)
PADDED = "padded"  # leading or trailing whitespace once normalized
CHANGE_KINDS = (NOT_NORMALIZED, PADDED)

# An article's collection source, read off its raw_response: the run-source names
# (fetch_failures.SOURCE_UNITS), since articles store no source column
SOURCE_NEWSDATA = "newsdata"
SOURCE_GDELT_DOC = "gdelt"
SOURCE_UNKNOWN = "unknown"

# (category, BrandLabel flag attribute, BrandLabel sentiment attribute), as the digest pack reads them
_CATEGORIES = (
    ("environmental", "environmental", "environmental_sentiment"),
    ("social", "social", "social_sentiment"),
    ("governance", "governance", "governance_sentiment"),
    ("digital_transformation", "digital_transformation", "digital_sentiment"),
)


def change_kinds(title: str) -> tuple[str, ...]:
    """Why ``title`` differs from ``stored_title(title)``, in ``CHANGE_KINDS`` order; ``()`` if not."""
    normalized = normalize_text(title)
    kinds = []
    if normalized != title:
        kinds.append(NOT_NORMALIZED)
    if normalized != normalized.strip():
        kinds.append(PADDED)
    return tuple(kinds)


def row_source(source_field: str | None, has_seendate: bool, has_article_id: bool) -> str:
    """An article's collection source from its raw_response: GKG rows record ``source``; DOC API
    rows carry ``seendate``; NewsData rows carry NewsData's ``article_id``."""
    if source_field == GKG_SOURCE:
        return GKG_SOURCE
    if has_seendate:
        return SOURCE_GDELT_DOC
    if has_article_id:
        return SOURCE_NEWSDATA
    return SOURCE_UNKNOWN


def pg_lower(session: Session, values: Sequence[str]) -> list[str]:
    """PostgreSQL's ``lower()`` of each value, in order, in the database's default collation (the
    one ``lower(title)`` takes, since the column sets none). Reads only."""
    if not values:
        return []
    query = text(
        "SELECT ord, lower(v) FROM unnest(:values) WITH ORDINALITY AS t(v, ord)"
    ).bindparams(bindparam("values", type_=ARRAY(TEXT)))
    lowered = dict(session.execute(query, {"values": list(values)}).all())
    return [lowered[i + 1] for i in range(len(values))]


def collision_groups(keys: Mapping[str, str]) -> list[list[str]]:
    """Ids sharing a key, groups of two or more, each sorted, the groups sorted by first id."""
    by_key: dict[str, list[str]] = defaultdict(list)
    for article_id, key in keys.items():
        by_key[key].append(article_id)
    return sorted((sorted(ids) for ids in by_key.values() if len(ids) > 1), key=lambda g: g[0])


@dataclass(frozen=True)
class Window:
    """Days ``start`` to ``end`` inclusive, read on ``articles.published_at`` (naive, UTC)."""

    name: str
    start: date
    end: date

    def holds(self, published_at: datetime | None) -> bool:
        if published_at is None:
            return False
        lo = datetime.combine(self.start, time.min)
        hi = datetime.combine(self.end + timedelta(days=1), time.min)
        return lo <= published_at.replace(tzinfo=None) < hi


@dataclass(frozen=True)
class ChangedRow:
    id: str
    source: str
    kinds: tuple[str, ...]
    title: str
    candidate: str


@dataclass(frozen=True)
class GroupRow:
    id: str
    source: str
    source_name: str | None
    published_at: datetime | None
    labeling_status: str | None
    title: str
    kinds: tuple[str, ...]
    labels: tuple[str, ...]  # one line per brand label: brand, labeled_by, categories with sentiment
    guard_labels: frozenset[tuple[str, str]]  # what the scorecard dedup's label guard compares
    marks: tuple[str, ...]


@dataclass(frozen=True)
class Group:
    rows: tuple[GroupRow, ...]
    windows: tuple[str, ...]  # names of the windows any row falls in

    @property
    def labeled(self) -> int:
        return sum(1 for r in self.rows if r.labeling_status == "labeled")

    @property
    def labels_agree(self) -> bool | None:
        """Whether the labeled rows carry the same (brand, category) set, the scorecard dedup's label
        guard; ``None`` with fewer than two labeled rows."""
        sets = {r.guard_labels for r in self.rows if r.labeling_status == "labeled"}
        return None if self.labeled < 2 else len(sets) == 1


@dataclass(frozen=True)
class DryRun:
    total: int
    changed: tuple[ChangedRow, ...]
    groups: tuple[Group, ...]
    windows: tuple[Window, ...]


def label_lines(brand_labels: Iterable[Any]) -> tuple[str, ...]:
    lines = []
    for bl in sorted(brand_labels, key=lambda b: (b.brand, b.labeled_by or "", str(b.id))):
        cats = []
        for name, flag, sentiment in _CATEGORIES:
            if getattr(bl, flag):
                value = getattr(bl, sentiment)
                cats.append(f"{name} {'?' if value is None else f'{value:+d}'}")
        lines.append(f"{bl.brand} ({bl.labeled_by}): {', '.join(cats) or 'no category'}")
    return tuple(lines)


def row_marks(article_id: str, marked: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """The names of the id sets in ``marked`` holding ``article_id``, in ``marked``'s order."""
    return tuple(name for name, ids in marked.items() if article_id in ids)


_SOURCE_COLUMNS = (
    "raw_response->>'source' AS source_field, "
    "raw_response->>'seendate' IS NOT NULL AS has_seendate, "
    "raw_response->>'article_id' IS NOT NULL AS has_article_id"
)


def dry_run(
    session: Session, windows: Sequence[Window], marked: Mapping[str, Iterable[str]]
) -> DryRun:
    """The rows a rewrite would change and every collision group, from one read-only snapshot.

    ``marked`` names id sets (human rulings, eval holdouts, eval cases) whose members are marked in
    the groups. Must run as the transaction's first statement.
    """
    session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
    rows = session.execute(
        text(f"SELECT id::text AS id, title, {_SOURCE_COLUMNS} FROM articles WHERE title IS NOT NULL")
    ).all()
    candidates = [stored_title(r.title) for r in rows]
    keys = dict(zip((r.id for r in rows), pg_lower(session, candidates)))
    changed = tuple(
        ChangedRow(
            r.id, row_source(r.source_field, r.has_seendate, r.has_article_id),
            change_kinds(r.title), r.title, c,
        )
        for r, c in sorted(zip(rows, candidates), key=lambda rc: rc[0].id)
        if c != r.title
    )
    marked = {name: set(ids) for name, ids in marked.items()}
    groups = tuple(
        _group(session, ids, windows, marked) for ids in collision_groups(keys)
    )
    return DryRun(len(rows), changed, groups, tuple(windows))


def _group(session: Session, ids: list[str], windows: Sequence[Window], marked) -> Group:
    articles = (
        session.query(Article)
        .options(selectinload(Article.brand_labels).selectinload(BrandLabel.evidence))
        .filter(Article.id.in_(ids))
        .all()
    )
    sources = {
        r.id: row_source(r.source_field, r.has_seendate, r.has_article_id)
        for r in session.execute(
            text(f"SELECT id::text AS id, {_SOURCE_COLUMNS} FROM articles WHERE id::text IN :ids")
            .bindparams(bindparam("ids", expanding=True)),
            {"ids": ids},
        )
    }
    rows = []
    for a in sorted(articles, key=lambda a: (a.published_at or datetime.min, str(a.id))):
        article_id = str(a.id)
        rows.append(GroupRow(
            id=article_id,
            source=sources[article_id],
            source_name=a.source_name,
            published_at=a.published_at,
            labeling_status=a.labeling_status,
            title=a.title,
            kinds=change_kinds(a.title),
            labels=label_lines(a.brand_labels),
            guard_labels=get_article_labels(SimpleNamespace(brand_labels=a.brand_labels)),
            marks=row_marks(article_id, marked),
        ))
    in_windows = tuple(w.name for w in windows if any(w.holds(r.published_at) for r in rows))
    return Group(tuple(rows), in_windows)
