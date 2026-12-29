"""Database operations for ESG news storage."""

import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import create_engine, func, null, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from .api_client import ArticleData
from .config import settings
from .fetch_failures import RUN_MODES, SourceRunMetrics, fetch_unit
from .text_normalize import normalize_text, stored_title
from .models import (
    Article,
    ArticleChunk,
    Base,
    BrandLabel,
    CollectionRun,
    LabelEvidence,
    LabelingRun,
)

logger = logging.getLogger(__name__)


def scrape_failure_reason(status: str, error: str | None) -> str:
    """The ``labeling_error`` of an article made ``unlabelable`` by a failed or skipped scrape.

    ``scripts/triage_no_brand_content.py`` writes the same reason for the stored rows it moves
    (#227), so a gated scrape and a triaged row read alike.
    """
    return f"Scrape {status}: {error}" if error else f"Scrape {status}"


def newest_published_first() -> tuple:
    """The order both pending queues are taken in: newest published first (#394, D079 §9).

    The scrape queue (`Database.get_articles_pending_scrape`) and the labeling queue
    (`LabelingDatabase.get_articles_pending_labeling`) are stacks, not queues: the most recent
    articles matter most to a reader, so a backlog of older rows (a GKG backfill's, saved after the
    live rows) is taken after them. A row with no `published_at` is treated as the oldest: it comes
    after every dated row, the undated ones newest saved first; `id` breaks ties. Each column is
    compared only with itself, so the order needs no time-zone conversion and is the same in any
    session time zone, whether `created_at` is stored with a time zone (the model) or without
    (production's older DDL).
    """
    return (Article.published_at.desc().nulls_last(), Article.created_at.desc().nulls_last(), Article.id)


class Database:
    """Database connection and operations manager."""

    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(self.database_url, echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)

    def init_db(self) -> None:
        """Create all tables and enable pgvector extension."""
        with self.engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
        Base.metadata.create_all(self.engine)
        logger.info("Database initialized successfully")

    @contextmanager
    def get_session(self) -> Generator[Session, None, None]:
        """Get a database session context manager."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def upsert_article(self, session: Session, article_data: ArticleData) -> tuple[Article | None, str]:
        """
        Insert or update an article.

        Returns:
            Tuple of (Article object or None, status string)
            Status is one of: "new", "duplicate_id", "duplicate_title"

        The title check runs on the value the row would store (`stored_title`: normalized, then
        stripped) and compares `lower()` in SQL on both sides, the expression of the unique index
        `ix_articles_title_lower`, so every title the index would refuse is found here first
        (#412, D076 amendment §3). That holds while the `title` column uses the database's default
        collation, which `lower(:value)` also takes; the models set none. The check also matches
        the normalized title before stripping: rows stored before #412 kept their padding, and an
        identical padded title must still be a duplicate of one. That second key can go once
        stored titles are rewritten to `stored_title`. A title stored meanwhile by another run is
        still refused by the index; `collector.save_articles` counts that as `duplicate_title`.
        """
        # Check for existing article by ID
        existing = session.query(Article).filter_by(article_id=article_data.article_id).first()
        if existing:
            return existing, "duplicate_id"

        # Check for existing article by title (case-insensitive, on the value stored)
        normalized = normalize_text(article_data.title)
        title = stored_title(article_data.title)
        if title is not None:
            existing_title = (
                session.query(Article)
                .filter(func.lower(Article.title).in_([func.lower(title), func.lower(normalized)]))
                .first()
            )
            if existing_title:
                return None, "duplicate_title"

        article = Article(
            article_id=article_data.article_id,
            # Normalize API-sourced text so mojibake / control characters never
            # reach the database (defense alongside scrape-time normalization).
            title=title,
            description=normalize_text(article_data.description),
            url=article_data.url,
            image_url=article_data.image_url,
            published_at=article_data.published_at,
            source_name=article_data.source_name,
            source_url=article_data.source_url,
            language=article_data.language,
            country=article_data.country,
            category=article_data.category,
            keywords=article_data.keywords,
            brands_mentioned=article_data.brands_mentioned,
            raw_response=article_data.raw_response,
            scrape_status="pending",
        )
        session.add(article)
        session.flush()
        return article, "new"

    def get_articles_pending_scrape(self, session: Session, limit: int = 100) -> list[Article]:
        """Articles that need to be scraped, newest published first (`newest_published_first`)."""
        return (
            session.query(Article)
            .filter(Article.scrape_status == "pending")
            .order_by(*newest_published_first())
            .limit(limit)
            .all()
        )

    def count_articles_pending_scrape(self, session: Session) -> int:
        """How many articles are waiting to be scraped, from every source."""
        return session.query(func.count(Article.id)).filter(Article.scrape_status == "pending").scalar()

    def update_article_content(
        self,
        session: Session,
        article_id: str,
        content: str | None,
        status: str,
        error: str | None = None,
    ) -> bool:
        """Store a scrape's result on an article still pending scrape; whether a row was written.

        If scraping fails (status is 'failed' or 'skipped'), also marks the
        article as 'unlabelable' since we can't label without content. The content is stored
        as given: None for every failure except a scrape skipped because the content names
        none of the article's brands (#227).

        The write is one UPDATE whose WHERE clause requires `scrape_status = 'pending'`, so the
        check and the write cannot be split: when two scrape phases overlap and both scrape an
        article, the first committed write wins and the second changes nothing and returns False
        (#393, D077). A row's scrape result is never overwritten here.
        """
        values = {
            # Normalize at the DB boundary so stored content is clean regardless
            # of the write path (matches title/description in upsert_article).
            "full_content": normalize_text(content),
            "scrape_status": status,
            "scrape_error": error,
            "scraped_at": datetime.now(timezone.utc),
        }
        # Mark as unlabelable if scraping failed - can't label without content
        if status in ('failed', 'skipped'):
            values["labeling_status"] = 'unlabelable'
            values["labeling_error"] = scrape_failure_reason(status, error)
        result = session.execute(
            update(Article)
            .where(Article.article_id == article_id, Article.scrape_status == "pending")
            .values(**values)
        )
        return result.rowcount == 1

    def create_collection_run(self, session: Session, *, source: str, run_mode: str) -> CollectionRun:
        """Create a new collection run record, with its source and mode written from the start.

        Both are required, so no caller records a backfill as `live` by omission (D075 §6).
        Written at creation so a run that raises, or is killed, still says what it was fetching
        (D075 §2). `source` is the fetch path: a run on the bulk path passes `gdelt_gkg`
        whatever its CLI flag (#392). A file-unit run's `api_calls_made` is NULL from creation
        (D076 §10). A ValueError names a source outside `SOURCE_UNITS` or a
        mode outside `RUN_MODES`.
        """
        fetch_unit(source)
        if run_mode not in RUN_MODES:
            raise ValueError(f"unknown run mode {run_mode!r}; expected one of {list(RUN_MODES)}")
        run = CollectionRun(
            started_at=datetime.now(timezone.utc),
            status="running",
            source=source,
            run_mode=run_mode,
        )
        if fetch_unit(source) == "file":
            # A file run makes no API call: NULL from creation, so a run killed before it
            # completes does not read as 0 calls (D076 §10, amending D075 §5). SQL NULL, since
            # the ORM writes the column's default of 0 over a Python None
            run.api_calls_made = null()
        session.add(run)
        session.flush()
        return run

    def complete_collection_run(
        self,
        session: Session,
        run: CollectionRun,
        metrics: SourceRunMetrics,
        articles_fetched: int,
        articles_duplicates: int,
        articles_scraped: int,
        articles_scrape_failed: int,
        status: str = "success",
        error_message: str | None = None,
    ) -> None:
        """Update collection run with final statistics.

        The fetch columns come from the run's `metrics`. `api_calls_made` is written from the
        same count for a source whose unit is a call and NULL for one that reads files (D075 §5).
        """
        run.completed_at = datetime.now(timezone.utc)
        run.api_calls_made = metrics.attempted if fetch_unit(run.source) == "call" else None
        run.fetches_attempted = metrics.attempted
        run.fetches_succeeded = metrics.succeeded
        run.fetch_failures = dict(metrics.failures)
        run.fetches_retried = metrics.retried
        run.retries_recovered = metrics.recovered
        run.articles_returned = metrics.returned
        run.articles_unparseable = metrics.unparseable
        run.articles_dropped = dict(metrics.dropped)
        run.articles_fetched = articles_fetched
        run.articles_duplicates = articles_duplicates
        run.articles_scraped = articles_scraped
        run.articles_scrape_failed = articles_scrape_failed
        run.status = status
        run.error_message = error_message

    def get_article_count(self, session: Session) -> int:
        """Get total number of articles in database."""
        return session.query(Article).count()

    def get_scraped_article_count(self, session: Session) -> int:
        """Get number of successfully scraped articles."""
        return session.query(Article).filter(Article.scrape_status == "success").count()


db = Database()
