"""Tests for database operations.

These tests require PostgreSQL with pgvector extension.
They are skipped by default and can be run with:
    RUN_DB_TESTS=1 pytest tests/test_database.py

IMPORTANT: Tests always use a separate test database (esg_news_test) to avoid
wiping production data. To use a different test database:
    TEST_DATABASE_URL=postgresql://... RUN_DB_TESTS=1 pytest tests/test_database.py
"""

import hashlib
import os
import pytest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from sqlalchemy import text

from src.data_collection.database import Database
from src.data_collection.api_client import ArticleData
from src.data_collection.fetch_failures import GKG_SOURCE, FetchFailure, FetchResult, SourceRunMetrics, fetch_unit
from src.data_collection.gkg_parser import parse_gkg_file
from src.data_collection.models import Article, CollectionRun, Base, GkgFile
from tests.test_gkg_parser import gkg_zip, row


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "db: marks tests as requiring PostgreSQL database"
    )


# Check if we should run database tests
def should_run_db_tests():
    """Check if database tests should run."""
    return os.environ.get("RUN_DB_TESTS") == "1"


# Skip marker for database tests
requires_postgres = pytest.mark.skipif(
    not should_run_db_tests(),
    reason="Database tests require PostgreSQL. Set RUN_DB_TESTS=1 to run."
)


@pytest.fixture
def test_db():
    """Create a test database connection.

    Always uses a separate test database to avoid wiping production data.
    Set TEST_DATABASE_URL to override the default test database.
    """
    # IMPORTANT: Never use DATABASE_URL here - it might point to production!
    database_url = os.environ.get(
        "TEST_DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5434/esg_news_test"
    )

    db = Database(database_url=database_url)
    db.init_db()

    yield db

    # Cleanup: remove test data (gkg_files first: its rows reference collection_runs)
    with db.get_session() as session:
        session.query(GkgFile).delete()
        session.query(Article).delete()
        session.query(CollectionRun).delete()


@pytest.fixture
def sample_article_data():
    """Create sample ArticleData for testing."""
    return ArticleData(
        article_id="test_123",
        title="Test Article Title",
        description="Test description",
        content="Full test content",
        url="https://example.com/test",
        image_url="https://example.com/image.jpg",
        published_at=datetime(2024, 12, 14),
        source_name="Test Source",
        source_url="https://example.com",
        language="en",
        country=["us"],
        category=["business"],
        keywords=["test", "article"],
        brands_mentioned=["Nike", "Adidas"],
        raw_response={"article_id": "test_123"},
    )


@requires_postgres
class TestUpsertArticle:
    """Tests for article upsert operations."""

    def test_insert_new_article(self, test_db, sample_article_data):
        """Should insert a new article and return status='new'."""
        with test_db.get_session() as session:
            article, status = test_db.upsert_article(session, sample_article_data)

            assert status == "new"
            assert article.article_id == "test_123"
            assert article.title == "Test Article Title"
            assert article.scrape_status == "pending"

    def test_duplicate_returns_existing(self, test_db, sample_article_data):
        """Should return existing article with status='duplicate_id' for ID duplicates."""
        with test_db.get_session() as session:
            # Insert first time
            article1, status1 = test_db.upsert_article(session, sample_article_data)

            # Insert same article again
            article2, status2 = test_db.upsert_article(session, sample_article_data)

            assert status1 == "new"
            assert status2 == "duplicate_id"
            assert article1.id == article2.id

    def test_article_fields_populated(self, test_db, sample_article_data):
        """Should populate all article fields correctly."""
        with test_db.get_session() as session:
            article, _ = test_db.upsert_article(session, sample_article_data)

            assert article.description == "Test description"
            assert article.url == "https://example.com/test"
            assert article.source_name == "Test Source"
            assert article.language == "en"
            assert "Nike" in article.brands_mentioned
            assert "Adidas" in article.brands_mentioned


# Title dedup on the value stored (#412). Each case: (first form, stored first; second form, the
# one the check before #412 missed). For the normalization classes the second is the form
# `normalize_text` changes; for sigma both are the same title, which Python and PostgreSQL
# lowercase differently.
TITLE_CLASSES = {
    "entity": ("Nike H&M recycling plan", "Nike H&amp;M recycling plan"),
    "mojibake": ("Nike don’t stop the plan", "Nike donâ€™t stop the plan"),
    "nfd_nfc": ("Puma café recycling", "Puma café recycling"),
    "ligature": ("Adidas final recycling plan", "Adidas ﬁnal recycling plan"),
    "c1_control": ("Nike… recycling plan", "Nike\x85 recycling plan"),
    "final_sigma": ("Nike ΟΔΟΣ plan", "Nike ΟΔΟΣ plan"),
}
NORMALIZATION_CLASSES = ("entity", "mojibake", "nfd_nfc", "ligature", "c1_control")


def _title_article(article_id: str, title: str) -> ArticleData:
    return ArticleData(article_id=article_id, title=title, url=f"https://example.com/{article_id}")


def _old_title_check(session, title: str):
    """The title check before #412, kept here to show each case's second form is one it missed."""
    from sqlalchemy import func

    return session.query(Article).filter(func.lower(Article.title) == title.lower().strip()).first()


@pytest.mark.parametrize("name", NORMALIZATION_CLASSES)
def test_each_normalization_class_changes_its_second_form(name):
    from src.data_collection.text_normalize import normalize_text, stored_title

    first, second = TITLE_CLASSES[name]
    assert normalize_text(second) != second
    assert stored_title(second) == stored_title(first)


@pytest.mark.parametrize("name", NORMALIZATION_CLASSES)
def test_the_in_run_key_is_the_same_for_both_forms_of_each_class(name):
    from src.data_collection.collector import normalize_title

    first, second = TITLE_CLASSES[name]
    assert normalize_title(first) == normalize_title(second) != ""


IN_RUN_KEY_FORMS = [form for pair in TITLE_CLASSES.values() for form in pair] + [
    "  Puma recycling plan  ",
    "\uff2e\uff49\uff4b\uff45 recycling plan",  # fullwidth: stored_title keeps it, NFKC would not
    "",
    None,
]


@pytest.mark.parametrize("title", IN_RUN_KEY_FORMS)
def test_the_in_run_key_is_the_stored_title_lowercased(title):
    from src.data_collection.collector import normalize_title
    from src.data_collection.text_normalize import stored_title

    assert normalize_title(title) == (stored_title(title) or "").lower()


@requires_postgres
class TestTitleCheckOnTheStoredValue:
    """The title check finds what the unique index on lower(title) would refuse (#412).

    `upsert_article` is called with no savepoint, so a check that missed would raise the
    index's IntegrityError here rather than return a status.
    """

    @pytest.mark.parametrize("name", list(TITLE_CLASSES))
    def test_the_second_form_of_a_stored_title_is_a_duplicate(self, test_db, name):
        first, second = TITLE_CLASSES[name]
        with test_db.get_session() as session:
            _, status = test_db.upsert_article(session, _title_article("first", first))
            assert status == "new"
            assert _old_title_check(session, second) is None  # the case is one the old check missed
            if name == "final_sigma":
                server_lower = session.execute(text("SELECT lower(:t)"), {"t": second}).scalar()
                assert server_lower != second.lower()

            article, status = test_db.upsert_article(session, _title_article("second", second))

            assert (article, status) == (None, "duplicate_title")
            assert session.query(Article).count() == 1

    @pytest.mark.parametrize("name", list(TITLE_CLASSES))
    def test_a_padded_second_form_of_a_title_stored_stripped_is_a_duplicate(self, test_db, name):
        """The stored-value key alone must find it: the unstripped key keeps the padding."""
        first, second = TITLE_CLASSES[name]
        padded = f"  {second} "
        with test_db.get_session() as session:
            _, status = test_db.upsert_article(session, _title_article("first", first))
            assert status == "new"
            if name == "final_sigma":
                server_lower = session.execute(text("SELECT lower(:t)"), {"t": padded.strip()}).scalar()
                assert server_lower != padded.strip().lower()

            article, status = test_db.upsert_article(session, _title_article("second", padded))

            assert (article, status) == (None, "duplicate_title")
            assert session.query(Article).count() == 1

    def test_a_padded_title_is_stored_stripped_and_its_unpadded_form_is_a_duplicate(self, test_db):
        with test_db.get_session() as session:
            article, status = test_db.upsert_article(session, _title_article("padded", "  Puma recycling plan  "))
            assert (status, article.title) == ("new", "Puma recycling plan")

            _, status = test_db.upsert_article(session, _title_article("plain", "Puma recycling plan"))

            assert status == "duplicate_title"

    @pytest.mark.parametrize(
        "raw", [" Puma recycling plan ", " Nike donâ€™t stop ", " Nike \u039f\u0394\u039f\u03a3 plan "]
    )
    def test_a_padded_title_matching_a_padded_row_stored_before_412_is_a_duplicate(self, test_db, raw):
        from src.data_collection.text_normalize import normalize_text

        with test_db.get_session() as session:
            session.add(Article(article_id="legacy", title=normalize_text(raw), url="https://example.com/legacy", scrape_status="pending"))
            session.flush()
            if "\u03a3" in raw:  # the unstripped key must be lowered in SQL, not in Python
                assert session.execute(text("SELECT lower(:t)"), {"t": raw}).scalar() != raw.lower()

            _, status = test_db.upsert_article(session, _title_article("again", raw))

            assert status == "duplicate_title"
            assert session.query(Article).count() == 1

    @pytest.mark.parametrize(("first", "second"), [("   ", " \t "), ("", ""), ("", "  ")])
    def test_a_second_empty_or_whitespace_only_title_is_a_duplicate(self, test_db, first, second):
        with test_db.get_session() as session:
            article, status = test_db.upsert_article(session, _title_article("blank1", first))
            assert (status, article.title) == ("new", "")

            _, status = test_db.upsert_article(session, _title_article("blank2", second))

            assert status == "duplicate_title"

    def test_a_title_the_check_cannot_see_is_counted_by_the_index_as_a_duplicate(self, test_db):
        """The savepoint backstop for a title stored meanwhile, against the real index's name."""
        from types import SimpleNamespace

        from src.data_collection.collector import save_articles

        def insert_without_checks(session, article_data):
            session.add(Article(article_id=article_data.article_id, title=article_data.title, url=article_data.url, scrape_status="pending"))
            session.flush()
            return None, "new"

        no_check = SimpleNamespace(upsert_article=insert_without_checks)
        with test_db.get_session() as session:
            session.add(Article(article_id="stored", title="Nike recycling plan", url="https://example.com/stored", scrape_status="pending"))
            session.flush()

            saved = save_articles(no_check, session, [_title_article("clash", "NIKE recycling plan"), _title_article("other", "Adidas plan")])

            assert saved == {"new": 1, "duplicate_id": 0, "duplicate_title": 1}
            assert {a.article_id for a in session.query(Article)} == {"stored", "other"}


@requires_postgres
class TestGetArticlesPendingScrape:
    """Tests for fetching articles pending scrape."""

    def test_returns_pending_articles(self, test_db, sample_article_data):
        """Should return articles with pending scrape status."""
        with test_db.get_session() as session:
            # Insert article (default status is pending)
            test_db.upsert_article(session, sample_article_data)

        with test_db.get_session() as session:
            pending = test_db.get_articles_pending_scrape(session, limit=10)

            assert len(pending) == 1
            assert pending[0].article_id == "test_123"

    def test_excludes_scraped_articles(self, test_db, sample_article_data):
        """Should not return already scraped articles."""
        with test_db.get_session() as session:
            article, _ = test_db.upsert_article(session, sample_article_data)
            article.scrape_status = "success"

        with test_db.get_session() as session:
            pending = test_db.get_articles_pending_scrape(session, limit=10)

            assert len(pending) == 0

    def test_respects_limit(self, test_db):
        """Should respect the limit parameter."""
        # Insert multiple articles
        with test_db.get_session() as session:
            for i in range(5):
                article_data = ArticleData(
                    article_id=f"article_{i}",
                    title=f"Article {i}",
                    url=f"https://example.com/{i}",
                )
                test_db.upsert_article(session, article_data)

        with test_db.get_session() as session:
            pending = test_db.get_articles_pending_scrape(session, limit=3)

            assert len(pending) == 3


def _queued(session, article_id, published_at, created_at, **fields):
    session.add(
        Article(
            article_id=article_id,
            title=f"Title {article_id}",
            url=f"https://example.com/{article_id}",
            published_at=published_at,
            created_at=created_at,
            **fields,
        )
    )


_UTC = timezone.utc
# Saved first: live rows (two dated, two undated). Saved later: a backfill's older rows.
_QUEUE = [
    ("live-newer", datetime(2026, 12, 21, 10, 0), datetime(2026, 12, 21, 10, 5, tzinfo=_UTC)),
    ("live-older", datetime(2026, 12, 20, 3, 0), datetime(2026, 12, 20, 3, 5, tzinfo=_UTC)),
    ("undated-older", None, datetime(2026, 12, 20, 1, 0, tzinfo=_UTC)),
    ("undated-newer", None, datetime(2026, 12, 22, 1, 0, tzinfo=_UTC)),
    ("backfill-newer", datetime(2026, 11, 2, 9, 0), datetime(2026, 12, 23, 9, 0, tzinfo=_UTC)),
    ("backfill-older", datetime(2026, 10, 1, 9, 0), datetime(2026, 12, 23, 9, 1, tzinfo=_UTC)),
    ("tie-b", datetime(2026, 10, 1, 8, 0), datetime(2026, 12, 23, 9, 2, tzinfo=_UTC)),
    ("tie-a", datetime(2026, 10, 1, 8, 0), datetime(2026, 12, 23, 9, 2, tzinfo=_UTC)),
]
# Dated rows newest published first, whenever they were saved; then the undated ones, newest saved
# first; a full tie (same published and saved time) by id
_DATED = ["live-newer", "live-older", "backfill-newer", "backfill-older"]
_UNDATED = ["undated-newer", "undated-older"]


@requires_postgres
class TestPendingQueuesNewestPublishedFirst:
    """Both pending queues are taken newest published first, undated rows last (#394, D079 §9).

    The order compares each column only with itself, so it needs no time-zone conversion; the
    queues are read in a UTC and an Asia/Tokyo session to show the result is the same.
    """

    @pytest.fixture
    def queued(self, test_db):
        labelable = {"labeling_status": "pending", "scrape_status": "success", "full_content": "Body"}
        with test_db.get_session() as session:
            for article_id, published_at, created_at in _QUEUE:
                _queued(session, f"scrape-{article_id}", published_at, created_at)  # scrape_status pending
                _queued(session, f"label-{article_id}", published_at, created_at, **labelable)
        with test_db.get_session() as session:
            ids = {a.article_id: a.id for a in session.query(Article).all()}
        return test_db, ids

    @staticmethod
    def expected(prefix, ids):
        ties = sorted(["tie-a", "tie-b"], key=lambda name: ids[f"{prefix}-{name}"])
        return [f"{prefix}-{name}" for name in _DATED + ties + _UNDATED]

    @pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo"])
    def test_the_scrape_queue(self, queued, zone):
        database, ids = queued
        with database.get_session() as session:
            session.execute(text(f"SET LOCAL TIME ZONE '{zone}'"))
            pending = database.get_articles_pending_scrape(session, limit=20)
            assert [a.article_id for a in pending] == self.expected("scrape", ids)

    @pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo"])
    def test_the_labeling_queue(self, queued, zone):
        from src.labeling.database import LabelingDatabase

        database, ids = queued
        with database.get_session() as session:
            session.execute(text(f"SET LOCAL TIME ZONE '{zone}'"))
            pending = LabelingDatabase(database=database).get_articles_pending_labeling(session, limit=20)
            assert [a.article_id for a in pending] == self.expected("label", ids)

    def test_a_limit_takes_the_newest(self, queued):
        database, _ = queued
        with database.get_session() as session:
            pending = database.get_articles_pending_scrape(session, limit=2)
            assert [a.article_id for a in pending] == ["scrape-live-newer", "scrape-live-older"]


@requires_postgres
class TestUpdateArticleContent:
    """Tests for updating article content after scraping."""

    def test_update_success(self, test_db, sample_article_data):
        """Should update article with scraped content."""
        with test_db.get_session() as session:
            test_db.upsert_article(session, sample_article_data)

        with test_db.get_session() as session:
            test_db.update_article_content(
                session,
                "test_123",
                "Full scraped content here",
                "success",
            )

        with test_db.get_session() as session:
            article = session.query(Article).filter_by(article_id="test_123").first()

            assert article.full_content == "Full scraped content here"
            assert article.scrape_status == "success"
            assert article.scraped_at is not None

    def test_update_failure(self, test_db, sample_article_data):
        """Should update article with failure status and error."""
        with test_db.get_session() as session:
            test_db.upsert_article(session, sample_article_data)

        with test_db.get_session() as session:
            test_db.update_article_content(
                session,
                "test_123",
                None,
                "failed",
                "Connection timeout",
            )

        with test_db.get_session() as session:
            article = session.query(Article).filter_by(article_id="test_123").first()

            assert article.full_content is None
            assert article.scrape_status == "failed"
            assert article.scrape_error == "Connection timeout"

    @pytest.mark.parametrize(
        "first, second",
        [
            (("Full scraped content here", "success", None), (None, "failed", "HTTP 403")),
            ((None, "failed", "Connection timeout"), ("Full scraped content here", "success", None)),
        ],
        ids=["failure-after-success", "success-after-failure"],
    )
    def test_a_second_write_to_a_scraped_row_changes_nothing(self, test_db, sample_article_data, first, second):
        """#393, D077: two overlapping scrape phases; the first committed write wins."""
        with test_db.get_session() as session:
            test_db.upsert_article(session, sample_article_data)

        with test_db.get_session() as session:
            assert test_db.update_article_content(session, "test_123", *first) is True
        with test_db.get_session() as session:
            before = session.query(Article).filter_by(article_id="test_123").first()
            stored = (before.full_content, before.scrape_status, before.scrape_error, before.labeling_status, before.scraped_at)

        with test_db.get_session() as session:
            assert test_db.update_article_content(session, "test_123", *second) is False

        with test_db.get_session() as session:
            after = session.query(Article).filter_by(article_id="test_123").first()
            assert (after.full_content, after.scrape_status, after.scrape_error, after.labeling_status, after.scraped_at) == stored
            assert after.scrape_status == first[1]

    def test_an_unknown_article_is_not_written(self, test_db):
        with test_db.get_session() as session:
            assert test_db.update_article_content(session, "no_such_article", "text", "success") is False


@requires_postgres
class TestCollectionRun:
    """Tests for collection run tracking."""

    def test_create_collection_run(self, test_db):
        """Should create a new collection run with its source and mode."""
        with test_db.get_session() as session:
            run = test_db.create_collection_run(session, source="newsdata", run_mode="live")

            assert run.id is not None
            assert run.status == "running"
            assert run.started_at is not None
            assert run.source == "newsdata"
            assert run.run_mode == "live"

    def test_complete_collection_run(self, test_db):
        """Should update collection run with final statistics."""
        metrics = SourceRunMetrics()
        for _ in range(10):
            metrics.record(FetchResult(articles=[MagicMock()] * 5))

        with test_db.get_session() as session:
            run = test_db.create_collection_run(session, source="gdelt", run_mode="live")
            run_id = run.id

        with test_db.get_session() as session:
            run = session.get(CollectionRun, run_id)
            test_db.complete_collection_run(
                session,
                run,
                metrics=metrics,
                articles_fetched=50,
                articles_duplicates=5,
                articles_scraped=45,
                articles_scrape_failed=3,
                status="success",
            )

        with test_db.get_session() as session:
            run = session.get(CollectionRun, run_id)

            assert run.api_calls_made == 10
            assert run.articles_fetched == 50
            assert run.articles_duplicates == 5
            assert run.articles_scraped == 45
            assert run.articles_scrape_failed == 3
            assert run.status == "success"
            assert run.completed_at is not None


def _write_run(test_db, source, metrics, run_mode="live", **counts):
    """Create and complete one run through the database API; return its id."""
    with test_db.get_session() as session:
        run_id = test_db.create_collection_run(session, source=source, run_mode=run_mode).id
    with test_db.get_session() as session:
        test_db.complete_collection_run(
            session,
            session.get(CollectionRun, run_id),
            metrics=metrics,
            articles_fetched=counts.get("articles_fetched", 0),
            articles_duplicates=0,
            articles_scraped=counts.get("articles_scraped", 0),
            articles_scrape_failed=0,
            status=counts.get("status", "success"),
        )
    return run_id


@requires_postgres
class TestSourceRunRecord:
    """#391 AC1/AC2/AC5: each run's record, written and read back, with its own unit."""

    def test_a_newsdata_run(self, test_db):
        metrics = SourceRunMetrics()
        metrics.record(FetchResult(articles=[MagicMock(), MagicMock()], retried=True))
        metrics.record(FetchResult(failure=FetchFailure.TRANSPORT, retried=True))
        metrics.record(FetchResult(failure=FetchFailure.RATE_LIMITED))
        metrics.record(FetchResult(articles=[MagicMock()], unparseable=1))

        run_id = _write_run(test_db, "newsdata", metrics, articles_fetched=2)

        with test_db.get_session() as session:
            run = session.get(CollectionRun, run_id)
            assert run.source == "newsdata"
            assert run.run_mode == "live"
            assert fetch_unit(run.source) == "call"
            assert run.api_calls_made == 4
            assert run.fetches_attempted == 4
            assert run.fetches_succeeded == 2
            assert run.fetch_failures == {"transport": 1, "rate_limited": 1}
            assert run.fetches_retried == 2
            assert run.retries_recovered == 1
            assert run.articles_returned == 3
            assert run.articles_unparseable == 1
            assert run.articles_dropped == {}
            assert run.articles_fetched == 2
            assert run.started_at.tzinfo is not None
            assert run.completed_at.tzinfo is not None

    def test_a_gkg_run_faked_from_parsed_files(self, test_db):
        """A GKG run's metrics, built from parsed files, written and read back through the Database API."""
        good = gkg_zip(row(), row(url="https://www.example.com/a", title="Rain expected"), row(collection="2"))
        unreadable = b"not a zip"
        metrics = SourceRunMetrics()
        metrics.record(parse_gkg_file(good, hashlib.md5(good).hexdigest()))
        metrics.record(parse_gkg_file(good, "0" * 32))
        metrics.record(parse_gkg_file(unreadable, hashlib.md5(unreadable).hexdigest()))

        run_id = _write_run(test_db, GKG_SOURCE, metrics, run_mode="backfill", articles_fetched=1)

        with test_db.get_session() as session:
            run = session.get(CollectionRun, run_id)
            assert run.source == "gdelt_gkg"
            assert run.run_mode == "backfill"
            assert fetch_unit(run.source) == "file"
            assert run.api_calls_made is None
            assert run.fetches_attempted == 3
            assert run.fetches_succeeded == 1
            assert run.fetch_failures == {"checksum": 1, "parse": 1}
            assert run.articles_returned == 1
            assert run.articles_dropped == {"no_brand": 1, "non_web": 1}
            assert run.fetches_retried == 0

    def test_a_run_never_completed_has_its_source_and_no_counts(self, test_db):
        with test_db.get_session() as session:
            run_id = test_db.create_collection_run(session, source="gdelt", run_mode="live").id

        with test_db.get_session() as session:
            run = session.get(CollectionRun, run_id)
            assert run.source == "gdelt"
            assert run.run_mode == "live"
            assert run.status == "running"
            # Every count column 010 adds stays NULL (not recorded) until the run completes: no
            # default on the model or in the database (D075 §4)
            for column in MIGRATION_010_COUNT_COLUMNS:
                assert getattr(run, column) is None, column


# The count columns migration 010 adds (source and run_mode are written when a run is created)
MIGRATION_010_COUNT_COLUMNS = [
    "fetches_attempted",
    "fetches_succeeded",
    "fetch_failures",
    "fetches_retried",
    "retries_recovered",
    "articles_returned",
    "articles_unparseable",
    "articles_dropped",
]

MIGRATION_010 = Path(__file__).resolve().parent.parent / "migrations" / "010_collection_run_source_metrics.sql"

# collection_runs as it stood before migration 010, frozen as literal DDL (not built from the
# model, so a column the model gains and 010 does not add makes the comparison fail).
# {started_at} is the type started_at had: naive on a table older than the model's
# DateTime(timezone=True), aware on one create_all built from that model.
PRE_010_DDL = """
CREATE TABLE collection_runs (
    id UUID NOT NULL,
    started_at {started_at} NOT NULL,
    completed_at TIMESTAMP WITHOUT TIME ZONE,
    api_calls_made INTEGER,
    articles_fetched INTEGER,
    articles_duplicates INTEGER,
    articles_scraped INTEGER,
    articles_scrape_failed INTEGER,
    status VARCHAR(20),
    error_message TEXT,
    notes TEXT,
    PRIMARY KEY (id)
)
"""

# Values written as UTC wall time into the naive columns
STORED_STARTED = "2026-12-01 06:00:00"
STORED_COMPLETED = "2026-12-01 06:05:00"
STARTED_UTC = datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc)
COMPLETED_UTC = datetime(2026, 12, 1, 6, 5, tzinfo=timezone.utc)


def _schema_of(conn, schema):
    """collection_runs' columns and indexes in one schema, comparable across schemas."""
    columns = conn.execute(
        text(
            "SELECT column_name, data_type, character_maximum_length, is_nullable, column_default "
            "FROM information_schema.columns WHERE table_schema = :s AND table_name = 'collection_runs' "
            "ORDER BY column_name"
        ),
        {"s": schema},
    ).fetchall()
    indexes = conn.execute(
        text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = :s AND tablename = 'collection_runs'"),
        {"s": schema},
    ).fetchall()
    return columns, sorted((name, definition.replace(f"{schema}.", "")) for name, definition in indexes)


def _apply_migration_010(conn):
    """Run 010's text as psql would; psycopg2 interpolates nothing when no parameters are passed,
    so the migration's format() placeholders reach the server as written."""
    conn.connection.cursor().execute(MIGRATION_010.read_text())


@requires_postgres
class TestMigration010MatchesTheModel:
    """#391 AC1: migration 010 over the frozen pre-010 table builds what create_all builds, and
    reads stored timestamps as UTC under a session that is not UTC (D075 §12)."""

    @pytest.mark.parametrize(
        "started_at_type",
        ["TIMESTAMP WITHOUT TIME ZONE", "TIMESTAMP WITH TIME ZONE"],
        ids=["both-naive", "started-aware"],
    )
    def test_migrated_schema_equals_create_all(self, test_db, started_at_type):
        with test_db.engine.begin() as conn:
            for schema in ("t391_migrated", "t391_model"):
                conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
                conn.execute(text(f"CREATE SCHEMA {schema}"))
            try:
                # A session whose zone is not UTC: a conversion that relied on the session's
                # zone, or re-converted an aware column, would shift the stored instants
                conn.execute(text("SET LOCAL TIME ZONE 'America/Los_Angeles'"))
                conn.execute(text("SET LOCAL search_path TO t391_model, public"))
                CollectionRun.__table__.create(conn)

                conn.execute(text("SET LOCAL search_path TO t391_migrated, public"))
                conn.execute(text(PRE_010_DDL.format(started_at=started_at_type)))
                if started_at_type == "TIMESTAMP WITH TIME ZONE":
                    # An aware column holds the instant itself
                    conn.execute(
                        text("INSERT INTO collection_runs (id, started_at, completed_at) "
                             "VALUES (gen_random_uuid(), :s, :c)"),
                        {"s": STARTED_UTC, "c": STORED_COMPLETED},
                    )
                else:
                    conn.execute(
                        text("INSERT INTO collection_runs (id, started_at, completed_at) "
                             "VALUES (gen_random_uuid(), :s, :c)"),
                        {"s": STORED_STARTED, "c": STORED_COMPLETED},
                    )

                for _ in range(2):  # applied twice, as a re-run would: the second changes nothing
                    _apply_migration_010(conn)
                    started, completed, source = conn.execute(
                        text("SELECT started_at, completed_at, source FROM collection_runs")
                    ).one()
                    assert started == STARTED_UTC
                    assert completed == COMPLETED_UTC
                    assert source is None

                assert _schema_of(conn, "t391_migrated") == _schema_of(conn, "t391_model")
            finally:
                conn.execute(text("SET LOCAL search_path TO public"))
                for schema in ("t391_migrated", "t391_model"):
                    conn.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))

    @pytest.mark.parametrize(
        "completed_at_ddl",
        ["    completed_at TIMESTAMP(3) WITHOUT TIME ZONE,\n", ""],
        ids=["unmatched-type", "missing-column"],
    )
    def test_a_timestamp_column_not_left_aware_fails_the_migration(self, test_db, completed_at_ddl):
        """A type the conversion does not match (timestamp(3) without time zone) is skipped by it,
        and a missing column is never converted: the post-condition refuses both."""
        ddl = PRE_010_DDL.format(started_at="TIMESTAMP WITHOUT TIME ZONE").replace(
            "    completed_at TIMESTAMP WITHOUT TIME ZONE,\n", completed_at_ddl
        )
        assert ("completed_at" in ddl) == bool(completed_at_ddl)
        with test_db.engine.connect() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS t391_precision CASCADE"))
            conn.execute(text("CREATE SCHEMA t391_precision"))
            conn.commit()
            try:
                with conn.begin():
                    conn.execute(text("SET LOCAL search_path TO t391_precision, public"))
                    conn.execute(text(ddl))
                    with pytest.raises(Exception, match="must be timestamp with time zone after migration 010"):
                        _apply_migration_010(conn)
            finally:
                conn.execute(text("DROP SCHEMA IF EXISTS t391_precision CASCADE"))
                conn.commit()


@requires_postgres
class TestDailyLabelingCollectionCount:
    """#391 AC4: daily_labeling's 24-hour count counts runs, one row per run, whatever the source."""

    def test_counts_each_run_in_the_last_24_hours(self, test_db):
        from src.agent.workflows import daily_labeling

        with test_db.get_session() as session:
            session.query(CollectionRun).delete()

        metrics = SourceRunMetrics()
        metrics.record(FetchResult())
        recent_newsdata = _write_run(test_db, "newsdata", metrics, articles_fetched=3, articles_scraped=2)
        recent_gkg = _write_run(test_db, GKG_SOURCE, metrics, articles_fetched=4)
        old = _write_run(test_db, "gdelt", metrics, articles_fetched=100)
        with test_db.get_session() as session:
            session.get(CollectionRun, old).started_at = datetime.now(timezone.utc) - timedelta(hours=30)

        with patch.object(daily_labeling, "db", test_db):
            stats = daily_labeling.check_collection_status(MagicMock(), {})

        assert recent_newsdata and recent_gkg
        assert stats["collection_runs_24h"] == 2
        assert stats["articles_fetched_24h"] == 7
        assert stats["articles_scraped_24h"] == 2


@requires_postgres
class TestArticleCounts:
    """Tests for article count queries."""

    def test_get_article_count(self, test_db):
        """Should return total article count."""
        with test_db.get_session() as session:
            for i in range(3):
                article_data = ArticleData(
                    article_id=f"article_{i}",
                    title=f"Article {i}",
                    url=f"https://example.com/{i}",
                )
                test_db.upsert_article(session, article_data)

        with test_db.get_session() as session:
            count = test_db.get_article_count(session)

            assert count == 3

    def test_get_scraped_article_count(self, test_db):
        """Should return count of successfully scraped articles."""
        with test_db.get_session() as session:
            for i in range(3):
                article_data = ArticleData(
                    article_id=f"article_{i}",
                    title=f"Article {i}",
                    url=f"https://example.com/{i}",
                )
                article, _ = test_db.upsert_article(session, article_data)
                if i < 2:  # Mark first 2 as scraped
                    article.scrape_status = "success"

        with test_db.get_session() as session:
            count = test_db.get_scraped_article_count(session)

            assert count == 2
