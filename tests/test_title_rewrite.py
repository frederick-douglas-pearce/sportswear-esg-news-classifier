"""The stored-title rewrite's dry run (#430 PR 1): the rows it would change and its collision groups."""

import os
import sys
import uuid
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.data_collection import models
from src.data_collection.provenance import HUMAN_RULINGS
from src.data_collection.text_normalize import stored_title
from src.data_collection.title_rewrite import (
    NOT_NORMALIZED,
    PADDED,
    SOURCE_GDELT_DOC,
    SOURCE_NEWSDATA,
    SOURCE_UNKNOWN,
    Group,
    GroupRow,
    Window,
    change_kinds,
    collision_groups,
    dry_run,
    label_lines,
    row_marks,
    row_source,
)

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import rewrite_stored_titles as script  # noqa: E402

NFD_TITLE = "Pokémon x Puma"  # decomposed accent: ftfy composes it (NFC)


class TestChangeKinds:
    def test_unchanged(self):
        assert change_kinds("Nike raises guidance") == ()

    def test_padded(self):
        assert change_kinds("  Nike raises guidance\n") == (PADDED,)

    def test_unicode_whitespace_is_padding(self):
        """``str.strip`` strips a no-break space, which SQL ``btrim`` would keep (#430)."""
        assert change_kinds("Nike raises guidance ") == (PADDED,)

    def test_not_normalized(self):
        assert change_kinds(NFD_TITLE) == (NOT_NORMALIZED,)
        assert stored_title(NFD_TITLE) == "Pokémon x Puma"

    def test_both(self):
        assert change_kinds(f" {NFD_TITLE}") == (NOT_NORMALIZED, PADDED)

    def test_kinds_agree_with_the_rule(self):
        for title in ("a", " a", NFD_TITLE, f"{NFD_TITLE}\t", " "):
            assert bool(change_kinds(title)) == (stored_title(title) != title), title


def test_row_source():
    assert row_source("gdelt_gkg", False, False) == "gdelt_gkg"
    assert row_source(None, True, False) == SOURCE_GDELT_DOC
    assert row_source(None, False, True) == SOURCE_NEWSDATA
    assert row_source(None, False, False) == SOURCE_UNKNOWN


def test_collision_groups_keeps_groups_of_two_or_more_in_order():
    keys = {"c": "x", "a": "x", "b": "y", "d": "z", "e": "z", "f": "z"}
    assert collision_groups(keys) == [["a", "c"], ["d", "e", "f"]]


def test_window_holds_end_inclusive_naive_or_aware():
    w = Window("window", date(2026, 12, 14), date(2026, 12, 27))
    assert w.holds(datetime(2026, 12, 14, 0, 0))
    assert w.holds(datetime(2026, 12, 27, 23, 59, 59))
    assert not w.holds(datetime(2026, 12, 28, 0, 0))
    assert not w.holds(datetime(2026, 12, 13, 23, 59))
    assert not w.holds(None)


def _row(status, guard):
    return GroupRow("id", "newsdata", None, None, status, "t", (), (), frozenset(guard), ())


def test_labels_agree_reads_labeled_rows_only():
    nike_social = {("Nike", "social")}
    assert Group((_row("labeled", nike_social), _row("labeled", nike_social)), ()).labels_agree is True
    assert Group((_row("labeled", nike_social), _row("labeled", set())), ()).labels_agree is False
    assert Group((_row("labeled", nike_social), _row("skipped", set())), ()).labels_agree is None


def test_label_lines():
    bl = SimpleNamespace(
        id=1, brand="Nike", labeled_by="claude-haiku", environmental=True, environmental_sentiment=-1,
        social=False, social_sentiment=None, governance=True, governance_sentiment=None,
        digital_transformation=False, digital_sentiment=None,
    )
    assert label_lines([bl]) == ("Nike (claude-haiku): environmental -1, governance ?",)


def test_row_marks_in_given_order():
    assert row_marks("a", {"one": {"a"}, "two": set(), "three": {"a", "b"}}) == ("one", "three")


@pytest.mark.parametrize(
    ("today", "end"),
    [
        (date(2026, 12, 28), date(2026, 12, 27)),  # Monday
        (date(2026, 12, 29), date(2026, 12, 27)),  # Tuesday, the issue's day
        (date(2026, 12, 27), date(2026, 12, 20)),  # Sunday: its own day is not yet over
    ],
)
def test_latest_issue_end(today, end):
    assert script.latest_issue_end(today) == end


def test_digest_windows():
    window, trend = script.digest_windows(date(2026, 12, 27), 14, 91)
    assert (window.start, window.end) == (date(2026, 12, 14), date(2026, 12, 27))
    assert (trend.start, trend.end) == (date(2026, 9, 28), date(2026, 12, 27))


def test_dry_run_flag_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        script.main([])
    assert exc.value.code == 2
    assert "--dry-run" in capsys.readouterr().err


requires_postgres = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="Database tests require PostgreSQL. Set RUN_DB_TESTS=1 to run.",
)


@requires_postgres
class TestDryRunDatabase:
    @pytest.fixture
    def test_db(self):
        from src.data_collection.database import Database

        # Never DATABASE_URL: it may point at production.
        database_url = os.environ.get(
            "TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5434/esg_news_test"
        )
        database = Database(database_url=database_url)
        database.init_db()
        yield database
        with database.get_session() as session:
            session.query(models.LabelEvidence).delete()
            session.query(models.BrandLabel).delete()
            session.query(models.Article).delete()

    def _article(self, session, key, title, published_at, status="labeled", *, raw=None, article_uuid=None):
        article = models.Article(
            id=article_uuid or uuid.uuid4(),
            article_id=f"titles-{key}",
            title=title,
            url=f"https://example.com/{key}",
            published_at=published_at,
            labeling_status=status,
            raw_response=raw or {"article_id": f"nd-{key}"},
        )
        session.add(article)
        session.flush()
        return article

    def _label(self, session, article, category):
        label = models.BrandLabel(
            article_id=article.id, brand="Nike", labeled_by="claude-haiku",
            **{category: True}, social_sentiment=-1 if category == "social" else None,
        )
        session.add(label)
        session.flush()
        session.add(models.LabelEvidence(brand_label_id=label.id, category=category, excerpt="x"))
        session.flush()

    def test_reports_changes_and_groups_and_writes_nothing(self, test_db):
        ruled_id = next(iter(HUMAN_RULINGS))
        in_window = datetime(2026, 12, 20, 12)
        before_trend = datetime(2026, 6, 1, 12)
        with test_db.get_session() as session:
            clean = self._article(session, "clean", "Nike cuts jobs", in_window)
            padded = self._article(session, "padded", " NIKE cuts jobs ", in_window,
                                   raw={"source": "gdelt_gkg"}, article_uuid=uuid.UUID(ruled_id))
            self._label(session, clean, "social")
            self._label(session, padded, "social")
            # An NFD title against its NFC twin, outside both windows, one labeled
            self._article(session, "nfc", "Pokémon x Puma", before_trend)
            nfd = self._article(session, "nfd", NFD_TITLE, before_trend, "skipped", raw={"seendate": "x"})
            # Changed, but collides with nothing
            lone = self._article(session, "lone", "Adidas results  ", in_window)
            self._article(session, "untouched", "Puma results", in_window)
            clean_id, nfd_id, lone_id = str(clean.id), str(nfd.id), str(lone.id)

        windows = script.digest_windows(date(2026, 12, 27), 14, 91)
        with test_db.get_session() as session:
            result = dry_run(session, windows, {"HUMAN_RULINGS": HUMAN_RULINGS, "eval case": set()})

        assert result.total == 6
        assert {r.id: r.kinds for r in result.changed} == {
            ruled_id: (PADDED,), lone_id: (PADDED,), nfd_id: (NOT_NORMALIZED,),
        }
        assert len(result.groups) == 2
        jobs = next(g for g in result.groups if "jobs" in g.rows[0].title.lower())
        pokemon = next(g for g in result.groups if g is not jobs)

        assert jobs.windows == ("window", "trend window")
        assert jobs.labeled == 2 and jobs.labels_agree is True
        marked = {r.id: r.marks for r in jobs.rows}
        assert marked == {ruled_id: ("HUMAN_RULINGS",), clean_id: ()}
        assert {r.source for r in jobs.rows} == {"gdelt_gkg", "newsdata"}
        assert any(line.startswith("Nike (claude-haiku): social -1") for r in jobs.rows for line in r.labels)

        assert pokemon.windows == ()
        assert pokemon.labeled == 1 and pokemon.labels_agree is None
        assert {r.source for r in pokemon.rows} == {"gdelt", "newsdata"}

        with test_db.get_session() as session:
            titles = {a.article_id: a.title for a in session.query(models.Article)}
        assert titles["titles-padded"] == " NIKE cuts jobs "
        assert titles["titles-nfd"] == NFD_TITLE
