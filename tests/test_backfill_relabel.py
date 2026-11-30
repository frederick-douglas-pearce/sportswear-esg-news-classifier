"""Tests for the #192 backfill (D039): the cohort, how a pass ends, and the script's refusals and cap."""

import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

from scripts import backfill_relabel as script
from scripts import export_training_data as export_script
from src.data_collection import models, provenance
from src.data_collection.provenance import (
    ARM_FAILED,
    ARM_FALSE_POSITIVE,
    ARM_JUDGED_SKIP,
    ARM_UNJUDGED,
    EXCLUDED_DETERMINISTIC,
    EXCLUDED_FAILED_IN_BACKFILL,
    EXCLUDED_HAS_JUDGMENTS,
    EXCLUDED_HUMAN,
    EXCLUDED_HUMAN_LABELS,
    EXCLUDED_INSUFFICIENT_CONTENT,
    EXCLUDED_NO_BRANDS,
    EXCLUDED_POSSIBLE_HAND_MOVE,
    EXCLUDED_SKIPPED_AFTER_BOUND,
    FP_CLASSIFIER,
    HUMAN,
    HUMAN_RULINGS,
    LLM,
    NOT_A_CANDIDATE,
    PRE_CLASSIFIER,
    RULE,
    UNATTRIBUTED,
    UNJUDGED,
    BackfillDecision,
    BackfillRow,
    backfill_arm,
    build_backfill_cohort,
    derive_label_source,
    tried_reasons,
)
from src.labeling.labeler import LabelerMismatchError, check_labeler, prompt_input_chars

UTC = timezone.utc
CUTOFF = datetime(2026, 10, 23, 13, 30, tzinfo=UTC)  # the production version's first run
BOUND = datetime(2026, 10, 28, 9, 0, tzinfo=UTC)  # the first tagged run's start
BEFORE = CUTOFF - timedelta(days=30)
BETWEEN = CUTOFF + timedelta(days=1)
AFTER = BOUND + timedelta(hours=1)
LLM_FP_REASON = "Puma: other_entity: Puma here is the animal"
FP_SKIP_REASON = "Likely false positive (low risk): probability 0.120 < threshold 0.53"
RULED_FP = next(i for i, s in HUMAN_RULINGS.items() if s == "false_positive")
RULED_SKIPPED = next(i for i, s in HUMAN_RULINGS.items() if s == "skipped")
AUTH_ERROR = "API authentication failed: Error code: 401 - invalid x-api-key"
EVERY_SKIP_REASON = sorted(models.UNJUDGED_SKIP_REASONS | models.JUDGED_SKIP_REASONS)


def decide(**overrides) -> BackfillDecision:
    """backfill_arm on an arm-U row that every check passes, with overrides."""
    kwargs = dict(
        article_id=str(uuid4()),
        labeling_status="skipped",
        labeling_error=models.SKIP_NO_ESG_CONTENT,
        source=UNJUDGED,
        skipped_at=BEFORE,
        brands=["Puma"],
        sufficient_content=True,
        has_judgments=False,
        human_labels=False,
        judged_skip_cutoff=CUTOFF,
        bound=BOUND,
    )
    kwargs.update(overrides)
    return backfill_arm(**kwargs)


FP = dict(labeling_status="false_positive", labeling_error=LLM_FP_REASON, source=LLM, skipped_at=None)
JUDGED = dict(labeling_error=models.SKIP_NO_ESG_CATEGORIES, source=LLM, skipped_at=BETWEEN)
FAILED = dict(labeling_status="failed", labeling_error=AUTH_ERROR, source=None, skipped_at=None)


class TestBackfillArm:
    @pytest.mark.parametrize("reason", sorted(provenance.LLM_REACHABLE_UNJUDGED_REASONS))
    def test_unjudged_skip_at_a_reason_a_reply_writes_or_wrote(self, reason):
        assert decide(labeling_error=reason) == BackfillDecision(ARM_UNJUDGED)

    def test_the_reachable_reasons_are_the_unjudged_ones_a_reply_writes_or_wrote(self):
        assert provenance.LLM_REACHABLE_UNJUDGED_REASONS == {
            models.SKIP_NO_ESG_CONTENT, models.SKIP_NO_SPORTSWEAR_BRAND, models.SKIP_INCOMPLETE_JUDGMENT,
        }

    @pytest.mark.parametrize("reason", [models.SKIP_INSUFFICIENT_CONTENT, models.SKIP_NO_BRANDS])
    def test_unjudged_skip_a_pipeline_check_writes_is_left_out(self, reason):
        assert decide(labeling_error=reason) == BackfillDecision(None, EXCLUDED_DETERMINISTIC)

    @pytest.mark.parametrize("source", [LLM, PRE_CLASSIFIER])
    def test_llm_decided_false_positive(self, source):
        assert decide(**{**FP, "source": source}) == BackfillDecision(ARM_FALSE_POSITIVE)

    def test_a_classifier_skip_reason_on_an_llm_sourced_negative_is_a_possible_hand_move(self):
        """Not a reply's form, so fail-closed leaves it out (D039 point 3)."""
        assert decide(**{**FP, "labeling_error": FP_SKIP_REASON}) == BackfillDecision(
            None, EXCLUDED_POSSIBLE_HAND_MOVE
        )

    @pytest.mark.parametrize("source", [FP_CLASSIFIER, RULE])
    def test_classifier_only_and_keyword_sweep_negatives_are_not_candidates(self, source):
        assert decide(**{**FP, "source": source}) == NOT_A_CANDIDATE

    @pytest.mark.parametrize(
        "reason",
        [
            None,
            "",
            *EVERY_SKIP_REASON,
            f"{models.DEDUP_REASON_PREFIX} (similar to article x)",
            "Fixed: Anta brand was a Santa substring",
            "Asics: other_entity: not this article's brand",
            "Puma - the animal",
            "Puma",  # the first part is a sent brand, with no ": " after it
            "Puma; Nike: the swoosh",
        ],
    )
    def test_a_negative_whose_reason_is_not_a_replys_form_is_a_possible_hand_move(self, reason):
        assert decide(**{**FP, "labeling_error": reason}) == BackfillDecision(
            None, EXCLUDED_POSSIBLE_HAND_MOVE
        )

    def test_a_move_from_failed_keeps_the_labelers_error_and_is_a_possible_hand_move(self):
        """Each reason the pipeline writes with `failed`, from the code that writes it."""
        from anthropic import AuthenticationError, BadRequestError
        from httpx import Request, Response

        from src.labeling.labeler import ArticleLabeler, classify_api_error

        request = Request("POST", "https://api.anthropic.com/v1/messages")
        api_errors = [
            BadRequestError("credit balance is too low", response=Response(400, request=request), body=None),
            AuthenticationError("invalid x-api-key", response=Response(401, request=request), body=None),
        ]
        labeler = ArticleLabeler(api_key="test", prompt_version="v1.12.0")
        replies = [
            SimpleNamespace(text="", input_tokens=1, output_tokens=1, stop_reason="refusal", refusal_category="cyber"),
            SimpleNamespace(text="not json", input_tokens=1, output_tokens=1, stop_reason="max_tokens", refusal_category=None),
            SimpleNamespace(text="not json", input_tokens=1, output_tokens=1, stop_reason="end_turn", refusal_category=None),
        ]
        errors = [classify_api_error(e)[1] for e in api_errors]
        for reply in replies:
            with patch.object(labeler, "_call_api_with_retry", return_value=reply):
                errors.append(labeler.label_article("Puma", "content " * 30, ["Puma"]).error)
        assert errors[2].startswith(models.FAILED_REFUSAL_PREFIX)
        assert errors[3].startswith(models.FAILED_MAX_TOKENS_PREFIX)
        assert errors[4] == "Failed to parse LLM response"
        for error in errors:
            assert decide(**{**FP, "labeling_error": error}).excluded == EXCLUDED_POSSIBLE_HAND_MOVE, error

    @pytest.mark.parametrize(
        ("reason", "brands"),
        [
            ("Puma: x; Nike: y", ["Nike", "Puma"]),
            ("puma : x", ["Puma"]),  # matched as normalize_brand matches
            (" PUMA: x", ["Puma"]),
        ],
    )
    def test_a_replys_form_for_a_sent_brand_is_selected(self, reason, brands):
        assert decide(**{**FP, "labeling_error": reason, "brands": brands}).arm == ARM_FALSE_POSITIVE

    def test_the_reason_dispose_reply_writes_is_selected(self):
        from src.labeling.disposition import dispose_reply
        from src.labeling.models import BrandAnalysis

        brands = ["Puma", "Vans"]
        disposition = dispose_reply(brands, [
            BrandAnalysis(brand=b, is_sportswear_brand=False, not_sportswear_reason="another meaning")
            for b in brands
        ])
        assert disposition.status == "false_positive"
        assert decide(**{**FP, "labeling_error": disposition.reason, "brands": brands}).arm == ARM_FALSE_POSITIVE

    def test_the_brand_key_is_normalize_brands(self):
        from src.labeling.models import normalize_brand

        for name in ("Puma", " PUMA ", "Under Armour", "ASICS"):
            assert provenance._brand_key(name) == normalize_brand(name)

    def test_dedup_prefix_is_the_text_the_pipeline_writes(self):
        assert models.DEDUP_REASON_PREFIX == "Duplicate title"

    @pytest.mark.parametrize("source", [LLM, PRE_CLASSIFIER])
    def test_judged_skip_from_the_cutoff(self, source):
        assert decide(**{**JUDGED, "source": source, "skipped_at": CUTOFF}).arm == ARM_JUDGED_SKIP
        assert decide(**{**JUDGED, "source": source, "skipped_at": CUTOFF - timedelta(microseconds=1)}) == (
            NOT_A_CANDIDATE
        )
        assert decide(**{**JUDGED, "source": source, "skipped_at": None}) == NOT_A_CANDIDATE

    def test_no_judged_skip_arm_without_a_cutoff(self):
        assert decide(**JUDGED, judged_skip_cutoff=None) == NOT_A_CANDIDATE

    def test_a_naive_skipped_at_is_utc(self):
        naive = CUTOFF.replace(tzinfo=None)
        assert decide(**{**JUDGED, "skipped_at": naive}).arm == ARM_JUDGED_SKIP
        assert decide(**{**JUDGED, "skipped_at": naive - timedelta(seconds=1)}) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("status", ["labeled", "pending", "deduplicated", "unlabelable"])
    def test_other_statuses_are_not_candidates(self, status):
        assert decide(labeling_status=status, source=LLM) == NOT_A_CANDIDATE

    def test_an_unattributed_skip_is_not_a_candidate(self):
        assert decide(labeling_error="moved by hand", source=UNATTRIBUTED) == NOT_A_CANDIDATE

    @pytest.mark.parametrize(
        "row",
        [
            # a ruling whose status has since changed derives as an ordinary source
            dict(article_id=RULED_FP),
            dict(article_id=RULED_SKIPPED, **FP),
            dict(article_id=RULED_FP, **FP),
            # a manual mark, or a ruling still in force, derives as human
            dict(**{**FP, "source": HUMAN}),
            dict(source=HUMAN),
            dict(article_id=RULED_FP, **FAILED),
        ],
    )
    def test_human_ruled_rows_are_left_out_whatever_their_status(self, row):
        assert decide(**row) == BackfillDecision(None, EXCLUDED_HUMAN)

    @pytest.mark.parametrize("arm_row", [{}, FP, JUDGED, FAILED])
    def test_each_arm_needs_no_human_label_brands_content_and_no_judgment(self, arm_row):
        assert decide(**arm_row, human_labels=True).excluded == EXCLUDED_HUMAN_LABELS
        assert decide(**arm_row, brands=[]).excluded == EXCLUDED_NO_BRANDS
        assert decide(**arm_row, sufficient_content=False).excluded == EXCLUDED_INSUFFICIENT_CONTENT
        assert decide(**arm_row, has_judgments=True).excluded == EXCLUDED_HAS_JUDGMENTS
        assert decide(**arm_row).arm is not None

    @pytest.mark.parametrize("arm_row", [{}, JUDGED])
    def test_a_skip_at_or_after_the_bound_is_not_selected(self, arm_row):
        assert decide(**{**arm_row, "skipped_at": BOUND}).excluded == EXCLUDED_SKIPPED_AFTER_BOUND
        assert decide(**{**arm_row, "skipped_at": BOUND - timedelta(microseconds=1)}).arm is not None

    def test_a_null_skipped_at_is_before_the_bound(self):
        assert decide(skipped_at=None) == BackfillDecision(ARM_UNJUDGED)

    def test_a_negative_is_not_time_bounded(self):
        """A false_positive write records no timestamp, so a stale skipped_at decides nothing."""
        assert decide(**{**FP, "skipped_at": AFTER}).arm == ARM_FALSE_POSITIVE

    @pytest.mark.parametrize("reason", [AUTH_ERROR, "Failed to parse LLM response", None])
    def test_a_failed_row_whatever_its_error(self, reason):
        assert decide(**{**FAILED, "labeling_error": reason}) == BackfillDecision(ARM_FAILED)

    def test_a_failed_row_is_not_time_bounded(self):
        assert decide(**{**FAILED, "skipped_at": AFTER}).arm == ARM_FAILED

    def test_a_failed_row_a_tagged_run_failed_with_another_reason_is_not_retried(self):
        assert decide(**FAILED, tried_reason=models.SKIP_NO_ESG_CONTENT) == BackfillDecision(
            None, EXCLUDED_FAILED_IN_BACKFILL
        )
        assert decide(**FAILED, tried_reason="Bad request (400): credit balance is too low").excluded == (
            EXCLUDED_FAILED_IN_BACKFILL
        )

    def test_a_failed_row_whose_status_a_tagged_run_kept_is_retried(self):
        assert decide(**FAILED, tried_reason=AUTH_ERROR) == BackfillDecision(ARM_FAILED)

    @pytest.mark.parametrize("arm_row", [{}, FP, JUDGED])
    def test_a_tried_reason_decides_nothing_outside_arm_x(self, arm_row):
        assert decide(**arm_row, tried_reason="something else").arm is not None


def row(status="skipped", reason=models.SKIP_NO_ESG_CONTENT, *, article_id=None, fp_action=None,
        fp_skip_reason=None, skipped_at=BEFORE, created_at=BEFORE, brands=("Puma",), chars=500):
    return BackfillRow(
        article_id=article_id or str(uuid4()),
        labeling_status=status,
        labeling_error=reason,
        fp_action=fp_action,
        fp_skip_reason=fp_skip_reason,
        skipped_at=skipped_at,
        created_at=created_at,
        brands=list(brands),
        content_chars=chars,
        sufficient_content=chars >= 100,
    )


def cohort_of(rows, judged=(), human_labeled=(), labeled=(), bound=BOUND, tried=None):
    return build_backfill_cohort(
        sorted(rows, key=lambda r: r.article_id),
        judged_ids=set(judged),
        human_label_ids=set(human_labeled),
        label_ids=set(labeled),
        judged_skip_cutoff=CUTOFF,
        bound=bound,
        tried=tried,
    )


def tried_after(cohort):
    """What the tagged runs of a pass over the cohort record: each article's prior reason."""
    return tried_reasons([{"run_config": {"prior": cohort.prior}}])


class TestBuildBackfillCohort:
    def test_selection_prior_and_report(self):
        u = row(chars=700, created_at=datetime(2026, 4, 2, tzinfo=UTC))
        f_llm = row("false_positive", LLM_FP_REASON, fp_action=models.FP_ACTION_CONTINUED_TO_LLM, skipped_at=None)
        f_pre = row("false_positive", LLM_FP_REASON, skipped_at=None)
        j = row(reason=models.SKIP_NO_ESG_CATEGORIES, skipped_at=BETWEEN)
        hand = row("false_positive", None)
        classifier_only = row(
            "false_positive", FP_SKIP_REASON, fp_action=models.FP_ACTION_SKIPPED_LLM, fp_skip_reason=FP_SKIP_REASON
        )
        # a ruling still in force derives as human through human_verified_ids
        ruled = row("false_positive", LLM_FP_REASON, article_id=RULED_FP)
        human_labeled = row()
        cohort = cohort_of(
            [u, f_llm, f_pre, j, hand, classifier_only, ruled, human_labeled],
            human_labeled=[human_labeled.article_id],
            labeled=[f_pre.article_id, human_labeled.article_id],
        )

        assert cohort.selected[ARM_UNJUDGED] == [u.article_id]
        assert cohort.selected[ARM_FALSE_POSITIVE] == sorted([f_llm.article_id, f_pre.article_id])
        assert cohort.selected[ARM_JUDGED_SKIP] == [j.article_id]
        assert cohort.ids == [u.article_id, *sorted([f_llm.article_id, f_pre.article_id]), j.article_id]
        assert cohort.prior[u.article_id] == ["skipped", models.SKIP_NO_ESG_CONTENT, ARM_UNJUDGED]
        assert cohort.prior[f_pre.article_id] == ["false_positive", LLM_FP_REASON, ARM_FALSE_POSITIVE]
        assert cohort.content_chars[u.article_id] == 700
        assert cohort.excluded == {EXCLUDED_POSSIBLE_HAND_MOVE: 1, EXCLUDED_HUMAN: 1, EXCLUDED_HUMAN_LABELS: 1}
        assert cohort.left_out == {
            hand.article_id: EXCLUDED_POSSIBLE_HAND_MOVE,
            ruled.article_id: EXCLUDED_HUMAN,
            human_labeled.article_id: EXCLUDED_HUMAN_LABELS,
        }
        assert cohort.hand_move_reasons == {"": 1}
        assert cohort.by_reason[(ARM_FALSE_POSITIVE, LLM)] == 1
        assert cohort.by_reason[(ARM_FALSE_POSITIVE, PRE_CLASSIFIER)] == 1
        assert cohort.by_reason[(ARM_UNJUDGED, models.SKIP_NO_ESG_CONTENT)] == 1
        assert cohort.by_month[(ARM_UNJUDGED, "2026-04")] == 1
        # the human-labeled article is not selected, so only f_pre counts
        assert cohort.stale_labels == 1

    def test_failed_rows_are_arm_x_with_no_label_source(self):
        long_error = "Bad request (400): Error code: 400 - " + "x" * 80
        failed = [row("failed", AUTH_ERROR, skipped_at=None), row("failed", long_error, skipped_at=None)]
        with patch.object(provenance, "derive_label_source", wraps=derive_label_source) as derive:
            cohort = cohort_of(failed)
        derive.assert_not_called()
        assert cohort.selected[ARM_FAILED] == sorted(r.article_id for r in failed)
        assert cohort.ids == cohort.selected[ARM_FAILED]
        assert cohort.prior[failed[0].article_id] == ["failed", AUTH_ERROR, ARM_FAILED]
        assert cohort.by_reason == {
            (ARM_FAILED, AUTH_ERROR[: provenance.HAND_MOVE_REASON_CHARS]): 1,
            (ARM_FAILED, long_error[: provenance.HAND_MOVE_REASON_CHARS]): 1,
        }

    def test_arm_x_comes_last(self):
        u, x = row(), row("failed", AUTH_ERROR, skipped_at=None)
        assert cohort_of([x, u]).ids == [u.article_id, x.article_id]

    def test_hand_move_reasons_are_tallied_by_their_start(self):
        long = "Fixed: " + "x" * 80
        cohort = cohort_of([row("false_positive", long, skipped_at=None) for _ in range(2)])
        assert cohort.hand_move_reasons == {long[: provenance.HAND_MOVE_REASON_CHARS]: 2}


class TestRecheckBatch:
    """Each batch is decided again before it is labeled (D039 point 5)."""

    def test_a_row_changed_since_selection_is_dropped(self):
        rows = [row() for _ in range(4)]
        cohort = cohort_of(rows)
        moved, reviewed, gone, same = (r.article_id for r in sorted(rows, key=lambda r: r.article_id))
        fresh = {r.article_id: r for r in rows}
        # a human moved one by hand, reviewed another's labels, and a third left the cohort's rows
        fresh[moved] = row("false_positive", "Fixed: not Puma", article_id=moved)
        del fresh[gone]
        fresh_cohort = cohort_of(list(fresh.values()), human_labeled=[reviewed])
        with patch.object(provenance, "_cohort_from_db", return_value=fresh_cohort) as read:
            kept, dropped = provenance.recheck_backfill_batch(MagicMock(), cohort, cohort.ids)
        assert read.call_args.kwargs == {
            "judged_skip_cutoff": CUTOFF, "bound": BOUND, "tried": {}, "ids": cohort.ids,
            "mode": provenance.MODE_BACKFILL, "production_version": None,
        }
        assert kept == [same]
        assert dropped == {moved: EXCLUDED_POSSIBLE_HAND_MOVE, reviewed: EXCLUDED_HUMAN_LABELS, gone: "changed"}

    def test_a_row_whose_reason_changed_is_dropped(self):
        original = row()
        cohort = cohort_of([original])
        changed = row(reason=models.SKIP_INCOMPLETE_JUDGMENT, article_id=original.article_id)
        with patch.object(provenance, "_cohort_from_db", return_value=cohort_of([changed])):
            assert provenance.recheck_backfill_batch(MagicMock(), cohort, cohort.ids) == (
                [], {original.article_id: "changed"}
            )


class TestOnePassEnds:
    """A pass ends because every outcome but a transient failure, a call that failed with no
    reply, or a raised exception leaves the cohort."""

    def test_only_the_transient_row_is_selected_again(self):
        ids = {k: str(uuid4()) for k in ("labeled", "judged", "unjudged", "negative", "failed", "transient")}
        before = [
            row(article_id=ids["labeled"]),
            row(article_id=ids["judged"]),
            row(article_id=ids["unjudged"], skipped_at=None),
            row("false_positive", LLM_FP_REASON, article_id=ids["negative"], skipped_at=None),
            row(article_id=ids["failed"]),
            row(article_id=ids["transient"]),
        ]
        first = cohort_of(before)
        assert sorted(first.ids) == sorted(ids.values())

        # What the pass writes. An LLM-decided outcome writes brand judgments (D038), a skip sets
        # skipped_at to the time of the write, and a transient failure writes nothing (#222)
        after = [
            row("labeled", None, article_id=ids["labeled"]),
            row(reason=models.SKIP_NO_ESG_CATEGORIES, article_id=ids["judged"], skipped_at=AFTER),
            row(article_id=ids["unjudged"], skipped_at=AFTER),
            row("false_positive", "Puma: other_entity: the animal", article_id=ids["negative"], skipped_at=None),
            row("failed", "Model declined the request: cyber", article_id=ids["failed"]),
            before[-1],
        ]
        judged = [ids["labeled"], ids["judged"], ids["negative"]]
        tried = tried_after(first)
        assert cohort_of(after, judged=judged, tried=tried).ids == [ids["transient"]]
        # The bound is what lets the still-unjudged row go: measured from a later start, it returns
        later = cohort_of(after, judged=judged, bound=AFTER + timedelta(hours=1), tried=tried)
        assert ids["unjudged"] in later.ids
        # and the tagged runs' record is what lets the row they failed go
        assert ids["failed"] in cohort_of(after, judged=judged).ids

    def test_only_the_arm_x_row_whose_status_was_kept_is_selected_again(self):
        ids = {k: str(uuid4()) for k in ("judged", "unusable", "kept")}
        first = cohort_of([row("failed", AUTH_ERROR, article_id=i, skipped_at=None) for i in ids.values()])
        assert sorted(first.ids) == sorted(ids.values())
        after = [
            row("false_positive", "Puma: other_entity: the animal", article_id=ids["judged"], skipped_at=None),
            row("failed", "Failed to parse LLM response", article_id=ids["unusable"], skipped_at=None),
            row("failed", AUTH_ERROR, article_id=ids["kept"], skipped_at=None),
        ]
        second = cohort_of(after, judged=[ids["judged"]], tried=tried_after(first))
        assert second.ids == [ids["kept"]]
        assert second.left_out[ids["unusable"]] == EXCLUDED_FAILED_IN_BACKFILL
        assert second.left_out[ids["judged"]] == EXCLUDED_HAS_JUDGMENTS

    def test_tried_reasons_keeps_each_articles_first_record(self):
        a, b = str(uuid4()), str(uuid4())
        configs = [
            None,
            {"run_tag": "192-backfill"},
            {"run_config": {"prior": {a: ["failed", AUTH_ERROR, ARM_FAILED]}}},
            {"run_config": {"prior": {a: ["failed", "later", ARM_FAILED], b: ["skipped", None, ARM_UNJUDGED]}}},
        ]
        assert tried_reasons(configs) == {a: AUTH_ERROR, b: None}

    def test_backfill_outcomes_derive_as_their_new_source(self):
        """No FP prediction is written, so a row keeps its era's source (D039 point 4)."""
        assert derive_label_source("labeled", None, None) == PRE_CLASSIFIER
        assert derive_label_source("labeled", None, models.FP_ACTION_CONTINUED_TO_LLM) == LLM
        assert derive_label_source("skipped", models.SKIP_NO_ESG_CATEGORIES, None) == PRE_CLASSIFIER
        assert derive_label_source("false_positive", LLM_FP_REASON, None) == PRE_CLASSIFIER
        assert derive_label_source("false_positive", LLM_FP_REASON, models.FP_ACTION_CONTINUED_TO_LLM) == LLM
        # an older classifier skip no longer decides the row once its reason is replaced
        assert derive_label_source(
            "false_positive", LLM_FP_REASON, models.FP_ACTION_SKIPPED_LLM, FP_SKIP_REASON
        ) == LLM
        assert derive_label_source("skipped", models.SKIP_NO_ESG_CONTENT, None) == UNJUDGED


    def test_a_skip_write_moves_skipped_at_to_the_write(self):
        """The bound ends a pass only because a skip written again refreshes skipped_at."""
        from src.labeling.database import LabelingDatabase

        stored = SimpleNamespace(
            labeling_status="skipped", labeling_error=models.SKIP_NO_ESG_CONTENT, skipped_at=BEFORE, labeled_at=None
        )
        session = MagicMock()
        session.query.return_value.filter.return_value.first.return_value = stored
        before = datetime.now(UTC)
        LabelingDatabase(MagicMock()).update_article_labeling_status(
            session, uuid4(), "skipped", models.SKIP_NO_ESG_CONTENT
        )
        assert before <= stored.skipped_at <= datetime.now(UTC)


class TestExportQueryMove:
    def test_the_export_reads_provenances_query(self):
        assert export_script.fp_export_query is provenance.fp_export_query
        assert not hasattr(script, "fp_export_query")

    @staticmethod
    def _before_the_move(session, since=None):
        """fp_export_query's body as it was in scripts/export_training_data.py."""
        from sqlalchemy import and_

        from src.data_collection.models import Article

        base_filter = Article.scrape_status == "success"
        if since:
            base_filter = and_(base_filter, Article.created_at >= since)
        latest = provenance.latest_prediction_subquery("fp")
        return (
            session.query(Article, latest.c.action_taken, latest.c.skip_reason, latest.c.created_at)
            .outerjoin(latest, latest.c.article_id == Article.id)
            .filter(base_filter)
            .filter(Article.labeling_status.in_([*provenance.FP_POSITIVE_STATUSES, provenance.FP_NEGATIVE_STATUS]))
            .order_by(Article.id)
        )

    @pytest.mark.parametrize("since", [None, BEFORE])
    def test_the_moved_query_compiles_to_the_same_sql(self, since):
        from sqlalchemy.dialects import postgresql
        from sqlalchemy.orm import Session

        def sql(query):
            return str(query.statement.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))

        session = Session()
        moved = sql(provenance.fp_export_query(session, since))
        assert moved == sql(self._before_the_move(session, since))
        assert "ORDER BY articles.id" in moved


class TestSharedLabelerHelpers:
    LABELER = dict(loaded_prompt=object(), prompt_version="v1.12.0", model="claude-haiku-5-5",
                   effort="medium", max_tokens=8000)

    def test_a_labeler_with_no_loaded_prompt_is_refused_whatever_version_it_reports(self):
        labeler = MagicMock(**{**self.LABELER, "loaded_prompt": None})
        with pytest.raises(LabelerMismatchError, match="v1.12.0"):
            check_labeler(labeler, "v1.12.0", model="claude-haiku-5-5", effort="medium")

    def test_max_tokens_is_checked_when_given(self):
        labeler = MagicMock(**{**self.LABELER, "max_tokens": 4000})
        with pytest.raises(LabelerMismatchError, match="max_tokens"):
            check_labeler(labeler, "v1.12.0", model="claude-haiku-5-5", effort="medium", max_tokens=8000)
        check_labeler(labeler, "v1.12.0", model="claude-haiku-5-5", effort="medium")

    def test_prompt_input_chars_counts_system_user_and_schema(self):
        import json

        from src.labeling.config import TARGET_SPORTSWEAR_BRANDS
        from src.labeling.prompt_manager import PromptManager

        manager = PromptManager()
        for version in ("v1.12.0", "v1.10.0"):
            loaded = manager.load_version(version)
            expected = (
                len(manager.get_formatted_system_prompt(version=version, brands=list(TARGET_SPORTSWEAR_BRANDS)))
                + len(loaded.user_prompt)
                + (len(json.dumps(loaded.reply_schema)) if loaded.reply_schema else 0)
            )
            assert prompt_input_chars(manager, version) == expected
        assert manager.load_version("v1.12.0").reply_schema  # the schema term is exercised

    def test_the_comparator_bound_is_the_shared_one(self):
        from src.evaluation import comparator
        from src.evaluation.comparator import EvalArticle, SideSettings
        from src.labeling.config import worst_case_call_cost_usd

        article = EvalArticle(article_id="a", title="t", content="x" * 333, brands=["Nike"])
        side = SideSettings(model="claude-haiku-5-5", max_tokens=8000)
        with patch.object(comparator, "worst_case_call_cost_usd", wraps=worst_case_call_cost_usd) as shared:
            figure = comparator.worst_case_call_cost(article, 4000, side)
        shared.assert_called_once_with(4000, 333, 8000, "claude-haiku-5-5")
        assert figure == worst_case_call_cost_usd(4000, 333, 8000, "claude-haiku-5-5")


# --- the script ---------------------------------------------------------------------------

RECS = {"model": "claude-haiku-5-5", "max_tokens": 8000, "effort": "medium"}
BUILD_LABELER = script.build_labeler  # the real one, before the env fixture patches it
GOOD_LABELER = dict(loaded_prompt=object(), prompt_version="v1.12.0", model="claude-haiku-5-5",
                    effort="medium", max_tokens=8000)


def tagged_run(cost=None, worst=None, completed=True, started_at=BOUND, bound=BOUND):
    return SimpleNamespace(
        id=uuid4(),
        started_at=started_at,
        completed_at=AFTER if completed else None,
        estimated_cost_usd=cost,
        config={"run_tag": script.RUN_TAG, "run_config": {
            "batch_worst_case_usd": worst, "bound": bound.isoformat() if bound else None,
        }},
    )


def stats(**counts):
    from src.labeling.pipeline import LabelingStats

    return LabelingStats(**counts)


@pytest.fixture
def env():
    """main() with no database, no API and no real labeler; each piece is a mock to assert on."""
    ids = sorted(str(uuid4()) for _ in range(10))
    cohort = provenance.BackfillCohort(judged_skip_cutoff=CUTOFF, bound=BOUND)
    cohort.selected[ARM_UNJUDGED] = ids
    for i in ids:
        cohort.prior[i] = ["skipped", models.SKIP_NO_ESG_CONTENT, ARM_UNJUDGED]
        cohort.content_chars[i] = 500
    manager = MagicMock()
    manager.get_production_version.return_value = "v1.12.0"
    manager.get_version_info.return_value = {"model_recommendations": dict(RECS)}
    labeler = MagicMock(**GOOD_LABELER)
    m = SimpleNamespace(ids=ids, cohort=cohort, manager=manager, labeler=labeler)
    with patch.object(script, "db") as m.db, \
         patch.object(script, "PromptManager", return_value=manager), \
         patch.object(script, "labeling_settings", SimpleNamespace(prompt_version=None)), \
         patch.object(script, "build_labeler", return_value=labeler) as m.build_labeler, \
         patch.object(script, "prompt_input_chars", return_value=3000) as m.prompt_input_chars, \
         patch.object(script, "worst_case_call_cost_usd", return_value=0.1) as m.worst_case, \
         patch.object(script, "first_run_started_at", return_value=CUTOFF), \
         patch.object(script, "tagged_runs", return_value=[]) as m.tagged_runs, \
         patch.object(script, "observed_cost_per_call", return_value=0.002) as m.observed, \
         patch.object(script.provenance, "select_backfill_cohort", return_value=cohort) as m.select, \
         patch.object(script.provenance, "recheck_backfill_batch",
                      side_effect=lambda session, cohort, ids: (list(ids), {})) as m.recheck, \
         patch.object(script, "backfill_report", return_value={
             "runs": 0, "transitions": {}, "content_types": {}, "failed_by_arm": {},
             "unjudged_left_out": [], "unjudged_retried": [], "failed_retried": [],
             "transitions_by_prior_type": {}, "now_labeled": [],
         }), \
         patch.object(script, "LabelingPipeline") as m.pipeline_cls:
        m.label_articles = m.pipeline_cls.return_value.label_articles
        m.label_articles.return_value = stats()
        yield m


class TestScriptRefusals:
    """Each refusal here comes before the pipeline is built, so nothing is sent to the API."""

    def assert_refused(self, env, argv=("--max-cost", "100")):
        assert script.main(list(argv)) == script.EXIT_REFUSED
        env.pipeline_cls.assert_not_called()

    @pytest.mark.parametrize(
        "argv",
        [("--limit", "0"), ("--limit", "-1"), ("--batch-size", "0")],
    )
    def test_a_limit_or_batch_size_below_one(self, env, argv):
        self.assert_refused(env, argv=("--max-cost", "100", *argv))
        env.select.assert_not_called()

    def test_an_unfinished_tagged_run_without_a_worst_case(self, env):
        env.tagged_runs.return_value = [tagged_run(completed=False)]
        self.assert_refused(env)

    def test_a_tagged_run_without_a_bound(self, env):
        env.tagged_runs.return_value = [tagged_run(cost=0.0, bound=None)]
        self.assert_refused(env)

    def test_a_labeler_that_cannot_be_built(self, env):
        """A missing API key raises ValueError in ArticleLabeler: a refusal, not exit 1."""
        env.build_labeler.side_effect = BUILD_LABELER
        with patch.object(script, "ArticleLabeler", side_effect=ValueError("ANTHROPIC_API_KEY is required")):
            self.assert_refused(env)

    @pytest.mark.parametrize(
        "labeler",
        [
            {"loaded_prompt": None, "prompt_version": "legacy"},  # fell back to the hardcoded prompt
            {"prompt_version": "v1.10.0"},
            {"model": "claude-haiku-4-5-20251001"},
            {"effort": "low"},
            {"max_tokens": 4000},
        ],
    )
    def test_a_labeler_unlike_the_registry_entry(self, env, labeler):
        for name, value in labeler.items():
            setattr(env.labeler, name, value)
        self.assert_refused(env)

    def test_a_configured_version_that_is_not_production(self, env):
        with patch.object(script, "labeling_settings", SimpleNamespace(prompt_version="v1.11.0")):
            self.assert_refused(env)
        env.build_labeler.assert_not_called()

    @pytest.mark.parametrize("missing", [None, "model", "max_tokens"])
    def test_a_registry_entry_without_recommendations(self, env, missing):
        recs = {} if missing is None else {k: v for k, v in RECS.items() if k != missing}
        env.manager.get_version_info.return_value = {"model_recommendations": recs}
        self.assert_refused(env)

    def test_the_labeler_is_built_for_the_production_version(self, env):
        assert script.main(["--max-cost", "100"]) == script.EXIT_DONE
        env.build_labeler.assert_called_once_with("v1.12.0")
        env.prompt_input_chars.assert_called_once_with(env.manager, "v1.12.0")

    def test_a_run_needs_max_cost(self, env):
        self.assert_refused(env, argv=())

    def test_the_first_batch_over_the_cap(self, env):
        # the first batch is all 10 articles, at 0.1 each
        self.assert_refused(env, argv=("--max-cost", "0.99"))

    def test_spend_so_far_counts_toward_the_first_batch(self, env):
        env.tagged_runs.return_value = [tagged_run(cost=1.0)]
        self.assert_refused(env, argv=("--max-cost", "1.99"))
        assert script.main(["--max-cost", "2.01"]) == script.EXIT_DONE

    def test_an_observed_cost_over_the_bound(self, env):
        env.observed.return_value = 0.11
        self.assert_refused(env, argv=("--dry-run",))


class TestScriptRun:
    def test_dry_run_makes_no_call_and_no_write(self, env):
        assert script.main(["--dry-run", "--max-cost", "100"]) == script.EXIT_DONE
        env.pipeline_cls.assert_not_called()
        env.select.assert_called_once()

    def test_each_articles_worst_case_uses_its_content_and_the_registry_settings(self, env):
        env.cohort.content_chars[env.ids[0]] = 1234
        script.main(["--dry-run"])
        calls = env.worst_case.call_args_list
        assert len(calls) == len(env.ids)
        assert calls[0].args == (3000, 1234, 8000, "claude-haiku-5-5")
        assert {c.args for c in calls[1:]} == {(3000, 500, 8000, "claude-haiku-5-5")}

    def test_each_batch_is_labeled_through_the_bypassed_pipeline_with_its_prior_values(self, env):
        assert script.main(["--max-cost", "100", "--batch-size", "4"]) == script.EXIT_DONE
        env.pipeline_cls.assert_called_once_with(labeler=env.labeler)
        calls = env.label_articles.call_args_list
        assert [len(c.kwargs["article_ids"]) for c in calls] == [4, 4, 2]
        for c, batch in zip(calls, [env.ids[0:4], env.ids[4:8], env.ids[8:]]):
            assert c.kwargs["article_ids"] == [UUID(i) for i in batch]
            assert (c.kwargs["prefilter"], c.kwargs["dedupe_titles"]) == (False, False)
            assert c.kwargs["keep_status_without_reply"] is True
            assert c.kwargs["run_tag"] == "192-backfill"
            run_config = c.kwargs["run_config"]
            assert run_config["prior"] == {i: ["skipped", models.SKIP_NO_ESG_CONTENT, ARM_UNJUDGED] for i in batch}
            assert run_config["batch_worst_case_usd"] == pytest.approx(0.1 * len(batch))
            assert run_config["bound"] == BOUND.isoformat()
            assert run_config["judged_skip_cutoff"] == CUTOFF.isoformat()
            assert run_config["dropped"] == {}
        assert [c.args[2] for c in env.recheck.call_args_list] == [env.ids[0:4], env.ids[4:8], env.ids[8:]]

    def test_a_row_the_recheck_drops_is_not_labeled_and_is_recorded(self, env):
        dropped = {env.ids[1]: "changed"}
        env.recheck.side_effect = lambda session, cohort, ids: (
            [i for i in ids if i not in dropped], {i: w for i, w in dropped.items() if i in ids}
        )
        assert script.main(["--max-cost", "100", "--batch-size", "4"]) == script.EXIT_DONE
        first = env.label_articles.call_args_list[0].kwargs
        assert first["article_ids"] == [UUID(i) for i in (env.ids[0], env.ids[2], env.ids[3])]
        assert first["run_config"]["dropped"] == dropped
        assert env.ids[1] not in first["run_config"]["prior"]
        assert first["run_config"]["batch_worst_case_usd"] == pytest.approx(0.3)

    def test_an_empty_cohort_has_nothing_to_relabel(self, env, capsys):
        env.cohort.selected[ARM_UNJUDGED] = []
        assert script.main(["--max-cost", "100"]) == script.EXIT_DONE
        env.pipeline_cls.assert_not_called()
        assert "Nothing to relabel" in capsys.readouterr().out

    def test_a_batch_the_recheck_empties_is_not_run(self, env):
        env.recheck.side_effect = lambda session, cohort, ids: ([], {i: "changed" for i in ids})
        assert script.main(["--max-cost", "100"]) == script.EXIT_DONE
        env.label_articles.assert_not_called()

    def test_a_batch_left_by_an_error_that_is_not_transient_stops_the_invocation(self, env):
        env.label_articles.return_value = stats(
            articles_left_pending=4, articles_left_non_transient=4, errors_by_type={"api_error": 4},
            errors=["Article x [api_error]: Bad request (400): credit balance is too low"],
        )
        assert script.main(["--max-cost", "100", "--batch-size", "4"]) == script.EXIT_ABORTED
        assert env.label_articles.call_count == 1

    def test_a_transient_failure_does_not_stop_the_invocation(self, env):
        env.label_articles.return_value = stats(articles_left_pending=4, errors_by_type={"rate_limit": 4})
        assert script.main(["--max-cost", "100", "--batch-size", "4"]) == script.EXIT_DONE
        assert env.label_articles.call_count == 3

    def test_the_exit_codes_are_distinct_and_leave_1_to_an_uncaught_error(self):
        codes = [script.EXIT_DONE, script.EXIT_REFUSED, script.EXIT_STOPPED_AT_CAP, script.EXIT_ABORTED]
        assert codes == [0, 2, 3, 4]

    def test_limit(self, env):
        script.main(["--max-cost", "100", "--limit", "3"])
        assert [c.kwargs["article_ids"] for c in env.label_articles.call_args_list] == [
            [UUID(i) for i in env.ids[:3]]
        ]

    def test_the_cap_stops_between_batches_counting_an_unfinished_run_at_its_worst_case(self, env):
        runs = []
        env.tagged_runs.side_effect = lambda *a: list(runs)

        def label(**kwargs):
            # the batch's run is cut off: no completed_at, so no recorded cost
            runs.append(tagged_run(worst=kwargs["run_config"]["batch_worst_case_usd"], completed=False))
            return stats()

        env.label_articles.side_effect = label
        # batches of 5 at 0.1 each: the second would bring the worst case to 1.0
        assert script.main(["--max-cost", "0.9", "--batch-size", "5"]) == script.EXIT_STOPPED_AT_CAP
        assert env.label_articles.call_count == 1

    def test_the_first_batch_over_the_cap_at_its_recheck_is_a_refusal(self, env):
        """Another invocation's spend can grow between main's check and the first batch."""
        env.tagged_runs.side_effect = [[], [tagged_run(cost=0.5)]]
        # main sees 0 + 1.0 <= 1.2; the first batch sees 0.5 + 1.0
        assert script.main(["--max-cost", "1.2"]) == script.EXIT_REFUSED
        env.label_articles.assert_not_called()

    def test_finished_runs_count_at_their_recorded_cost(self, env):
        runs = []
        env.tagged_runs.side_effect = lambda *a: list(runs)
        env.label_articles.side_effect = lambda **kw: runs.append(tagged_run(cost=0.05)) or stats()
        assert script.main(["--max-cost", "0.65", "--batch-size", "5"]) == script.EXIT_DONE
        assert env.label_articles.call_count == 2

    def test_the_bound_is_the_one_the_first_tagged_run_recorded(self, env):
        # the first run started after the bound it recorded (the cohort took time to build), and
        # a later run recorded another
        first = tagged_run(cost=0.0, started_at=BOUND + timedelta(minutes=5), bound=BOUND)
        later = tagged_run(cost=0.0, started_at=AFTER, bound=AFTER)
        env.tagged_runs.return_value = [first, later]
        script.main(["--dry-run"])
        assert env.select.call_args.kwargs == {
            "judged_skip_cutoff": CUTOFF, "bound": BOUND, "tried": {},
            "mode": provenance.MODE_BACKFILL, "production_version": "v1.12.0",
        }

    def test_the_cohort_is_selected_with_what_the_tagged_runs_tried(self, env):
        run = tagged_run(cost=0.1)
        run.config["run_config"]["prior"] = {"a": ["failed", AUTH_ERROR, ARM_FAILED]}
        env.tagged_runs.return_value = [run]
        assert script.main(["--dry-run"]) == script.EXIT_DONE
        assert env.select.call_args.kwargs["tried"] == {"a": AUTH_ERROR}

    def test_without_a_tagged_run_the_bound_is_this_invocations_start(self, env):
        before = datetime.now(UTC)
        script.main(["--dry-run"])
        bound = env.select.call_args.kwargs["bound"]
        assert before <= bound <= datetime.now(UTC)


class TestSpendOf:
    def test_an_unfinished_run_without_a_recorded_worst_case_is_refused(self):
        with pytest.raises(script.BackfillRefused, match="unfinished"):
            script.spend_of([tagged_run(completed=False)])

    def test_sum(self):
        spend = script.spend_of([tagged_run(cost=0.25), tagged_run(worst=0.5, completed=False), tagged_run()])
        assert spend.usd == pytest.approx(0.75)
        assert [w for _, w in spend.unfinished] == [0.5]

    def test_tagged_runs_are_read_in_start_order(self):
        # The bound is the first tagged run's, so the order is the query's, not the heap's
        from sqlalchemy.dialects import postgresql
        from sqlalchemy.orm import Query, Session

        queries = []
        with patch.object(Query, "all", lambda query: queries.append(query) or []):
            script.tagged_runs(Session())
        sql = " ".join(str(queries[0].statement.compile(dialect=postgresql.dialect())).split())
        assert sql.endswith("ORDER BY labeling_runs.started_at")


# --- against PostgreSQL -----------------------------------------------------------------------

requires_postgres = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="Database tests require PostgreSQL. Set RUN_DB_TESTS=1 to run.",
)


@requires_postgres
class TestAgainstPostgres:
    @pytest.fixture
    def database(self):
        from src.data_collection.database import Database

        # Never DATABASE_URL: it may point at production
        database = Database(
            database_url=os.environ.get(
                "TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5434/esg_news_test"
            )
        )
        database.init_db()
        created = SimpleNamespace(articles=[], runs=[])
        yield database, created
        with database.get_session() as session:
            session.query(models.BrandJudgment).filter(
                models.BrandJudgment.labeling_run_id.in_(created.runs)
            ).delete(synchronize_session=False)
            session.query(models.Article).filter(models.Article.id.in_(created.articles)).delete(
                synchronize_session=False
            )
            session.query(models.LabelingRun).filter(models.LabelingRun.id.in_(created.runs)).delete(
                synchronize_session=False
            )

    def _article(self, session, created, status, reason, *, skipped_at=None, scrape="success",
                 brands=("Puma",), content="content " * 30):
        article = models.Article(
            article_id=f"backfill-{uuid4()}", url=f"https://example.com/{uuid4()}", title=f"backfill test {uuid4()}",
            full_content=content, brands_mentioned=list(brands), scrape_status=scrape,
            labeling_status=status, labeling_error=reason, skipped_at=skipped_at,
        )
        session.add(article)
        session.flush()
        created.articles.append(article.id)
        return article

    def _run(self, session, created, **fields):
        run = models.LabelingRun(**fields)
        session.add(run)
        session.flush()
        created.runs.append(run.id)
        return run

    def test_the_real_cohort_query(self, database):
        db, created = database
        with db.get_session() as session:
            u = self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, skipped_at=BEFORE)
            f = self._article(session, created, "false_positive", LLM_FP_REASON)
            session.add(models.ClassifierPrediction(
                article_id=f.id, classifier_type="fp", probability=0.9, prediction=True, threshold_used=0.5,
                action_taken=models.FP_ACTION_CONTINUED_TO_LLM,
            ))
            hand = self._article(session, created, "false_positive", models.SKIP_NO_ESG_CONTENT)
            from_failed = self._article(session, created, "false_positive", "Failed to parse LLM response")
            j = self._article(session, created, "skipped", models.SKIP_NO_ESG_CATEGORIES, skipped_at=BETWEEN)
            judged = self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, skipped_at=BEFORE)
            run = self._run(session, created, prompt_version="v1.12.0")
            session.add(models.BrandJudgment(
                article_id=judged.id, labeling_run_id=run.id, brand="Puma", content_type="mention_only",
                reasoning="r", gated_categories=[], prompt_version="v1.12.0", model="claude-haiku-5-5",
            ))
            reviewed = self._article(session, created, "false_positive", LLM_FP_REASON)
            session.add(models.BrandLabel(article_id=reviewed.id, brand="Puma", labeled_by="claude-sonnet",
                                          human_reviewed=True))
            stale = self._article(session, created, "false_positive", LLM_FP_REASON)
            session.add(models.BrandLabel(article_id=stale.id, brand="Puma", labeled_by="claude-sonnet"))
            short = self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, content="short")
            late = self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, skipped_at=AFTER)
            unscraped = self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, scrape="failed")
            x = self._article(session, created, "failed", AUTH_ERROR)
            failed_in_backfill = self._article(session, created, "failed", "Failed to parse LLM response")
            session.commit()

            cohort = provenance.select_backfill_cohort(
                session, judged_skip_cutoff=CUTOFF, bound=BOUND,
                tried={str(failed_in_backfill.id): models.SKIP_NO_ESG_CONTENT},
            )
            ids = {name: str(a.id) for name, a in {
                "u": u, "f": f, "j": j, "stale": stale, "hand": hand, "from_failed": from_failed,
                "judged": judged, "reviewed": reviewed, "short": short, "late": late,
                "unscraped": unscraped, "x": x, "failed_in_backfill": failed_in_backfill,
            }.items()}

        ours = {str(i) for i in created.articles}
        selected = {arm: [i for i in arm_ids if i in ours] for arm, arm_ids in cohort.selected.items()}
        assert selected == {
            ARM_UNJUDGED: [ids["u"]],
            ARM_FALSE_POSITIVE: sorted([ids["f"], ids["stale"]]),
            ARM_JUDGED_SKIP: [ids["j"]],
            ARM_FAILED: [ids["x"]],
        }
        for name in ("hand", "from_failed", "judged", "reviewed", "short", "late", "unscraped",
                     "failed_in_backfill"):
            assert ids[name] not in cohort.prior
        assert cohort.left_out[ids["failed_in_backfill"]] == EXCLUDED_FAILED_IN_BACKFILL
        assert {cohort.left_out[ids[n]] for n in ("hand", "from_failed")} == {EXCLUDED_POSSIBLE_HAND_MOVE}
        assert cohort.left_out[ids["judged"]] == EXCLUDED_HAS_JUDGMENTS
        assert cohort.left_out[ids["reviewed"]] == EXCLUDED_HUMAN_LABELS
        assert cohort.left_out[ids["short"]] == EXCLUDED_INSUFFICIENT_CONTENT
        assert cohort.left_out[ids["late"]] == EXCLUDED_SKIPPED_AFTER_BOUND
        assert cohort.content_chars[ids["u"]] == len("content " * 30)
        assert cohort.excluded[provenance.EXCLUDED_NOT_SCRAPED] >= 1
        assert cohort.stale_labels >= 1

    def test_the_recheck_reads_the_batchs_rows_again(self, database):
        db, created = database
        with db.get_session() as session:
            moved, reviewed, same = (
                self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, skipped_at=BEFORE)
                for _ in range(3)
            )
            session.commit()
            ids = sorted(str(a.id) for a in (moved, reviewed, same))
            cohort = provenance.select_backfill_cohort(session, judged_skip_cutoff=CUTOFF, bound=BOUND)
            assert all(i in cohort.prior for i in ids)

            # during the run, a human moves one by hand and reviews another's labels
            moved.labeling_status, moved.labeling_error = "false_positive", "Fixed: not the brand"
            session.add(models.BrandLabel(article_id=reviewed.id, brand="Puma", labeled_by="human"))
            session.commit()
            kept, dropped = provenance.recheck_backfill_batch(session, cohort, ids)
            names = {str(moved.id): "moved", str(reviewed.id): "reviewed", str(same.id): "same"}

        assert [names[i] for i in kept] == ["same"]
        assert {names[i]: why for i, why in dropped.items()} == {
            "moved": EXCLUDED_POSSIBLE_HAND_MOVE, "reviewed": EXCLUDED_HUMAN_LABELS,
        }

    def test_tagged_run_queries_and_the_report(self, database):
        db, created = database
        # a version no other test's runs use, so every run under it is ours
        version = f"vt-{uuid4().hex[:12]}"
        model = "claude-haiku-5-5"
        with db.get_session() as session:
            settings = script.RunSettings(version, model, "medium", 8000)
            untagged = self._run(
                session, created, prompt_version=version, started_at=CUTOFF, completed_at=CUTOFF,
                llm_calls_made=4, estimated_cost_usd=0.008, config={"model": model},
            )
            # None of these may set the cutoff or the observed cost: a tagged run that started
            # first, an unfinished untagged run, and an untagged run on another model
            self._run(
                session, created, prompt_version=version, started_at=BEFORE, completed_at=BEFORE,
                llm_calls_made=1, estimated_cost_usd=9.0, config={"model": model, "run_tag": "another-tag"},
            )
            self._run(
                session, created, prompt_version=version, started_at=BETWEEN,
                llm_calls_made=1, estimated_cost_usd=7.0, config={"model": model},
            )
            self._run(
                session, created, prompt_version=version, started_at=BETWEEN, completed_at=BETWEEN,
                llm_calls_made=1, estimated_cost_usd=5.0, config={"model": "claude-haiku-4-5-20251001"},
            )
            u = self._article(session, created, "skipped", models.SKIP_NO_ESG_CATEGORIES, skipped_at=AFTER)
            f = self._article(session, created, "failed", "Model declined the request: x")
            left = self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, skipped_at=AFTER)
            retried = self._article(session, created, "skipped", models.SKIP_NO_ESG_CONTENT, skipped_at=BEFORE)
            x_kept = self._article(session, created, "failed", AUTH_ERROR)
            x_unusable = self._article(session, created, "failed", "Failed to parse LLM response")
            unjudged = ["skipped", models.SKIP_NO_ESG_CONTENT, ARM_UNJUDGED]
            failed = ["failed", AUTH_ERROR, ARM_FAILED]
            # Inserted before the run that started first, so the order is the query's. It records
            # u again with other values (moved by hand between invocations): u's first record wins
            unfinished = self._run(
                session, created, prompt_version=version, started_at=AFTER,
                config={"run_tag": script.RUN_TAG, "run_config": {
                    "batch_worst_case_usd": 0.75, "bound": BOUND.isoformat(),
                    "prior": {str(u.id): ["false_positive", LLM_FP_REASON, ARM_FALSE_POSITIVE]},
                }},
            )
            tagged = self._run(
                session, created, prompt_version=version, started_at=BOUND, completed_at=AFTER,
                llm_calls_made=2, estimated_cost_usd=0.5,
                config={"model": model, "run_tag": script.RUN_TAG, "run_config": {
                    "batch_worst_case_usd": 1.0, "bound": BOUND.isoformat(),
                    "prior": {str(u.id): unjudged, str(left.id): unjudged, str(retried.id): unjudged,
                              str(f.id): ["false_positive", LLM_FP_REASON, ARM_FALSE_POSITIVE],
                              str(x_kept.id): failed, str(x_unusable.id): failed},
                }},
            )
            session.add(models.BrandJudgment(
                article_id=u.id, labeling_run_id=tagged.id, brand="Puma", content_type="product",
                reasoning="r", gated_categories=[], prompt_version="v1.12.0", model="claude-haiku-5-5",
            ))
            session.commit()

            runs = [r for r in script.tagged_runs(session) if r.id in created.runs]
            assert [r.id for r in runs] == [tagged.id, unfinished.id]
            assert script.spend_of(runs).usd == pytest.approx(1.25)
            assert script.stored_bound(runs) == BOUND
            assert script.first_run_started_at(session, version) == untagged.started_at
            assert script.observed_cost_per_call(session, settings) == pytest.approx(0.008 / 4)

            with patch.object(script, "tagged_runs", return_value=runs):
                report = script.backfill_report(session)
            left_id, retried_id, x_kept_id = str(left.id), str(retried.id), str(x_kept.id)
        assert report["transitions"] == {
            (ARM_UNJUDGED, "skipped", "skipped", PRE_CLASSIFIER): 1,
            (ARM_UNJUDGED, "skipped", "skipped", UNJUDGED): 2,
            (ARM_FALSE_POSITIVE, "false_positive", "failed", None): 1,
            (ARM_FAILED, "failed", "failed", None): 2,
        }
        # the row the run failed counts as failed; the row whose status it kept is retried
        assert report["failed_by_arm"] == {ARM_FALSE_POSITIVE: 1, ARM_FAILED: 1}
        assert report["failed_retried"] == [x_kept_id]
        assert report["content_types"] == {"product": 1}
        assert report["unjudged_left_out"] == [left_id]
        assert report["unjudged_retried"] == [retried_id]


# --- #245: the relabel cohort ------------------------------------------------------------------

PRODUCTION = "v1.13.0"
EARLIER = {"v1.12.0"}


def relabel(**overrides) -> BackfillDecision:
    """relabel_arm on an arm-L row (labeled before D038) that every check passes, with overrides."""
    kwargs = dict(
        article_id=str(uuid4()),
        labeling_status="labeled",
        labeling_error=None,
        source=LLM,
        brands=["Puma"],
        sufficient_content=True,
        judgment_versions=set(),
        has_labels=True,
        human_labels=False,
        production_version=PRODUCTION,
    )
    kwargs.update(overrides)
    return provenance.relabel_arm(**kwargs)


SKIP_V12 = dict(labeling_status="skipped", labeling_error=models.SKIP_NO_ESG_CATEGORIES,
                judgment_versions=EARLIER, has_labels=False)
FP_V12 = dict(labeling_status="false_positive", labeling_error=LLM_FP_REASON,
              judgment_versions=EARLIER, has_labels=False)


class TestRelabelArm:
    @pytest.mark.parametrize("versions", [set(), EARLIER])
    def test_labeled_under_an_earlier_prompt(self, versions):
        assert relabel(judgment_versions=versions) == BackfillDecision(provenance.ARM_RELABEL_LABELED)

    @pytest.mark.parametrize("overrides", [{}, SKIP_V12, FP_V12])
    def test_judged_under_the_production_version_ends_the_pass(self, overrides):
        assert relabel(**{**overrides, "judgment_versions": {PRODUCTION}}) == BackfillDecision(
            None, provenance.EXCLUDED_AT_PRODUCTION
        )

    @pytest.mark.parametrize("source", [LLM, PRE_CLASSIFIER])
    def test_a_judged_skip_and_negative(self, source):
        assert relabel(**SKIP_V12, source=source) == BackfillDecision(provenance.ARM_RELABEL_SKIPPED)
        assert relabel(**FP_V12, source=source) == BackfillDecision(provenance.ARM_RELABEL_FALSE_POSITIVE)

    def test_a_reply_written_unjudged_skip(self):
        """'Some brands not judged' is a reply's; a judgment row was written with it."""
        assert relabel(**{**SKIP_V12, "labeling_error": models.SKIP_INCOMPLETE_JUDGMENT}, source=UNJUDGED) == (
            BackfillDecision(provenance.ARM_RELABEL_SKIPPED)
        )

    @pytest.mark.parametrize("overrides", [SKIP_V12, FP_V12])
    def test_a_negative_with_no_judgment_is_192s_not_this(self, overrides):
        assert relabel(**{**overrides, "judgment_versions": set()}) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("status", ["pending", "failed", "deduplicated", "unlabelable"])
    def test_other_statuses_are_not_candidates(self, status):
        assert relabel(labeling_status=status) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("overrides", [{}, SKIP_V12, FP_V12])
    def test_a_human_ruling_or_human_source_is_left_out(self, overrides):
        assert relabel(**overrides, source=HUMAN) == BackfillDecision(None, EXCLUDED_HUMAN)
        assert relabel(**overrides, article_id=RULED_FP) == BackfillDecision(None, EXCLUDED_HUMAN)

    @pytest.mark.parametrize("overrides", [{}, SKIP_V12, FP_V12])
    def test_human_reviewed_labels_are_left_out(self, overrides):
        assert relabel(**overrides, human_labels=True) == BackfillDecision(None, EXCLUDED_HUMAN_LABELS)

    @pytest.mark.parametrize("overrides", [{"labeling_error": "moved by hand"}, {"has_labels": False}])
    def test_a_labeled_row_no_pipeline_write_explains_is_a_possible_hand_move(self, overrides):
        """A pipeline labeled write clears the reason and stores a label; fix_label.py does neither."""
        assert relabel(**overrides) == BackfillDecision(None, EXCLUDED_POSSIBLE_HAND_MOVE)

    def test_a_skip_at_a_reason_no_pipeline_writes_is_a_possible_hand_move(self):
        assert relabel(**{**SKIP_V12, "labeling_error": "checked by hand"}, source=UNATTRIBUTED) == (
            BackfillDecision(None, EXCLUDED_POSSIBLE_HAND_MOVE)
        )

    @pytest.mark.parametrize("reason", [models.SKIP_INSUFFICIENT_CONTENT, models.SKIP_NO_BRANDS])
    def test_a_skip_a_pipeline_check_writes_is_left_out(self, reason):
        assert relabel(**{**SKIP_V12, "labeling_error": reason}, source=UNJUDGED) == (
            BackfillDecision(None, EXCLUDED_DETERMINISTIC)
        )

    @pytest.mark.parametrize("source", [FP_CLASSIFIER, RULE])
    def test_a_negative_the_llm_did_not_decide_is_left_out(self, source):
        assert relabel(**FP_V12, source=source) == BackfillDecision(None, provenance.EXCLUDED_NOT_LLM_DECIDED)

    def test_a_negative_whose_reason_is_not_a_replys_form_is_a_possible_hand_move(self):
        assert relabel(**{**FP_V12, "labeling_error": "Fixed by hand"}) == BackfillDecision(
            None, EXCLUDED_POSSIBLE_HAND_MOVE
        )

    def test_no_brands_and_insufficient_content(self):
        assert relabel(brands=[]) == BackfillDecision(None, EXCLUDED_NO_BRANDS)
        assert relabel(sufficient_content=False) == BackfillDecision(None, EXCLUDED_INSUFFICIENT_CONTENT)


def relabel_cohort_of(rows, versions=None, labeled=(), human_labeled=()):
    return build_backfill_cohort(
        sorted(rows, key=lambda r: r.article_id),
        judged_ids=set(versions or {}),
        human_label_ids=set(human_labeled),
        label_ids=set(labeled),
        judged_skip_cutoff=None,
        bound=BOUND,
        mode=provenance.MODE_RELABEL,
        judgment_versions=versions or {},
        production_version=PRODUCTION,
    )


class TestRelabelCohort:
    def test_arms_run_labeled_first_and_record_the_prior_status(self):
        fp = row("false_positive", LLM_FP_REASON, article_id="0" * 8, skipped_at=None)
        skip = row(reason=models.SKIP_NO_ESG_CATEGORIES, article_id="1" * 8)
        lab = row("labeled", None, article_id="2" * 8)
        done = row("labeled", None, article_id="3" * 8)
        unjudged_fp = row("false_positive", LLM_FP_REASON, article_id="4" * 8, skipped_at=None)
        versions = {fp.article_id: EARLIER, skip.article_id: EARLIER, done.article_id: {PRODUCTION}}
        cohort = relabel_cohort_of(
            [fp, skip, lab, done, unjudged_fp], versions, labeled=[lab.article_id, done.article_id]
        )
        assert cohort.arms == provenance.RELABEL_ARMS
        assert cohort.ids == [lab.article_id, skip.article_id, fp.article_id]
        assert cohort.prior[lab.article_id] == ["labeled", None, provenance.ARM_RELABEL_LABELED]
        assert cohort.excluded == {provenance.EXCLUDED_AT_PRODUCTION: 1}
        assert cohort.stale_labels == 1

    def test_a_relabel_cohort_names_its_production_version(self):
        with pytest.raises(ValueError, match="production version"):
            build_backfill_cohort([], judged_ids=set(), human_label_ids=set(), label_ids=set(),
                                  judged_skip_cutoff=None, bound=BOUND, mode=provenance.MODE_RELABEL)

    def test_the_192_mode_is_unchanged_by_a_labeled_row(self):
        """backfill_arm never reads labeled rows, so #192's cohort and tag stay separate."""
        cohort = cohort_of([row("labeled", None)])
        assert cohort.arms == provenance.BACKFILL_ARMS and cohort.ids == []

    def test_the_recheck_keeps_the_mode(self):
        lab = row("labeled", None)
        cohort = relabel_cohort_of([lab], labeled=[lab.article_id])
        with patch.object(provenance, "_cohort_from_db", return_value=cohort) as read:
            assert provenance.recheck_backfill_batch(MagicMock(), cohort, cohort.ids) == ([lab.article_id], {})
        assert read.call_args.kwargs["mode"] == provenance.MODE_RELABEL
        assert read.call_args.kwargs["production_version"] == PRODUCTION


class TestRelabelTag:
    def test_each_mode_counts_spend_and_tags_runs_under_its_own_name(self):
        lab = row("labeled", None)
        cohort = relabel_cohort_of([lab], labeled=[lab.article_id])
        pipeline = MagicMock()
        pipeline.label_articles.return_value = SimpleNamespace(articles_left_non_transient=0)
        with patch.object(script.db, "get_session"), \
             patch.object(provenance, "recheck_backfill_batch", return_value=([lab.article_id], {})), \
             patch.object(script, "tagged_runs", return_value=[]) as runs:
            assert script.run_batches(pipeline, cohort.ids, cohort, {lab.article_id: 0.01}, 10, 1.0) == script.EXIT_DONE
        assert runs.call_args.args[1] == provenance.MODE_RELABEL
        assert pipeline.label_articles.call_args.kwargs["run_tag"] == provenance.MODE_RELABEL

    def test_the_mode_flag(self):
        assert script.parse_args([]).mode == provenance.MODE_BACKFILL
        assert script.parse_args(["--mode", "245-relabel"]).mode == provenance.MODE_RELABEL


# --- #248: the targeted relabel cohort (D046 §5) -----------------------------------------------


def relabel_248(content_types, **overrides) -> BackfillDecision:
    """relabel_248_arm on a negative judged under an earlier version that every #245 check passes."""
    kwargs = dict(
        article_id=str(uuid4()),
        source=LLM,
        brands=["Puma"],
        sufficient_content=True,
        human_labels=False,
        production_version=PRODUCTION,
        **FP_V12,
    )
    kwargs.update(overrides)
    return provenance.relabel_248_arm(content_types=set(content_types), **kwargs)


class TestRelabel248Arm:
    @pytest.mark.parametrize("types", [
        {"retail_only"}, {"mention_only"}, {"other_entity", "mention_only"}, {"other_entity", "retail_only"},
    ])
    def test_a_negative_typed_retail_only_or_mention_only_is_selected(self, types):
        assert relabel_248(types) == BackfillDecision(provenance.ARM_248_FALSE_POSITIVE)

    def test_a_negative_typed_other_entity_alone_is_not_a_candidate(self):
        """Not targeted, so not counted as an exclusion either."""
        assert relabel_248({"other_entity"}) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("types", [
        {"financial"}, {"financial", "other_entity"}, {"financial", "mention_only"}, {"financial", "retail_only"},
    ])
    def test_a_skip_typed_financial_without_business_or_product_is_selected(self, types):
        assert relabel_248(types, **SKIP_V12) == BackfillDecision(provenance.ARM_248_FINANCIAL_SKIP)

    @pytest.mark.parametrize("types", [
        {"financial", "business"}, {"financial", "product"}, {"business"}, {"product"}, {"mention_only"}, set(),
    ])
    def test_any_other_skip_is_not_a_candidate(self, types):
        assert relabel_248(types, **SKIP_V12) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("types", [{"financial"}, {"mention_only"}, {"product"}])
    def test_a_labeled_row_is_not_a_candidate(self, types):
        assert relabel_248(types, labeling_status="labeled", labeling_error=None, has_labels=True) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("overrides, types, excluded", [
        ({"source": HUMAN}, {"mention_only"}, EXCLUDED_HUMAN),
        ({"article_id": RULED_FP}, {"mention_only"}, EXCLUDED_HUMAN),
        ({"human_labels": True}, {"retail_only"}, EXCLUDED_HUMAN_LABELS),
        ({"labeling_error": "Fixed by hand"}, {"mention_only"}, EXCLUDED_POSSIBLE_HAND_MOVE),
        ({"source": FP_CLASSIFIER}, {"mention_only"}, provenance.EXCLUDED_NOT_LLM_DECIDED),
        ({"sufficient_content": False}, {"retail_only"}, EXCLUDED_INSUFFICIENT_CONTENT),
        ({**SKIP_V12, "source": HUMAN}, {"financial"}, EXCLUDED_HUMAN),
        ({**SKIP_V12, "labeling_error": "checked by hand", "source": UNATTRIBUTED}, {"financial"},
         EXCLUDED_POSSIBLE_HAND_MOVE),
    ])
    def test_relabel_arms_exclusions_hold_on_a_targeted_row(self, overrides, types, excluded):
        assert relabel_248(types, **overrides) == BackfillDecision(None, excluded)

    def test_an_untargeted_row_excluded_by_relabel_arm_is_not_counted(self):
        assert relabel_248({"other_entity"}, source=HUMAN) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("overrides, types", [
        ({}, {"mention_only"}), ({}, {"retail_only"}), (SKIP_V12, {"financial"}),
        # judged under production and now outside the classes (relabeled, or the daily run)
        ({}, {"other_entity"}), (SKIP_V12, {"business"}),
        # one relabel_arm would exclude: the production check comes first, so it is not counted
        ({"source": HUMAN}, {"mention_only"}),
    ])
    def test_a_row_judged_under_production_is_not_a_candidate_and_not_counted(self, overrides, types):
        assert relabel_248(types, **{**overrides, "judgment_versions": {PRODUCTION}}) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("types", [{"product"}, {"financial"}, {"business"}, {"product", "financial"}])
    def test_a_negative_with_only_sportswear_types_is_not_targeted(self, types):
        """A negative moved by hand that kept its earlier reply's sportswear types; even with a
        reason a hand move would fail on, it is not targeted and not counted."""
        assert relabel_248(types) == NOT_A_CANDIDATE
        assert relabel_248(types, labeling_error="Fixed by hand") == NOT_A_CANDIDATE


def cohort_248_of(rows, versions, types, labeled=(), human_labeled=()):
    return build_backfill_cohort(
        sorted(rows, key=lambda r: r.article_id),
        judged_ids=set(versions),
        human_label_ids=set(human_labeled),
        label_ids=set(labeled),
        judged_skip_cutoff=None,
        bound=BOUND,
        mode=provenance.MODE_RELABEL_248,
        judgment_versions=versions,
        production_version=PRODUCTION,
        content_types=types,
    )


class TestRelabel248Cohort:
    def test_negatives_run_first_and_only_targeted_rows_are_counted(self):
        fin = row(reason=models.SKIP_NO_ESG_CATEGORIES, article_id="0" * 8)
        neg = row("false_positive", LLM_FP_REASON, article_id="1" * 8, skipped_at=None)
        other = row("false_positive", LLM_FP_REASON, article_id="2" * 8, skipped_at=None)
        biz = row(reason=models.SKIP_NO_ESG_CATEGORIES, article_id="3" * 8)
        done = row("false_positive", LLM_FP_REASON, article_id="4" * 8, skipped_at=None)
        lab = row("labeled", None, article_id="5" * 8)
        # untargeted rows relabel_arm would exclude (human ruling; hand-move reason; human labels)
        ruled = row("false_positive", LLM_FP_REASON, article_id=RULED_FP, skipped_at=None)
        hand = row("false_positive", "Fixed by hand", article_id="6" * 8, skipped_at=None)
        reviewed = row("false_positive", LLM_FP_REASON, article_id="7" * 8, skipped_at=None)
        # targeted, and excluded by relabel_arm: counted
        held = row("false_positive", LLM_FP_REASON, article_id="8" * 8, skipped_at=None)
        rows = [fin, neg, other, biz, done, lab, ruled, hand, reviewed, held]
        versions = {r.article_id: EARLIER for r in rows} | {done.article_id: {PRODUCTION}}
        types = {
            fin.article_id: {"financial", "other_entity"}, neg.article_id: {"retail_only"},
            other.article_id: {"other_entity"}, biz.article_id: {"financial", "business"},
            done.article_id: {"mention_only"}, lab.article_id: {"financial"},
            ruled.article_id: {"other_entity"}, hand.article_id: {"product"},
            reviewed.article_id: {"other_entity"}, held.article_id: {"mention_only"},
        }
        cohort = cohort_248_of(rows, versions, types, labeled=[lab.article_id],
                               human_labeled=[reviewed.article_id, held.article_id])
        assert cohort.arms == provenance.RELABEL_248_ARMS
        assert cohort.ids == [neg.article_id, fin.article_id]
        assert cohort.prior[neg.article_id] == ["false_positive", LLM_FP_REASON, provenance.ARM_248_FALSE_POSITIVE]
        assert cohort.prior[fin.article_id] == ["skipped", models.SKIP_NO_ESG_CATEGORIES,
                                                provenance.ARM_248_FINANCIAL_SKIP]
        # selected + excluded is the targeted rows not yet judged under production: held only
        assert cohort.excluded == {EXCLUDED_HUMAN_LABELS: 1}
        assert cohort.left_out == {held.article_id: EXCLUDED_HUMAN_LABELS}
        assert cohort.prior_content_types == {
            neg.article_id: ["retail_only"], fin.article_id: ["financial", "other_entity"],
        }
        # no FP prediction: decided before the pre-filter, so the source is pre_classifier
        assert dict(cohort.by_reason) == {
            (provenance.ARM_248_FALSE_POSITIVE, "pre_classifier, typed retail_only, judged under v1.12.0"): 1,
            (provenance.ARM_248_FINANCIAL_SKIP, "pre_classifier, typed financial/other_entity, judged under v1.12.0"): 1,
        }

    def test_the_245_mode_records_no_content_types(self):
        lab = row("labeled", None)
        cohort = relabel_cohort_of([lab], labeled=[lab.article_id])
        assert cohort.prior_content_types == {}

    def test_a_248_cohort_names_its_production_version(self):
        with pytest.raises(ValueError, match="production version"):
            build_backfill_cohort([], judged_ids=set(), human_label_ids=set(), label_ids=set(),
                                  judged_skip_cutoff=None, bound=BOUND, mode=provenance.MODE_RELABEL_248)

    def test_the_recheck_keeps_the_mode(self):
        neg = row("false_positive", LLM_FP_REASON, skipped_at=None)
        cohort = cohort_248_of([neg], {neg.article_id: EARLIER}, {neg.article_id: {"mention_only"}})
        with patch.object(provenance, "_cohort_from_db", return_value=cohort) as read:
            assert provenance.recheck_backfill_batch(MagicMock(), cohort, cohort.ids) == ([neg.article_id], {})
        assert read.call_args.kwargs["mode"] == provenance.MODE_RELABEL_248


class TestRelabel248Run:
    def _cohort(self):
        neg = row("false_positive", LLM_FP_REASON, skipped_at=None)
        return neg, cohort_248_of([neg], {neg.article_id: EARLIER}, {neg.article_id: {"mention_only", "other_entity"}})

    def test_each_batch_records_prior_content_types_beside_prior_under_its_tag(self):
        neg, cohort = self._cohort()
        pipeline = MagicMock()
        pipeline.label_articles.return_value = SimpleNamespace(articles_left_non_transient=0)
        with patch.object(script.db, "get_session"), \
             patch.object(provenance, "recheck_backfill_batch", return_value=([neg.article_id], {})), \
             patch.object(script, "tagged_runs", return_value=[]) as runs:
            assert script.run_batches(pipeline, cohort.ids, cohort, {neg.article_id: 0.01}, 10, 1.0) == script.EXIT_DONE
        assert runs.call_args.args[1] == provenance.MODE_RELABEL_248
        kwargs = pipeline.label_articles.call_args.kwargs
        assert kwargs["run_tag"] == "248-relabel"
        assert kwargs["run_config"]["prior"] == {
            neg.article_id: ["false_positive", LLM_FP_REASON, provenance.ARM_248_FALSE_POSITIVE]
        }
        assert kwargs["run_config"]["prior_content_types"] == {neg.article_id: ["mention_only", "other_entity"]}

    def test_a_245_batch_records_no_content_types(self):
        lab = row("labeled", None)
        cohort = relabel_cohort_of([lab], labeled=[lab.article_id])
        pipeline = MagicMock()
        pipeline.label_articles.return_value = SimpleNamespace(articles_left_non_transient=0)
        with patch.object(script.db, "get_session"), \
             patch.object(provenance, "recheck_backfill_batch", return_value=([lab.article_id], {})), \
             patch.object(script, "tagged_runs", return_value=[]):
            script.run_batches(pipeline, cohort.ids, cohort, {lab.article_id: 0.01}, 10, 1.0)
        assert "prior_content_types" not in pipeline.label_articles.call_args.kwargs["run_config"]

    def test_the_mode_flag_and_its_end(self, capsys):
        assert script.parse_args(["--mode", "248-relabel"]).mode == provenance.MODE_RELABEL_248
        _, cohort = self._cohort()
        script.print_cohort(cohort, cohort.ids, {})
        assert f"Ends at: a brand_judgments row under {PRODUCTION}" in capsys.readouterr().out

    def test_main_passes_the_mode_to_selection_spend_and_report(self, env):
        """AC-E: the mode's own tag reaches the cohort, the spend cap's runs and the report."""
        assert script.main(["--mode", "248-relabel", "--dry-run"]) == script.EXIT_DONE
        assert env.select.call_args.kwargs["mode"] == "248-relabel"
        assert env.tagged_runs.call_args.args[1] == "248-relabel"
        with patch.object(script, "backfill_report", return_value={
            "runs": 0, "transitions": {}, "content_types": {}, "failed_by_arm": {},
            "unjudged_left_out": [], "unjudged_retried": [], "failed_retried": [],
            "transitions_by_prior_type": {}, "now_labeled": [],
        }) as report:
            assert script.main(["--mode", "248-relabel", "--report"]) == script.EXIT_DONE
        assert report.call_args.args[1] == "248-relabel"

    def test_the_report_prints_prior_types_and_every_row_now_labeled(self, capsys):
        report = {
            "runs": 1, "transitions": {}, "content_types": {}, "failed_by_arm": {},
            "unjudged_left_out": [], "unjudged_retried": [], "failed_retried": [],
            "transitions_by_prior_type": {("mention_only", "false_positive", "labeled"): 1,
                                          ("retail_only", "false_positive", "skipped"): 2},
            "now_labeled": [("abc", "false_positive", "mention_only")],
        }
        script.print_report(report, "248-relabel")
        out = capsys.readouterr().out
        assert "  retail_only: false_positive -> skipped: 2" in out
        assert "Now labeled: 1" in out
        assert "  abc (was false_positive, typed mention_only)" in out


@requires_postgres
class TestRelabel248AgainstPostgres(TestAgainstPostgres):
    """The 248 cohort, spend and report from real rows; inherits the fixtures, not the tests."""

    test_the_real_cohort_query = None
    test_the_recheck_reads_the_batchs_rows_again = None
    test_tagged_run_queries_and_the_report = None

    def _judge(self, session, run, article, *types, version="v1.13.0"):
        for i, content_type in enumerate(types):
            session.add(models.BrandJudgment(
                article_id=article.id, labeling_run_id=run.id, brand=f"Brand{i}", content_type=content_type,
                reasoning="r", gated_categories=[], prompt_version=version, model="claude-haiku-5-5",
            ))

    def test_the_real_248_cohort_spend_and_report(self, database):
        db, created = database
        production = f"vt-{uuid4().hex[:12]}"

        def not_scraped(session):
            return provenance.select_backfill_cohort(
                session, judged_skip_cutoff=None, bound=BOUND, mode=provenance.MODE_RELABEL_248,
                production_version=production,
            ).excluded[provenance.EXCLUDED_NOT_SCRAPED]

        with db.get_session() as session:
            before = not_scraped(session)
            run = self._run(session, created, prompt_version="v1.13.0")
            neg = self._article(session, created, "false_positive", LLM_FP_REASON, brands=("Puma", "Nike"))
            self._judge(session, run, neg, "other_entity", "mention_only")
            only_other = self._article(session, created, "false_positive", LLM_FP_REASON)
            self._judge(session, run, only_other, "other_entity")
            fin = self._article(session, created, "skipped", models.SKIP_NO_ESG_CATEGORIES, skipped_at=BEFORE)
            self._judge(session, run, fin, "financial")
            fin_biz = self._article(session, created, "skipped", models.SKIP_NO_ESG_CATEGORIES, skipped_at=BEFORE,
                                    brands=("Puma", "Nike"))
            self._judge(session, run, fin_biz, "financial", "business")
            unscraped_fin = self._article(session, created, "skipped", models.SKIP_NO_ESG_CATEGORIES,
                                          skipped_at=BEFORE, scrape="failed")
            self._judge(session, run, unscraped_fin, "financial")
            unscraped_other = self._article(session, created, "false_positive", LLM_FP_REASON, scrape="failed")
            self._judge(session, run, unscraped_other, "other_entity")
            unscraped_done = self._article(session, created, "false_positive", LLM_FP_REASON, scrape="failed")
            self._judge(session, run, unscraped_done, "mention_only", version=production)
            # targeted, but already judged under production (the daily run): not a candidate, not counted
            judged_done = self._article(session, created, "false_positive", LLM_FP_REASON)
            self._judge(session, run, judged_done, "mention_only", version=production)
            session.commit()

            cohort = provenance.select_backfill_cohort(
                session, judged_skip_cutoff=None, bound=BOUND, mode=provenance.MODE_RELABEL_248,
                production_version=production,
            )
            kept, dropped = provenance.recheck_backfill_batch(session, cohort, [str(neg.id), str(fin.id)])
            ours = {str(i) for i in created.articles}
            selected = {arm: [i for i in ids if i in ours] for arm, ids in cohort.selected.items()}
            neg_id, fin_id = str(neg.id), str(fin.id)
            for untargeted in (only_other, fin_biz, judged_done):
                assert str(untargeted.id) not in cohort.left_out and str(untargeted.id) not in cohort.prior

            # A 245-tagged run's spend does not count toward 248's cap, and the report reads 248's
            tagged = self._run(
                session, created, prompt_version=production, started_at=BOUND, completed_at=AFTER,
                estimated_cost_usd=0.25, config={"run_tag": "248-relabel", "run_config": {
                    "batch_worst_case_usd": 0.5, "bound": BOUND.isoformat(),
                    "prior": {neg_id: ["false_positive", LLM_FP_REASON, provenance.ARM_248_FALSE_POSITIVE],
                              fin_id: ["skipped", models.SKIP_NO_ESG_CATEGORIES, provenance.ARM_248_FINANCIAL_SKIP]},
                    "prior_content_types": {neg_id: ["mention_only", "other_entity"], fin_id: ["financial"]},
                }},
            )
            self._run(
                session, created, prompt_version=production, started_at=BOUND, completed_at=AFTER,
                estimated_cost_usd=9.0, config={"run_tag": "245-relabel", "run_config": {"batch_worst_case_usd": 9.0}},
            )
            neg.labeling_status, neg.labeling_error = "labeled", None
            fin.labeling_status, fin.labeling_error = "false_positive", "Puma: mention_only: a price move"
            # the relabel replaced the judgments: the report must read the recorded prior types
            session.query(models.BrandJudgment).filter(
                models.BrandJudgment.article_id.in_([neg.id, fin.id])
            ).delete(synchronize_session=False)
            self._judge(session, tagged, neg, "business", version=production)
            self._judge(session, tagged, fin, "mention_only", version=production)
            session.commit()
            runs = [r for r in script.tagged_runs(session, "248-relabel") if r.id in created.runs]
            assert [r.id for r in runs] == [tagged.id]
            assert script.spend_of(runs).usd == pytest.approx(0.25)
            with patch.object(script, "tagged_runs", return_value=runs):
                report = script.backfill_report(session, "248-relabel")

        assert selected == {provenance.ARM_248_FALSE_POSITIVE: [neg_id], provenance.ARM_248_FINANCIAL_SKIP: [fin_id]}
        assert cohort.prior_content_types[neg_id] == ["mention_only", "other_entity"]
        assert cohort.prior_content_types[fin_id] == ["financial"]
        assert kept == [neg_id, fin_id] and dropped == {}
        # one targeted unscraped row not yet judged under production; the untargeted one and the one
        # judged under production are not counted
        assert cohort.excluded[provenance.EXCLUDED_NOT_SCRAPED] == before + 1
        assert report["transitions_by_prior_type"] == {
            ("mention_only/other_entity", "false_positive", "labeled"): 1,
            ("financial", "skipped", "false_positive"): 1,
        }
        # only the row now labeled is listed
        assert report["now_labeled"] == [(neg_id, "false_positive", "mention_only/other_entity")]


# --- #293: the old-era unattributed skips --------------------------------------------------------

RECLASSIFIED = provenance.RECLASSIFIED_2026_01_11_REASON
OLD_ERA = datetime(2026, 1, 11, 5, 41, tzinfo=UTC)  # the batch reclassification's skipped_at
FREE_TEXT = "Product article (sale/review/release) - not ESG news content"


def relabel_293(**overrides) -> BackfillDecision:
    """relabel_293_arm on an old-era no-reason skip that every check passes, with overrides."""
    kwargs = dict(
        article_id=str(uuid4()),
        labeling_status="skipped",
        labeling_error=None,
        source=UNATTRIBUTED,
        skipped_at=OLD_ERA,
        brands=["Puma"],
        sufficient_content=True,
        has_judgments=False,
        human_labels=False,
    )
    kwargs.update(overrides)
    return provenance.relabel_293_arm(**kwargs)


def cohort_293_of(rows, judged=(), labeled=(), human_labeled=()):
    return build_backfill_cohort(
        sorted(rows, key=lambda r: r.article_id),
        judged_ids=set(judged),
        human_label_ids=set(human_labeled),
        label_ids=set(labeled),
        judged_skip_cutoff=CUTOFF,
        bound=BOUND,
        mode=provenance.MODE_RELABEL_293,
    )


class TestRelabel293Arm:
    @pytest.mark.parametrize("reason", [None, ""])
    def test_an_old_era_skip_with_no_reason(self, reason):
        assert relabel_293(labeling_error=reason) == BackfillDecision(provenance.ARM_293_NO_REASON)

    def test_the_batch_reclassification(self):
        assert relabel_293(labeling_error=RECLASSIFIED) == BackfillDecision(provenance.ARM_293_RECLASSIFIED)

    def test_the_reclassified_reason_is_unattributed(self):
        """Its rows are the issue's 187: no pipeline writes the reason, so derive_label_source
        reads it as unattributed."""
        assert derive_label_source("skipped", RECLASSIFIED, None) == UNATTRIBUTED
        assert derive_label_source("skipped", None, models.FP_ACTION_CONTINUED_TO_LLM) == UNATTRIBUTED

    def test_a_free_text_correction_is_300s_not_this(self):
        assert relabel_293(labeling_error=FREE_TEXT) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("skipped_at", [provenance.OLD_ERA_END, datetime(2026, 9, 12, tzinfo=UTC), None])
    def test_a_skip_from_the_eras_end_or_with_no_time_is_a_possible_hand_move(self, skipped_at):
        assert relabel_293(skipped_at=skipped_at) == BackfillDecision(None, EXCLUDED_POSSIBLE_HAND_MOVE)

    def test_a_naive_skipped_at_is_utc(self):
        naive = (provenance.OLD_ERA_END - timedelta(seconds=1)).replace(tzinfo=None)
        assert relabel_293(skipped_at=naive).arm == provenance.ARM_293_NO_REASON

    def test_a_judged_row_at_an_old_era_reason_is_a_possible_hand_move(self):
        assert relabel_293(has_judgments=True) == BackfillDecision(None, EXCLUDED_POSSIBLE_HAND_MOVE)

    @pytest.mark.parametrize("overrides", [
        {"article_id": RULED_SKIPPED, "source": HUMAN},
        {"article_id": RULED_SKIPPED, "labeling_error": RECLASSIFIED, "source": HUMAN},
        {"article_id": RULED_FP},  # a ruling at another status still keeps the row out
    ])
    def test_a_human_ruling_at_an_old_era_reason_is_left_out(self, overrides):
        assert relabel_293(**overrides) == BackfillDecision(None, EXCLUDED_HUMAN)

    def test_a_human_skip_at_its_marker_is_not_a_candidate(self):
        assert relabel_293(labeling_error=models.MANUAL_SKIP_REASON, source=HUMAN) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("source", [LLM, PRE_CLASSIFIER, UNJUDGED])
    def test_a_skip_a_pipeline_reason_explains_is_not_a_candidate(self, source):
        """A relabeled row's reply writes such a reason, which is how the pass ends."""
        assert relabel_293(labeling_error=models.SKIP_NO_ESG_CATEGORIES, source=source) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("status", ["labeled", "false_positive", "failed", "pending"])
    def test_other_statuses_are_not_candidates(self, status):
        assert relabel_293(labeling_status=status) == NOT_A_CANDIDATE

    def test_human_labels_brands_and_content(self):
        assert relabel_293(human_labels=True).excluded == EXCLUDED_HUMAN_LABELS
        assert relabel_293(brands=[]).excluded == EXCLUDED_NO_BRANDS
        assert relabel_293(sufficient_content=False).excluded == EXCLUDED_INSUFFICIENT_CONTENT


class TestRelabel293Cohort:
    def test_arms_prior_and_report_keys(self):
        none_ = row("skipped", None, skipped_at=OLD_ERA)
        recl = row("skipped", RECLASSIFIED, skipped_at=OLD_ERA)
        free = row("skipped", FREE_TEXT, skipped_at=OLD_ERA)
        late = row("skipped", None, skipped_at=datetime(2026, 9, 12, tzinfo=UTC))
        pipeline_skip = row("skipped", models.SKIP_NO_ESG_CATEGORIES, skipped_at=OLD_ERA)
        cohort = cohort_293_of([none_, recl, free, late, pipeline_skip], labeled=[none_.article_id])
        assert cohort.selected == {
            provenance.ARM_293_NO_REASON: [none_.article_id],
            provenance.ARM_293_RECLASSIFIED: [recl.article_id],
        }
        assert cohort.ids == [none_.article_id, recl.article_id]
        assert cohort.prior[recl.article_id] == ["skipped", RECLASSIFIED, provenance.ARM_293_RECLASSIFIED]
        # the free-text row is 300-relabel's: not counted here
        assert cohort.excluded == {EXCLUDED_POSSIBLE_HAND_MOVE: 1}
        assert cohort.hand_move_reasons == {"": 1}
        assert pipeline_skip.article_id not in cohort.left_out and free.article_id not in cohort.left_out
        assert cohort.by_reason == {
            (provenance.ARM_293_NO_REASON, "with old brand labels"): 1,
            (provenance.ARM_293_RECLASSIFIED, "no brand labels"): 1,
        }
        assert cohort.stale_labels == 1

    def test_a_reply_ends_the_pass(self):
        """Once relabeled, a row is at a pipeline reason or another status, so it is not selected
        again; one whose status was kept (a transient failure) is."""
        done, kept = (row("skipped", None, skipped_at=OLD_ERA) for _ in range(2))
        assert len(cohort_293_of([done, kept]).ids) == 2
        done.labeling_error, done.skipped_at = models.SKIP_NO_ESG_CATEGORIES, AFTER
        assert cohort_293_of([done, kept]).ids == [kept.article_id]

    def test_the_header_names_the_end_and_the_eras_end(self, capsys):
        cohort = cohort_293_of([row("skipped", None, skipped_at=OLD_ERA)])
        script.print_cohort(cohort, cohort.ids, {})
        out = capsys.readouterr().out
        assert "BACKFILL COHORT (293-relabel)" in out
        assert "Ends at: a reply's status write" in out
        assert f"Skipped before: {provenance.OLD_ERA_END}" in out

    def test_main_passes_the_mode_to_selection_spend_and_report(self, env):
        assert script.parse_args(["--mode", "293-relabel"]).mode == provenance.MODE_RELABEL_293
        assert script.main(["--mode", "293-relabel", "--dry-run"]) == script.EXIT_DONE
        assert env.select.call_args.kwargs["mode"] == "293-relabel"
        assert env.tagged_runs.call_args.args[1] == "293-relabel"

    def test_a_batch_records_no_content_types_under_its_tag(self):
        r = row("skipped", None, skipped_at=OLD_ERA)
        cohort = cohort_293_of([r])
        pipeline = MagicMock()
        pipeline.label_articles.return_value = SimpleNamespace(articles_left_non_transient=0)
        with patch.object(script.db, "get_session"), \
             patch.object(provenance, "recheck_backfill_batch", return_value=([r.article_id], {})), \
             patch.object(script, "tagged_runs", return_value=[]):
            script.run_batches(pipeline, cohort.ids, cohort, {r.article_id: 0.01}, 10, 1.0)
        kwargs = pipeline.label_articles.call_args.kwargs
        assert kwargs["run_tag"] == "293-relabel"
        assert kwargs["prefilter"] is False and kwargs["dedupe_titles"] is False
        assert kwargs["run_config"]["prior"] == {r.article_id: ["skipped", None, provenance.ARM_293_NO_REASON]}
        assert "prior_content_types" not in kwargs["run_config"]


@requires_postgres
class TestRelabel293AgainstPostgres(TestAgainstPostgres):
    """The 293 cohort and its not-scraped count from real rows; inherits the fixtures, not the tests."""

    test_the_real_cohort_query = None
    test_the_recheck_reads_the_batchs_rows_again = None
    test_tagged_run_queries_and_the_report = None

    def test_the_real_293_cohort_and_recheck(self, database):
        db, created = database

        def select(session):
            return provenance.select_backfill_cohort(
                session, judged_skip_cutoff=None, bound=BOUND, mode=provenance.MODE_RELABEL_293,
            )

        with db.get_session() as session:
            before = select(session).excluded[provenance.EXCLUDED_NOT_SCRAPED]
            none_ = self._article(session, created, "skipped", None, skipped_at=OLD_ERA)
            recl = self._article(session, created, "skipped", RECLASSIFIED, skipped_at=OLD_ERA)
            free = self._article(session, created, "skipped", FREE_TEXT, skipped_at=OLD_ERA)
            judged = self._article(session, created, "skipped", None, skipped_at=OLD_ERA)
            run = self._run(session, created, prompt_version="v1.12.0")
            session.add(models.BrandJudgment(
                article_id=judged.id, labeling_run_id=run.id, brand="Puma", content_type="business",
                reasoning="r", gated_categories=[], prompt_version="v1.12.0", model="claude-haiku-5-5",
            ))
            self._article(session, created, "skipped", None, skipped_at=OLD_ERA, scrape="failed")
            self._article(session, created, "skipped", FREE_TEXT, skipped_at=OLD_ERA, scrape="failed")
            self._article(session, created, "skipped", None, skipped_at=AFTER, scrape="failed")
            # unscraped, but excluded if scraped: a judgment, or a human-reviewed label
            unscraped_judged = self._article(session, created, "skipped", None, skipped_at=OLD_ERA, scrape="failed")
            session.add(models.BrandJudgment(
                article_id=unscraped_judged.id, labeling_run_id=run.id, brand="Puma", content_type="business",
                reasoning="r", gated_categories=[], prompt_version="v1.12.0", model="claude-haiku-5-5",
            ))
            unscraped_human = self._article(session, created, "skipped", None, skipped_at=OLD_ERA, scrape="failed")
            session.add(models.BrandLabel(article_id=unscraped_human.id, brand="Puma", labeled_by="human"))
            session.commit()

            cohort = select(session)
            none_id, recl_id = str(none_.id), str(recl.id)
            ours = {str(i) for i in created.articles}
            selected = {arm: [i for i in ids if i in ours] for arm, ids in cohort.selected.items()}
            assert selected == {provenance.ARM_293_NO_REASON: [none_id], provenance.ARM_293_RECLASSIFIED: [recl_id]}
            assert str(free.id) not in cohort.left_out  # 300-relabel's
            assert cohort.left_out[str(judged.id)] == EXCLUDED_POSSIBLE_HAND_MOVE
            # only the unscraped skip at an old-era reason before the era's end is counted
            assert cohort.excluded[provenance.EXCLUDED_NOT_SCRAPED] == before + 1

            # a reply relabels one row during the run: the recheck drops it
            recl.labeling_error = models.SKIP_NO_ESG_CATEGORIES
            session.commit()
            kept, dropped = provenance.recheck_backfill_batch(session, cohort, [none_id, recl_id])

            # the report: the relabeled row moved; the one whose status a transient failure kept
            # is listed as retried
            tagged = self._run(
                session, created, prompt_version="v1.14.0", started_at=BOUND, completed_at=AFTER,
                estimated_cost_usd=0.01, config={"run_tag": "293-relabel", "run_config": {
                    "batch_worst_case_usd": 0.02, "bound": BOUND.isoformat(),
                    "prior": {none_id: ["skipped", None, provenance.ARM_293_NO_REASON],
                              recl_id: ["skipped", RECLASSIFIED, provenance.ARM_293_RECLASSIFIED]},
                }},
            )
            session.commit()
            runs = [r for r in script.tagged_runs(session, "293-relabel") if r.id in created.runs]
            assert [r.id for r in runs] == [tagged.id]
            with patch.object(script, "tagged_runs", return_value=runs):
                report = script.backfill_report(session, "293-relabel")
        assert kept == [none_id] and dropped == {recl_id: "changed"}
        assert report["unjudged_retried"] == [none_id]
        assert report["transitions"] == {
            (provenance.ARM_293_NO_REASON, "skipped", "skipped", UNATTRIBUTED): 1,
            (provenance.ARM_293_RECLASSIFIED, "skipped", "skipped", PRE_CLASSIFIER): 1,  # no FP prediction
        }


# --- #300: the early free-text skip corrections --------------------------------------------------


def relabel_300(**overrides) -> BackfillDecision:
    """relabel_300_arm on an early free-text correction that every check passes, with overrides."""
    kwargs = dict(
        article_id=str(uuid4()),
        labeling_status="skipped",
        labeling_error=FREE_TEXT,
        source=UNATTRIBUTED,
        skipped_at=datetime(2025, 12, 28, 2, 8, tzinfo=UTC),
        brands=["Puma"],
        sufficient_content=True,
        has_judgments=False,
        human_labels=False,
    )
    kwargs.update(overrides)
    return provenance.relabel_300_arm(**kwargs)


def cohort_300_of(rows, judged=(), labeled=()):
    return build_backfill_cohort(
        sorted(rows, key=lambda r: r.article_id),
        judged_ids=set(judged),
        human_label_ids=set(),
        label_ids=set(labeled),
        judged_skip_cutoff=CUTOFF,
        bound=BOUND,
        mode=provenance.MODE_RELABEL_300,
    )


class TestRelabel300Arm:
    @pytest.mark.parametrize("skipped_at", [datetime(2025, 12, 28, tzinfo=UTC), datetime(2026, 2, 19, tzinfo=UTC), None])
    def test_a_free_text_correction_before_the_end_or_with_no_time(self, skipped_at):
        assert relabel_300(skipped_at=skipped_at) == BackfillDecision(provenance.ARM_300_FREE_TEXT)

    @pytest.mark.parametrize("reason", [None, "", RECLASSIFIED])
    def test_293s_reasons_are_not_candidates(self, reason):
        assert relabel_300(labeling_error=reason) == NOT_A_CANDIDATE

    @pytest.mark.parametrize("reason", [models.SKIP_NO_ESG_CATEGORIES, models.SKIP_NO_ESG_CONTENT, models.MANUAL_SKIP_REASON])
    def test_a_reason_a_pipeline_or_human_marker_writes_is_not_a_candidate(self, reason):
        assert relabel_300(labeling_error=reason, source=LLM) == NOT_A_CANDIDATE

    def test_a_human_ruling_is_left_out(self):
        """Counted whether or not the ruling matches the stored status."""
        assert relabel_300(article_id=RULED_SKIPPED, source=HUMAN).excluded == EXCLUDED_HUMAN
        assert relabel_300(article_id=RULED_FP).excluded == EXCLUDED_HUMAN

    @pytest.mark.parametrize("overrides", [
        {"skipped_at": provenance.FREE_TEXT_END},
        {"has_judgments": True},
        {"labeling_error": LLM_FP_REASON},  # a negative moved to skipped by hand kept its reply reason
    ])
    def test_a_possible_hand_move(self, overrides):
        assert relabel_300(**overrides).excluded == EXCLUDED_POSSIBLE_HAND_MOVE

    @pytest.mark.parametrize("status", ["labeled", "false_positive", "failed"])
    def test_other_statuses_are_not_candidates(self, status):
        assert relabel_300(labeling_status=status) == NOT_A_CANDIDATE

    def test_human_labels_brands_and_content(self):
        assert relabel_300(human_labels=True).excluded == EXCLUDED_HUMAN_LABELS
        assert relabel_300(brands=[]).excluded == EXCLUDED_NO_BRANDS
        assert relabel_300(sufficient_content=False).excluded == EXCLUDED_INSUFFICIENT_CONTENT


class TestRelabel300Cohort:
    def test_the_two_modes_split_the_unattributed_skips(self):
        """Every old-era unattributed skip is in exactly one of the two cohorts."""
        rows = [row("skipped", reason, skipped_at=OLD_ERA) for reason in (None, RECLASSIFIED, FREE_TEXT, "Fixed: x")]
        in_293, in_300 = set(cohort_293_of(rows).ids), set(cohort_300_of(rows).ids)
        assert not in_293 & in_300 and len(in_293 | in_300) == 4
        assert set(cohort_300_of(rows).ids) == {rows[2].article_id, rows[3].article_id}

    def test_prior_report_key_and_pass_end(self):
        r = row("skipped", FREE_TEXT, skipped_at=OLD_ERA)
        cohort = cohort_300_of([r])
        assert cohort.prior[r.article_id] == ["skipped", FREE_TEXT, provenance.ARM_300_FREE_TEXT]
        assert cohort.by_reason == {(provenance.ARM_300_FREE_TEXT, FREE_TEXT[: provenance.HAND_MOVE_REASON_CHARS]): 1}
        r.labeling_error, r.skipped_at = models.SKIP_NO_ESG_CATEGORIES, AFTER
        assert cohort_300_of([r]).ids == []

    def test_the_header_and_main(self, env, capsys):
        cohort = cohort_300_of([row("skipped", FREE_TEXT, skipped_at=OLD_ERA)])
        script.print_cohort(cohort, cohort.ids, {})
        assert f"Skipped before: {provenance.FREE_TEXT_END}, or with no skipped_at" in capsys.readouterr().out
        assert script.main(["--mode", "300-relabel", "--dry-run"]) == script.EXIT_DONE
        assert env.select.call_args.kwargs["mode"] == "300-relabel"
        assert env.tagged_runs.call_args.args[1] == "300-relabel"


@requires_postgres
class TestRelabel300AgainstPostgres(TestAgainstPostgres):
    test_the_real_cohort_query = None
    test_the_recheck_reads_the_batchs_rows_again = None
    test_tagged_run_queries_and_the_report = None

    def test_the_real_300_cohort_not_scraped_and_report(self, database):
        db, created = database

        def select(session):
            return provenance.select_backfill_cohort(
                session, judged_skip_cutoff=None, bound=BOUND, mode=provenance.MODE_RELABEL_300,
            )

        with db.get_session() as session:
            before = select(session).excluded[provenance.EXCLUDED_NOT_SCRAPED]
            free = self._article(session, created, "skipped", FREE_TEXT, skipped_at=OLD_ERA)
            no_time = self._article(session, created, "skipped", FREE_TEXT)
            late = self._article(session, created, "skipped", FREE_TEXT, skipped_at=AFTER)
            self._article(session, created, "skipped", None, skipped_at=OLD_ERA)  # 293's
            self._article(session, created, "skipped", FREE_TEXT, skipped_at=OLD_ERA, scrape="failed")
            self._article(session, created, "skipped", LLM_FP_REASON, skipped_at=OLD_ERA, scrape="failed")
            self._article(session, created, "skipped", None, skipped_at=OLD_ERA, scrape="failed")
            session.commit()
            cohort = select(session)
            ours = {str(i) for i in created.articles}
            selected = sorted(i for i in cohort.ids if i in ours)
            assert selected == sorted([str(free.id), str(no_time.id)])
            assert cohort.left_out[str(late.id)] == EXCLUDED_POSSIBLE_HAND_MOVE
            # only the unscraped free-text row: not the reply-form one, not 293's
            assert cohort.excluded[provenance.EXCLUDED_NOT_SCRAPED] == before + 1

            tagged = self._run(
                session, created, prompt_version="v1.14.0", started_at=BOUND, completed_at=AFTER,
                estimated_cost_usd=0.01, config={"run_tag": "300-relabel", "run_config": {
                    "batch_worst_case_usd": 0.02, "bound": BOUND.isoformat(),
                    "prior": {str(free.id): ["skipped", FREE_TEXT, provenance.ARM_300_FREE_TEXT],
                              str(no_time.id): ["skipped", FREE_TEXT, provenance.ARM_300_FREE_TEXT]},
                }},
            )
            free.labeling_status, free.labeling_error = "false_positive", "Puma: retail_only: a sale listing"
            session.commit()
            runs = [r for r in script.tagged_runs(session, "300-relabel") if r.id in created.runs]
            with patch.object(script, "tagged_runs", return_value=runs):
                report = script.backfill_report(session, "300-relabel")
            no_time_id, free_id = str(no_time.id), str(free.id)
        assert report["unjudged_retried"] == [no_time_id]
        assert [r[:3] for r in report["status_changed"]] == [(free_id, "skipped", "false_positive")]
        assert report["transitions"][(provenance.ARM_300_FREE_TEXT, "skipped", "false_positive", PRE_CLASSIFIER)] == 1

def test_human_rulings_hold_the_293_spot_check():
    """#293's spot-check (2026-11-30): the correction, the labeled ruling, and the unlabelable row
    left out (no export reads that status); the 17 confirmations are false_positive."""
    assert HUMAN_RULINGS["589c9967-c457-491d-ad0b-a5da5d985d7e"] == "skipped"
    assert HUMAN_RULINGS["98183e96-1b07-4a1e-a61e-db311eec158c"] == "labeled"
    assert "2d5ff799-0b40-4b2b-85f5-9f53a8e39587" not in HUMAN_RULINGS
    confirmed = ["6c913f74-0114-4b9e-a9e9-26c0f506c58c", "89058c7c-033f-4d67-89e9-b347dc295c7d",
                 "b2e294a5-3259-4949-b739-50e305ce19ec"]
    assert {HUMAN_RULINGS[i] for i in confirmed} == {"false_positive"}


def test_human_rulings_hold_the_300_review():
    """#300's review (2026-11-30): every changed row is ruled (the gate before a relabel under a
    later prompt), with its corrections."""
    assert HUMAN_RULINGS["500cc028-056a-4ff5-a0bb-1fe3f8085b4d"] == "skipped"  # casting call
    assert HUMAN_RULINGS["faffdc87-48b0-49d3-be75-0828e07014c5"] == "skipped"  # sale piece, build
    assert HUMAN_RULINGS["9906ef73-2842-46b4-aaaa-85d31412f92e"] == "labeled"  # concentrating stake
    assert HUMAN_RULINGS["7e499565-a780-4869-a389-b2b1e8d8b3d1"] == "false_positive"  # sponsor-named event
