"""Tests for per-source collection health and its `run_audit` steps (#396, D082).

The evaluator is tested on seeded `SourceRun` records, with thresholds passed
through `parse_source_health_settings` from raw strings as the environment would
give them. The workflow steps are tested with `run_audit._read_source_runs`
replaced; `tests/conftest.py` replaces it for every test with one that raises,
so nothing here reaches the project database. The loader's query runs against
the test database under `RUN_DB_TESTS=1`.
"""

import os
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.agent.config import agent_settings
from src.agent.health import HealthVerdict
from src.agent.source_health import (
    MIN_FETCHES_FOR_RATE,
    SETTING_DEFAULTS,
    SETTING_VARIABLES,
    SourceRun,
    evaluate_source,
    evaluate_sources,
    parse_source_health_settings,
    subject,
)
from src.agent.workflows.base import StepFailure
from src.agent.workflows.run_audit import (
    AUDITED_KEY,
    SOURCES_KEY,
    RunAuditWorkflow,
    check_liveness,
    check_source_health,
    fail_on_unknown_verdict,
    generate_audit_report,
    send_source_health_alerts,
)
from src.data_collection.fetch_failures import SOURCE_UNITS
from tests.conftest import SourceRunsNotStubbed

NOW = datetime(2027, 1, 2, 12, 0, 0, tzinfo=timezone.utc)


def settings_from(**raw: str):
    """Parse settings the way the check does, from raw strings."""
    values = dict(SETTING_DEFAULTS)
    values.update(raw)
    parsed, error = parse_source_health_settings(values)
    assert error is None, error
    return parsed


def run(
    hours_ago: float,
    *,
    source: str = "newsdata",
    status: str = "success",
    attempted: int | None = 7,
    succeeded: int | None = 7,
    new: int | None = 5,
    now: datetime = NOW,
) -> SourceRun:
    return SourceRun(
        source=source,
        started_at=now - timedelta(hours=hours_ago),
        status=status,
        fetches_attempted=attempted,
        fetches_succeeded=succeeded,
        articles_fetched=new,
    )


def healthy_history(
    source: str = "newsdata", days: int = 16, now: datetime = NOW, **fields
) -> list[SourceRun]:
    """A run every 6 h for ``days`` days: every fetch succeeds, each run saves 5."""
    return [
        run(h + 1, source=source, now=now, **fields) for h in range(0, days * 24, 6)
    ]


def healthy_source_runs(sources, since=None, now=None) -> list[SourceRun]:
    """A healthy history for each source, dated from the real clock.

    For tests that run `run_audit`'s steps, which read `datetime.now`.
    """
    now = now or datetime.now(timezone.utc)
    return [r for source in sources for r in healthy_history(source, now=now)]


def healthy_source_context() -> dict:
    """What `check_source_health` writes when every watched source is healthy."""
    with patch(
        "src.agent.workflows.run_audit._read_source_runs", side_effect=healthy_source_runs
    ):
        return check_source_health(None, {})


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


def test_the_defaults_parse():
    parsed, error = parse_source_health_settings({})

    assert error is None
    assert parsed.span_hours == 72
    assert parsed.max_failure_rate == 0.25
    assert parsed.no_yield_hours == 24
    assert parsed.yield_ratio == 0.25
    assert parsed.baseline_days == 14


@pytest.mark.parametrize(
    "name, raw",
    [
        ("span_hours", "soon"),
        ("span_hours", "0"),
        ("span_hours", "-1"),
        ("span_hours", "nan"),
        ("no_yield_hours", "inf"),
        ("no_yield_hours", "0"),
        ("max_failure_rate", "1"),
        ("max_failure_rate", "-0.1"),
        ("max_failure_rate", "a quarter"),
        ("yield_ratio", "0"),
        ("yield_ratio", "1.5"),
        ("baseline_days", "1"),
        ("baseline_days", "7.5"),
        ("baseline_days", ""),
        ("baseline_days", "1000000000"),
        ("span_hours", "1e9"),
        ("no_yield_hours", "1e300"),
    ],
)
def test_a_bad_setting_is_refused_naming_its_variable(name, raw):
    parsed, error = parse_source_health_settings({name: raw})

    assert parsed is None
    assert SETTING_VARIABLES[name] in error
    assert repr(raw) in error


def test_the_range_edges_that_are_allowed_parse():
    parsed, error = parse_source_health_settings(
        {"max_failure_rate": "0", "yield_ratio": "1", "baseline_days": "2"}
    )

    assert error is None
    assert (parsed.max_failure_rate, parsed.yield_ratio, parsed.baseline_days) == (0, 1, 2)


def test_the_lookback_covers_every_condition():
    parsed = settings_from(span_hours="500", no_yield_hours="600", baseline_days="2")
    assert parsed.lookback() == timedelta(hours=600)

    parsed = settings_from(span_hours="72", no_yield_hours="24", baseline_days="14")
    assert parsed.lookback() == timedelta(hours=15 * 24)


def test_the_environment_sets_the_raw_values(monkeypatch):
    from src.agent.config import AgentSettings

    monkeypatch.setenv("AGENT_SOURCE_MAX_FAILURE_RATE", "0.4")

    assert AgentSettings().source_health_settings_raw["max_failure_rate"] == "0.4"


# --------------------------------------------------------------------------
# The evaluator
# --------------------------------------------------------------------------


def test_a_healthy_history_is_healthy_with_every_condition_judged():
    result = evaluate_source(healthy_history(), NOW, settings_from())

    assert result["verdict"] == HealthVerdict.HEALTHY.value
    assert result["conditions"] == []
    assert result["not_judged"] == {}


def test_a_failure_rate_over_the_threshold_flags():
    history = healthy_history()
    history += [run(2, attempted=10, succeeded=2), run(8, attempted=10, succeeded=1)]

    loose = evaluate_source(history, NOW, settings_from(max_failure_rate="0.5"))
    strict = evaluate_source(history, NOW, settings_from(max_failure_rate="0.1"))

    assert "failure_rate" not in loose["conditions"]
    assert strict["conditions"] == ["failure_rate"]
    assert strict["verdict"] == HealthVerdict.DEGRADED.value
    assert strict["observed"]["failure_rate"]["fetches_failed"] == 17


def test_partial_and_failed_runs_count_in_the_failure_rate():
    """A run whose every call failed is stored `partial`; `success` alone would hide it."""
    only_success = [run(h, status="success") for h in (1, 7, 13)]
    with_partial = only_success + [run(19, status="partial", attempted=7, succeeded=0)]
    with_failed = only_success + [run(19, status="failed", attempted=7, succeeded=0)]
    strict = settings_from(max_failure_rate="0.2")

    assert evaluate_source(only_success, NOW, strict)["observed"]["failure_rate"][
        "fetches_failed"
    ] == 0
    for history in (with_partial, with_failed):
        result = evaluate_source(history, NOW, strict)
        assert result["observed"]["failure_rate"]["fetches_failed"] == 7
        assert "failure_rate" in result["conditions"]


def test_a_failure_rate_over_too_few_fetches_is_not_judged_and_says_so():
    history = [run(2, attempted=MIN_FETCHES_FOR_RATE - 1, succeeded=0, new=3)]

    result = evaluate_source(history, NOW, settings_from())

    assert "failure_rate" not in result["conditions"]
    assert "failure_rate" in result["not_judged"]


def test_fetches_outside_the_span_do_not_count():
    history = healthy_history() + [run(80, attempted=100, succeeded=0)]

    short = evaluate_source(history, NOW, settings_from(span_hours="72", max_failure_rate="0.1"))
    long = evaluate_source(history, NOW, settings_from(span_hours="96", max_failure_rate="0.1"))

    assert "failure_rate" not in short["conditions"]
    assert short["observed"]["failure_rate"]["fetches_attempted"] == 12 * 7
    assert "failure_rate" in long["conditions"]
    assert long["observed"]["failure_rate"]["fetches_attempted"] == 16 * 7 + 100


def test_the_failure_rate_fires_only_above_the_maximum():
    """Strictly above: at a maximum of 0 a source with no failed fetch is healthy."""
    result = evaluate_source(healthy_history(), NOW, settings_from(max_failure_rate="0"))

    assert result["observed"]["failure_rate"]["fetches_failed"] == 0
    assert "failure_rate" not in result["conditions"]


def test_exactly_the_minimum_fetch_count_is_judged():
    history = [run(2, attempted=MIN_FETCHES_FOR_RATE, succeeded=0, new=1)]
    below = [run(2, attempted=MIN_FETCHES_FOR_RATE - 1, succeeded=0, new=1)]

    assert "failure_rate" in evaluate_source(history, NOW, settings_from())["conditions"]
    assert "failure_rate" in evaluate_source(below, NOW, settings_from())["not_judged"]


def test_a_failed_run_counts_through_its_fetch_counts_only():
    """D082 §5(b): a `failed` run whose fetches all succeeded adds no failed fetch,
    and one that saved articles counts as yield."""
    history = [run(2, status="failed", attempted=7, succeeded=7, new=3)]

    result = evaluate_source(history, NOW, settings_from())

    assert result["observed"]["failure_rate"]["fetches_failed"] == 0
    assert "no_yield" not in result["conditions"]
    assert result["observed"]["no_yield"]["runs_with_new_articles"] == 1


def test_no_new_articles_in_the_window_flags_no_yield():
    history = healthy_history()
    history = [r for r in history if r.started_at < NOW - timedelta(hours=24)]
    history += [run(h, new=0) for h in (1, 7, 13, 19)]

    result = evaluate_source(history, NOW, settings_from(no_yield_hours="24"))

    assert "no_yield" in result["conditions"]
    assert result["observed"]["no_yield"]["terminal_runs"] == 4
    assert result["observed"]["no_yield"]["runs_with_new_articles"] == 0


def test_the_no_yield_window_is_the_setting():
    """Nothing new in the last 20 h: flagged over 12 h, not over 48 h."""
    history = [r for r in healthy_history() if r.started_at < NOW - timedelta(hours=20)]
    history += [run(h, new=0) for h in (1, 7, 13, 19)]

    assert "no_yield" in evaluate_source(history, NOW, settings_from(no_yield_hours="12"))[
        "conditions"
    ]
    assert "no_yield" not in evaluate_source(
        history, NOW, settings_from(no_yield_hours="48")
    )["conditions"]


def test_a_source_with_no_records_is_flagged_not_healthy():
    """AC2: no records at all in the span is `no_yield`, never healthy."""
    result = evaluate_source([], NOW, settings_from())

    assert result["verdict"] == HealthVerdict.DEGRADED.value
    assert "no_yield" in result["conditions"]
    assert result["observed"]["no_yield"]["terminal_runs"] == 0


def test_a_source_missing_from_the_runs_is_still_judged():
    outcomes = evaluate_sources(healthy_history("newsdata"), ["newsdata", "gdelt_gkg"], NOW,
                                settings_from())

    assert outcomes["newsdata"]["verdict"] == HealthVerdict.HEALTHY.value
    assert outcomes["gdelt_gkg"]["verdict"] == HealthVerdict.DEGRADED.value
    assert "no_yield" in outcomes["gdelt_gkg"]["conditions"]


def test_running_rows_are_never_runs_and_are_counted():
    """Every run killed (left `running`, D077 §2) reaches no_yield; the count is reported."""
    history = [
        run(h, status="running", attempted=None, succeeded=None, new=0)
        for h in (1, 7, 13, 19)
    ]

    result = evaluate_source(history, NOW, settings_from())

    assert "no_yield" in result["conditions"]
    assert result["observed"]["no_yield"]["terminal_runs"] == 0
    assert result["observed"]["no_yield"]["running_rows"] == 4
    assert result["observed"]["runs_by_status"] == {"running": 4}


def test_a_running_row_with_counts_is_still_not_counted():
    history = healthy_history() + [run(2, status="running", attempted=50, succeeded=0)]

    result = evaluate_source(history, NOW, settings_from(max_failure_rate="0.1"))

    assert "failure_rate" not in result["conditions"]


def test_no_yield_is_judged_on_a_history_too_thin_for_the_others():
    """It has no floor, so `healthy` always rests on positive evidence (D082 §7)."""
    history = [run(2, attempted=1, succeeded=1, new=1)]

    result = evaluate_source(history, NOW, settings_from())

    assert set(result["not_judged"]) == {"failure_rate", "low_yield"}
    assert "no_yield" not in result["not_judged"]
    assert result["verdict"] == HealthVerdict.HEALTHY.value


def test_a_yield_drop_against_the_baseline_flags_low_yield():
    history = [r for r in healthy_history() if r.started_at < NOW - timedelta(hours=24)]
    history += [run(h, new=1) for h in (1, 7, 13, 19)]

    loose = evaluate_source(history, NOW, settings_from(yield_ratio="0.1"))
    strict = evaluate_source(history, NOW, settings_from(yield_ratio="0.25"))

    assert "low_yield" not in loose["conditions"]
    assert strict["conditions"] == ["low_yield"]
    observed = strict["observed"]["low_yield"]
    assert observed["current_per_fetch"] == round(4 / 28, 4)
    assert observed["baseline_median_per_fetch"] == round(5 / 7, 4)


def test_yield_is_per_successful_fetch_so_downtime_is_not_a_drop():
    """One run in four in the current window (the host was off) is not a yield drop.

    Absolute yield would be 5 against 0.5 x 20 and would flag.
    """
    history = [r for r in healthy_history() if r.started_at < NOW - timedelta(hours=24)]
    history += [run(1)]

    result = evaluate_source(history, NOW, settings_from(yield_ratio="0.5"))

    assert "low_yield" not in result["not_judged"]
    assert "low_yield" not in result["conditions"]
    assert result["observed"]["low_yield"]["current_per_fetch"] == round(5 / 7, 4)


def test_low_yield_fires_only_below_the_ratio():
    """Strictly below: at a ratio of 1 a steady source is healthy."""
    result = evaluate_source(healthy_history(), NOW, settings_from(yield_ratio="1"))

    assert "low_yield" not in result["not_judged"]
    assert "low_yield" not in result["conditions"]


def test_the_baseline_windows_are_disjoint_days_before_the_current_one():
    """The current 24 h is not in the baseline it is compared with.

    Baseline days 1-3 only, so a leaked current window would be a fourth window
    and, at 0 per fetch, would move the median. A run exactly 24 h ago belongs to
    the current window, not to day 1.
    """
    history = [run(h, new=0) for h in (1, 7, 13, 19)] + [run(24, new=0)]
    history += [run(24 * k + 3, new=5) for k in range(1, 4)]

    result = evaluate_source(history, NOW, settings_from(baseline_days="4"))

    observed = result["observed"]["low_yield"]
    assert observed["baseline_windows_used"] == 3
    assert observed["baseline_median_per_fetch"] == round(5 / 7, 4)
    assert observed["current_successful_fetches"] == 35


def test_the_baseline_length_is_the_setting():
    """Four baseline days with a successful fetch: judged at 4 days, not at 14."""
    history = [run(h) for h in (1, 7)] + [run(24 * k + 3) for k in range(1, 5)]

    assert "low_yield" not in evaluate_source(history, NOW, settings_from(baseline_days="4"))[
        "not_judged"
    ]
    assert "low_yield" in evaluate_source(history, NOW, settings_from(baseline_days="14"))[
        "not_judged"
    ]


def test_exactly_half_the_baseline_windows_is_judged():
    history = [run(1)] + [run(24 * k + 3) for k in range(1, 8)]

    result = evaluate_source(history, NOW, settings_from(baseline_days="14"))

    assert result["observed"]["low_yield"]["baseline_windows_used"] == 7
    assert "low_yield" not in result["not_judged"]


def test_low_yield_is_not_judged_without_a_current_fetch():
    history = [r for r in healthy_history() if r.started_at < NOW - timedelta(hours=24)]
    history += [run(2, attempted=7, succeeded=0, new=0)]

    result = evaluate_source(history, NOW, settings_from())

    assert "low_yield" in result["not_judged"]
    assert "no_yield" in result["conditions"]


def test_low_yield_is_not_judged_on_too_short_a_baseline():
    history = [run(h) for h in (1, 7, 30, 54)]

    result = evaluate_source(history, NOW, settings_from(baseline_days="14"))

    assert "low_yield" in result["not_judged"]
    assert result["observed"]["low_yield"]["baseline_windows_used"] == 2


def test_low_yield_is_not_judged_on_a_zero_baseline():
    history = [run(24 * k + 3, new=0) for k in range(1, 15)] + [run(1, new=2)]

    result = evaluate_source(history, NOW, settings_from())

    assert "low_yield" in result["not_judged"]
    assert "0" in result["not_judged"]["low_yield"]


def test_a_run_with_no_status_is_judged_not_raised():
    history = healthy_history() + [run(2, status=None)]

    result = evaluate_source(history, NOW, settings_from())

    assert result["observed"]["runs_by_status"]["None"] == 1


def test_terminal_rows_missing_counts_are_reported_and_left_out():
    history = healthy_history() + [run(2, attempted=None, succeeded=None, new=0)]

    result = evaluate_source(history, NOW, settings_from())

    assert result["observed"]["terminal_runs_missing_counts"] == 1
    assert result["verdict"] == HealthVerdict.HEALTHY.value


# --------------------------------------------------------------------------
# Governance
# --------------------------------------------------------------------------


def test_every_run_source_is_watched_or_retired_with_a_reason():
    """A new source with no health check breaks CI instead of going unwatched."""
    watched = set(agent_settings.source_health_sources)
    retired = agent_settings.source_health_retired

    assert watched | set(retired) == set(SOURCE_UNITS)
    assert not watched & set(retired)
    assert all(reason.strip() for reason in retired.values())


# --------------------------------------------------------------------------
# The run_audit steps
# --------------------------------------------------------------------------


def test_the_step_judges_every_watched_source_and_skips_the_retired():
    context = healthy_source_context()

    for source in agent_settings.source_health_sources:
        assert context[f"{subject(source)}_verdict"] == HealthVerdict.HEALTHY.value
    for source, reason in agent_settings.source_health_retired.items():
        assert context[f"{subject(source)}_verdict"] == HealthVerdict.SKIPPED.value
        assert context[f"{subject(source)}_skip_reason"] == reason
    assert sorted(context[SOURCES_KEY]) == sorted(
        subject(s)
        for s in [*agent_settings.source_health_sources, *agent_settings.source_health_retired]
    )


def test_the_step_reads_back_far_enough_for_every_condition():
    reader = MagicMock(side_effect=healthy_source_runs)
    with patch("src.agent.workflows.run_audit._read_source_runs", reader):
        check_source_health(None, {})

    sources, since = reader.call_args.args
    assert sources == list(agent_settings.source_health_sources)
    age = datetime.now(timezone.utc) - since
    assert timedelta(days=15) - timedelta(minutes=1) < age < timedelta(days=15, minutes=1)


@pytest.mark.parametrize(
    "exc",
    [
        OSError("connection refused"),
        RuntimeError("could not connect to server"),
        ImportError("no module named psycopg2"),
    ],
)
def test_a_database_error_is_unknown_for_every_source_and_fails_the_step(exc):
    with patch("src.agent.workflows.run_audit._read_source_runs", side_effect=exc):
        outcome = check_source_health(None, {})

    assert isinstance(outcome, StepFailure)
    for source in agent_settings.source_health_sources:
        assert outcome.context[f"{subject(source)}_verdict"] == HealthVerdict.UNKNOWN.value
    assert type(exc).__name__ in outcome.context["source_health_error"]


def test_the_suite_stub_refuses_rather_than_reaching_a_database():
    outcome = check_source_health(None, {})

    assert isinstance(outcome, StepFailure)
    assert SourceRunsNotStubbed.__name__ in outcome.context["source_health_error"]


def test_a_bad_setting_fails_the_step_naming_the_variable():
    with patch.dict(agent_settings.source_health_settings_raw, {"yield_ratio": "lots"}):
        outcome = check_source_health(None, {})

    assert isinstance(outcome, StepFailure)
    assert "AGENT_SOURCE_YIELD_RATIO" in outcome.context["source_health_error"]
    for source in agent_settings.source_health_sources:
        assert outcome.context[f"{subject(source)}_verdict"] == HealthVerdict.UNKNOWN.value


def test_an_empty_watch_list_fails_instead_of_judging_nothing():
    with patch.object(agent_settings, "source_health_sources", ()):
        outcome = check_source_health(None, {})

    assert isinstance(outcome, StepFailure)


def test_a_source_both_watched_and_retired_fails():
    with patch.object(agent_settings, "source_health_retired", {"newsdata": "x"}):
        outcome = check_source_health(None, {})

    assert isinstance(outcome, StepFailure)


def test_the_step_does_not_stop_on_the_liveness_config_error():
    with patch(
        "src.agent.workflows.run_audit._read_source_runs", side_effect=healthy_source_runs
    ):
        context = check_source_health(
            None, {"audit_config_error": "bad", "archive_readable": False}
        )

    assert not isinstance(context, StepFailure)
    assert context[f"{subject('newsdata')}_verdict"] == HealthVerdict.HEALTHY.value


def _degraded_context() -> dict:
    def runs(sources, since):
        now = datetime.now(timezone.utc)
        return [r for r in healthy_history("newsdata", now=now)
                if r.started_at < now - timedelta(hours=24)] + healthy_history(
            "gdelt_gkg", now=now
        )

    with patch("src.agent.workflows.run_audit._read_source_runs", side_effect=runs):
        return check_source_health(None, {})


def test_a_degraded_source_alerts_naming_source_condition_and_observed_values():
    """AC4."""
    context = _degraded_context()
    notifier = MagicMock(return_value={"email": True})

    with patch("src.agent.workflows.run_audit.send_source_health_notification", notifier):
        result = send_source_health_alerts(None, context)

    assert context["degraded_sources"] == ["newsdata"]
    notifier.assert_called_once()
    kwargs = notifier.call_args.kwargs
    assert kwargs["source"] == "newsdata"
    assert kwargs["conditions"] == ["no_yield"]
    assert kwargs["observed"]["no_yield"]["terminal_runs"] == 0
    assert "no new articles in the last 24h" in kwargs["description"]
    assert kwargs["thresholds"]["no_yield_hours"] == 24
    assert result["source_alerts_delivered"] is True


def test_the_notification_names_source_condition_and_values():
    from src.agent.notifications import send_source_health_notification

    with patch("src.agent.notifications.NotificationManager") as manager:
        manager.return_value.send.return_value = {"email": True}
        send_source_health_notification(
            source="newsdata",
            conditions=["no_yield"],
            description="no new articles in the last 24h (0 finished runs, 0 still marked running)",
            observed={"no_yield": {"terminal_runs": 0}},
            thresholds={"no_yield_hours": 24.0},
        )

    notification = manager.return_value.send.call_args.args[0]
    assert "newsdata" in notification.subject
    assert "no new articles in the last 24h" in notification.message
    assert notification.details["conditions"] == ["no_yield"]
    assert notification.details["observed"] == {"no_yield": {"terminal_runs": 0}}
    assert notification.details["thresholds"] == {"no_yield_hours": 24.0}
    assert notification.notification_type.value == "check_failed"
    assert notification.severity == "error"


def test_a_healthy_pass_sends_no_alert():
    notifier = MagicMock()
    with patch("src.agent.workflows.run_audit.send_source_health_notification", notifier):
        result = send_source_health_alerts(None, healthy_source_context())

    notifier.assert_not_called()
    assert result["source_alert_reason"] == "nothing_to_report"


def test_a_check_that_could_not_run_sends_a_check_failure_alert():
    with patch("src.agent.workflows.run_audit._read_source_runs",
               side_effect=RuntimeError("down")):
        outcome = check_source_health(None, {})
    checker = MagicMock(return_value={"email": True})

    with patch("src.agent.workflows.run_audit.send_check_failure_notification", checker):
        result = send_source_health_alerts(None, outcome.context)

    checker.assert_called_once()
    assert "down" in checker.call_args.kwargs["reason"]
    assert result["source_alert_reason"] == "source_health_unchecked"


def test_the_query_selects_counts_and_never_error_message():
    """D082 §10, pinned at the selection: the columns handed to `session.query`."""
    from src.agent.workflows.run_audit import query_source_runs

    session = MagicMock()
    session.query.return_value.filter.return_value.order_by.return_value.all.return_value = []

    query_source_runs(session, ["newsdata"], NOW)

    selected = {column.key for column in session.query.call_args.args}
    assert selected == {
        "source",
        "started_at",
        "status",
        "fetches_attempted",
        "fetches_succeeded",
        "articles_fetched",
    }


def test_a_row_the_evaluator_cannot_judge_is_unknown_not_a_crash():
    """Raised from the step, it would abort the loop: no alert, report or gate."""
    with (
        patch(
            "src.agent.workflows.run_audit._read_source_runs",
            side_effect=healthy_source_runs,
        ),
        patch(
            "src.agent.workflows.run_audit.evaluate_sources",
            side_effect=TypeError("cannot compare"),
        ),
    ):
        outcome = check_source_health(None, {})

    assert isinstance(outcome, StepFailure)
    assert "could not judge" in outcome.context["source_health_error"]
    for source in agent_settings.source_health_sources:
        assert outcome.context[f"{subject(source)}_verdict"] == HealthVerdict.UNKNOWN.value


def test_a_degraded_source_is_alerted_again_every_pass():
    """D082 §8: no high-water mark, so each audit window alerts."""
    notifier = MagicMock(return_value={"email": True})
    with patch("src.agent.workflows.run_audit.send_source_health_notification", notifier):
        for _ in range(2):
            send_source_health_alerts(None, _degraded_context())

    assert notifier.call_count == 2
    assert [c.kwargs["source"] for c in notifier.call_args_list] == ["newsdata", "newsdata"]


def test_no_error_message_reaches_the_context_or_the_alert():
    """D082 §10: the check never reads `collection_runs.error_message`."""
    import dataclasses

    assert "error_message" not in {f.name for f in dataclasses.fields(SourceRun)}
    context = _degraded_context()
    notifier = MagicMock(return_value={"email": True})
    with patch("src.agent.workflows.run_audit.send_source_health_notification", notifier):
        send_source_health_alerts(None, context)

    assert "error_message" not in repr(context)
    assert "error_message" not in repr(notifier.call_args)


# --------------------------------------------------------------------------
# The report and the gate
# --------------------------------------------------------------------------


@pytest.fixture
def one_workflow(tmp_path):
    with (
        patch.object(agent_settings, "audit_expected_interval_hours", {"daily_labeling": 24.0}),
        patch.object(agent_settings, "audit_skipped_workflows", {"model_training": "not on cron"}),
    ):
        from tests.test_agent_archive import write_archive

        write_archive(agent_settings.history_dir, "daily_labeling", datetime.now(timezone.utc))
        yield


def _archive_checks() -> dict:
    """Liveness and the streak check, both clean, as the registered steps run them."""
    from src.agent.workflows.run_audit import check_failure_streaks

    liveness = check_liveness(None, {})
    return {**liveness, **check_failure_streaks(None, liveness)}


def test_source_subjects_stay_out_of_the_workflow_summary(one_workflow):
    """D082 §9: a degraded source is not called a stalled workflow."""
    context = {**_archive_checks(), **_degraded_context()}

    report = generate_audit_report(None, context)

    assert "No action needed" not in report["recommendation"]

    assert report["audit_summary"]["checked"] == ["daily_labeling"]
    assert report["audit_summary"]["all_checked_healthy"] is False
    assert report["source_health_summary"]["degraded"] == [subject("newsdata")]
    assert "Stalled" not in report["recommendation"]
    assert "newsdata: degraded" in report["recommendation"]
    assert context["daily_labeling_verdict"] == HealthVerdict.HEALTHY.value
    assert subject("newsdata") not in context[AUDITED_KEY]


def test_a_clean_audit_names_the_sources_healthy(one_workflow):
    context = {**_archive_checks(), **healthy_source_context()}

    report = generate_audit_report(None, context)

    assert report["audit_summary"]["all_checked_healthy"] is True
    assert report["recommendation"].startswith("No action needed")
    assert "newsdata: healthy" in report["recommendation"]


def test_the_report_names_conditions_not_judged(one_workflow):
    def thin(sources, since):
        now = datetime.now(timezone.utc)
        return [run(2, source=s, attempted=1, succeeded=1, new=1, now=now) for s in sources]

    with patch("src.agent.workflows.run_audit._read_source_runs", side_effect=thin):
        context = {**check_liveness(None, {}), **check_source_health(None, {})}

    report = generate_audit_report(None, context)

    assert "not judged: failure_rate" in report["recommendation"]


def test_an_unknown_source_makes_the_summary_non_healthy(one_workflow):
    with patch("src.agent.workflows.run_audit._read_source_runs",
               side_effect=RuntimeError("down")):
        outcome = check_source_health(None, {})
    context = {**_archive_checks(), **outcome.context}

    report = generate_audit_report(None, context)

    assert report["audit_summary"]["all_checked_healthy"] is False
    assert report["audit_summary"]["unknown"] == []
    assert "No action needed" not in report["recommendation"]
    assert "newsdata: unknown" in report["recommendation"]


def test_a_check_with_every_source_skipped_says_why(one_workflow):
    with patch.object(agent_settings, "source_health_sources", ()):
        outcome = check_source_health(None, {})
    context = {**_archive_checks(), **outcome.context}

    report = generate_audit_report(None, context)

    assert report["audit_summary"]["all_checked_healthy"] is False
    assert "No collection source was checked" in report["recommendation"]
    assert "no collection source is watched" in report["recommendation"]


def test_an_absent_source_check_does_not_read_as_healthy(one_workflow):
    context = _archive_checks()

    report = generate_audit_report(None, context)
    gate = fail_on_unknown_verdict(None, context)

    assert report["audit_summary"]["all_checked_healthy"] is False
    assert "source-health check did not run" in report["recommendation"]
    assert isinstance(gate, StepFailure)


def test_the_gate_fails_the_run_when_the_source_check_could_not_run(one_workflow):
    with patch("src.agent.workflows.run_audit._read_source_runs",
               side_effect=RuntimeError("down")):
        outcome = check_source_health(None, {})
    context = {**check_liveness(None, {}), **outcome.context}

    assert isinstance(fail_on_unknown_verdict(None, context), StepFailure)


def test_the_gate_lets_a_degraded_source_complete_the_run(one_workflow):
    context = {**check_liveness(None, {}), **_degraded_context()}

    assert not isinstance(fail_on_unknown_verdict(None, context), StepFailure)


def _run_workflow(tmp_path, reader) -> object:
    from src.agent.state import StateManager

    manager = StateManager(state_file=tmp_path / "state.yaml")
    with (
        patch("src.agent.workflows.run_audit._read_source_runs", side_effect=reader),
        patch("src.agent.workflows.run_audit.send_source_health_notification",
              return_value={"email": True}),
        patch("src.agent.workflows.run_audit.send_check_failure_notification",
              return_value={"email": True}) as checker,
        patch("src.agent.workflows.run_audit.send_stale_workflow_notification",
              return_value={"email": True}),
    ):
        result = RunAuditWorkflow(state_manager=manager).run()
    return result, checker


def test_the_workflow_fails_when_the_database_cannot_be_reached(one_workflow, tmp_path):
    """AC3, through the real runner: the recorded status is FAILED, and it alerted."""
    from src.agent.state import WorkflowStatus

    def down(sources, since):
        raise OSError("could not connect to server: Connection refused")

    result, checker = _run_workflow(tmp_path, down)

    assert result.status == WorkflowStatus.FAILED
    checker.assert_called_once()
    assert result.context["daily_labeling_verdict"] == HealthVerdict.HEALTHY.value


def test_the_workflow_completes_on_a_degraded_source(one_workflow, tmp_path):
    from src.agent.state import WorkflowStatus

    def runs(sources, since):
        now = datetime.now(timezone.utc)
        return healthy_source_runs(["gdelt_gkg"], now=now)

    result, _ = _run_workflow(tmp_path, runs)

    assert result.status == WorkflowStatus.COMPLETED
    assert result.context["degraded_sources"] == ["newsdata"]


# --------------------------------------------------------------------------
# The loader's query, against the test database
# --------------------------------------------------------------------------


requires_postgres = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="Database tests require PostgreSQL. Set RUN_DB_TESTS=1 to run.",
)


@requires_postgres
def test_the_query_reads_live_rows_of_the_watched_sources_in_the_window():
    from src.data_collection.database import Database
    from src.data_collection.models import CollectionRun
    from src.agent.workflows.run_audit import query_source_runs

    database = Database(
        database_url=os.environ.get(
            "TEST_DATABASE_URL", "postgresql://postgres:postgres@localhost:5434/esg_news_test"
        )
    )
    database.init_db()
    now = datetime.now(timezone.utc)

    def row(source, mode, hours_ago, **fields):
        return CollectionRun(
            id=uuid.uuid4(),
            source=source, run_mode=mode, started_at=now - timedelta(hours=hours_ago),
            status=fields.pop("status", "success"), fetches_attempted=7,
            fetches_succeeded=6, articles_fetched=3,
            error_message="https://example.invalid/?apikey=SECRET", **fields,
        )

    seeded = [
        row("newsdata", "live", 1),
        row("newsdata", "live", 2, status="running"),
        row("gdelt_gkg", "backfill", 1),
        row("gdelt_gkg", "live", 100),
        row("gdelt", "live", 1),
    ]
    ids = [r.id for r in seeded]
    from sqlalchemy import event

    statements: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    try:
        with database.get_session() as session:
            session.add_all(seeded)
        event.listen(database.engine, "before_cursor_execute", record)
        try:
            with database.get_session() as session:
                runs = query_source_runs(
                    session, ["newsdata", "gdelt_gkg"], now - timedelta(hours=48)
                )
        finally:
            event.remove(database.engine, "before_cursor_execute", record)
    finally:
        with database.get_session() as session:
            session.query(CollectionRun).filter(CollectionRun.id.in_(ids)).delete(
                synchronize_session=False
            )

    assert sorted((r.source, r.status) for r in runs) == [
        ("newsdata", "running"),
        ("newsdata", "success"),
    ]
    assert all(r.fetches_attempted == 7 and r.articles_fetched == 3 for r in runs)
    selects = [s for s in statements if s.lstrip().upper().startswith("SELECT")]
    assert selects
    assert not any("error_message" in s for s in selects)
