"""Per-source collection health, judged from `collection_runs` (#396, D082).

A run's exit code misses a slow decline: a source can fail a growing share of
its calls while each run still has some successful ones (#387, #388). The
collection crons are not agent workflows, so `run_audit`'s liveness and
failure-streak checks never see them. This module judges each watched source
from its live runs, and `run_audit` hosts it.

Three conditions, each over a source's live runs (``run_mode = 'live'``):

* ``failure_rate`` -- failed fetches over attempted fetches across
  ``span_hours``, above ``max_failure_rate``.
* ``no_yield`` -- no terminal run that saved a new article in the last
  ``no_yield_hours``. This includes no terminal run at all, so a source whose
  cron stopped, or whose every run was killed, is flagged rather than read as
  healthy. It has no data floor: it is always judged, which is what lets a
  ``healthy`` verdict always rest on positive evidence.
* ``low_yield`` -- new articles per successful fetch in the last 24 h below
  ``yield_ratio`` times the median of the ``baseline_days`` 24 h windows before
  it. Per fetch, so hours the host was off do not read as a drop. A trailing
  median catches a step drop, not a slow drift: a drop that outlasts about half
  the baseline becomes the median. A slow decline is ``failure_rate``'s to catch.

**A terminal run is any run whose status is not ``running``.** ``success``,
``partial`` and ``failed`` all count. A run in which every call failed is stored
``partial``, so reading "terminal" as ``success`` would leave out exactly the
runs that carry the failures. A ``failed`` run counts only through its fetch
counts (D082 amends D075).

**A ``running`` row is never counted as a run.** It is inferred stopped, not
known to be (D077 §2), and it has no counts. Its count is reported with the
observed values. A source whose every run is killed therefore reaches
``no_yield``.

**A condition that lacks the data to be judged is recorded as not judged, with
its reason, and does not change the verdict.** That is safe only because
``no_yield`` is always judged. ``unknown`` is kept for a check that could not
run at all, which is the hosting step's to write.

This module is pure: it reads plain records and returns plain values safe to
put in a workflow context (see `health.HealthVerdict`). It imports nothing from
the agent package except `health`, and nothing from the database layer.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from .health import HealthVerdict

#: The three conditions, in the order they are evaluated and reported.
CONDITIONS = ("failure_rate", "no_yield", "low_yield")

#: Fewer fetches than this in the span and the failure rate is not judged: a
#: rate over two or three fetches is noise, not evidence.
MIN_FETCHES_FOR_RATE = 10

#: Fewer than this fraction of the baseline windows holding a successful fetch
#: and ``low_yield`` is not judged.
MIN_BASELINE_FRACTION = 0.5

#: Each setting and the environment variable that sets it, so a parse error can
#: name the variable the operator has to fix.
SETTING_VARIABLES: dict[str, str] = {
    "span_hours": "AGENT_SOURCE_HEALTH_SPAN_HOURS",
    "max_failure_rate": "AGENT_SOURCE_MAX_FAILURE_RATE",
    "no_yield_hours": "AGENT_SOURCE_NO_YIELD_HOURS",
    "yield_ratio": "AGENT_SOURCE_YIELD_RATIO",
    "baseline_days": "AGENT_SOURCE_BASELINE_DAYS",
}

#: Defaults, as raw strings, because they pass through the same parser as a
#: value from the environment.
SETTING_DEFAULTS: dict[str, str] = {
    "span_hours": "72",
    "max_failure_rate": "0.25",
    "no_yield_hours": "24",
    "yield_ratio": "0.25",
    "baseline_days": "14",
}

_WINDOW = timedelta(hours=24)


def subject(source: str) -> str:
    """The subject name a source's verdict is stored under in `run_audit`.

    Prefixed, so a source's keys can never collide with a workflow's liveness
    keys in the flat workflow context (D014.4).
    """
    return f"source_health_{source}"


@dataclass(frozen=True)
class SourceRun:
    """One `collection_runs` row, as much of it as the check reads.

    Deliberately no ``error_message``: the check never reads it, so no alert or
    archived context can carry it (D082).
    """

    source: str
    started_at: datetime
    status: str
    fetches_attempted: int | None
    fetches_succeeded: int | None
    articles_fetched: int | None

    @property
    def terminal(self) -> bool:
        return self.status != "running"

    @property
    def has_counts(self) -> bool:
        return self.fetches_attempted is not None and self.fetches_succeeded is not None


@dataclass(frozen=True)
class SourceHealthSettings:
    """The check's thresholds, parsed and validated."""

    span_hours: float
    max_failure_rate: float
    no_yield_hours: float
    yield_ratio: float
    baseline_days: int

    def lookback(self) -> timedelta:
        """How far back the runs have to be read for every condition."""
        hours = max(self.span_hours, self.no_yield_hours, (self.baseline_days + 1) * 24)
        return timedelta(hours=hours)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_hours(name: str, raw: str) -> tuple[float | None, str | None]:
    value, error = _parse_float(name, raw)
    if error is not None:
        return None, error
    if value <= 0:
        return None, f"{SETTING_VARIABLES[name]} must be greater than 0; got {raw!r}"
    return value, None


def _parse_float(name: str, raw: str) -> tuple[float | None, str | None]:
    variable = SETTING_VARIABLES[name]
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, f"{variable} is not a number: {raw!r}"
    if not math.isfinite(value):
        return None, f"{variable} must be a finite number; got {raw!r}"
    return value, None


def parse_source_health_settings(
    raw: Mapping[str, str],
) -> tuple[SourceHealthSettings | None, str | None]:
    """Parse the raw settings, returning exactly one of (settings, error).

    Never raises and never clamps: a clamp would run the check at a threshold
    nobody configured and report nothing wrong (the `parse_failure_threshold`
    precedent). The error names the environment variable and quotes the value
    found. A missing key takes its default.
    """
    values = {name: raw.get(name, SETTING_DEFAULTS[name]) for name in SETTING_VARIABLES}

    span_hours, error = _parse_hours("span_hours", values["span_hours"])
    if error:
        return None, error
    no_yield_hours, error = _parse_hours("no_yield_hours", values["no_yield_hours"])
    if error:
        return None, error

    max_failure_rate, error = _parse_float("max_failure_rate", values["max_failure_rate"])
    if error:
        return None, error
    if not 0 <= max_failure_rate < 1:
        return None, (
            f"{SETTING_VARIABLES['max_failure_rate']} must be at least 0 and below 1; "
            f"got {values['max_failure_rate']!r}"
        )

    yield_ratio, error = _parse_float("yield_ratio", values["yield_ratio"])
    if error:
        return None, error
    if not 0 < yield_ratio <= 1:
        return None, (
            f"{SETTING_VARIABLES['yield_ratio']} must be above 0 and at most 1; "
            f"got {values['yield_ratio']!r}"
        )

    variable = SETTING_VARIABLES["baseline_days"]
    try:
        baseline_days = int(values["baseline_days"])
    except (TypeError, ValueError):
        return None, f"{variable} is not a whole number: {values['baseline_days']!r}"
    if baseline_days < 2:
        return None, f"{variable} must be at least 2; got {values['baseline_days']!r}"

    # A finite value in range can still be too large for a datetime: refuse it
    # here, naming the variable, rather than let the lookback overflow inside
    # the database read, where it would be reported as a database error.
    now = datetime.now(timezone.utc)
    for name, span in (
        ("span_hours", lambda: timedelta(hours=span_hours)),
        ("no_yield_hours", lambda: timedelta(hours=no_yield_hours)),
        ("baseline_days", lambda: timedelta(days=baseline_days + 1)),
    ):
        try:
            now - span()
        except (OverflowError, ValueError):
            return None, (
                f"{SETTING_VARIABLES[name]} is too large to look back over: "
                f"{values[name]!r}"
            )

    return (
        SourceHealthSettings(
            span_hours=span_hours,
            max_failure_rate=max_failure_rate,
            no_yield_hours=no_yield_hours,
            yield_ratio=yield_ratio,
            baseline_days=baseline_days,
        ),
        None,
    )


def _per_fetch(runs: list[SourceRun]) -> tuple[int, int]:
    """(new articles, successful fetches) over terminal runs with counts."""
    new = sum(run.articles_fetched or 0 for run in runs)
    succeeded = sum(run.fetches_succeeded for run in runs)
    return new, succeeded


def evaluate_source(
    runs: Iterable[SourceRun], now: datetime, settings: SourceHealthSettings
) -> dict[str, Any]:
    """Judge one source from its live runs.

    The caller passes live runs of this one source. Returns a plain dict:
    ``verdict`` (a `HealthVerdict` value), ``conditions`` (those that fired),
    ``not_judged`` (condition to reason), and ``observed`` (the values each
    condition read, plus run counts by status over the span).
    """
    runs = list(runs)
    terminal = [run for run in runs if run.terminal]
    counted = [run for run in terminal if run.has_counts]

    span_start = now - timedelta(hours=settings.span_hours)
    in_span = [run for run in runs if run.started_at >= span_start]
    by_status: dict[str, int] = {}
    for run in in_span:
        # str(): the column is nullable, and a None key would not sort.
        status = str(run.status)
        by_status[status] = by_status.get(status, 0) + 1

    fired: list[str] = []
    not_judged: dict[str, str] = {}
    observed: dict[str, Any] = {
        "runs_by_status": dict(sorted(by_status.items())),
        "terminal_runs_missing_counts": sum(
            1 for run in terminal if not run.has_counts and run.started_at >= span_start
        ),
    }

    # failure_rate
    span_runs = [run for run in counted if run.started_at >= span_start]
    attempted = sum(run.fetches_attempted for run in span_runs)
    failed = sum(run.fetches_attempted - run.fetches_succeeded for run in span_runs)
    rate = failed / attempted if attempted else None
    observed["failure_rate"] = {
        "span_hours": settings.span_hours,
        "fetches_attempted": attempted,
        "fetches_failed": failed,
        "rate": round(rate, 4) if rate is not None else None,
    }
    if attempted < MIN_FETCHES_FOR_RATE:
        not_judged["failure_rate"] = (
            f"{attempted} fetches in the last {settings.span_hours:g}h, fewer than "
            f"the {MIN_FETCHES_FOR_RATE} needed to judge a rate"
        )
    elif rate > settings.max_failure_rate:
        fired.append("failure_rate")

    # no_yield: always judged
    yield_start = now - timedelta(hours=settings.no_yield_hours)
    recent = [run for run in terminal if run.started_at >= yield_start]
    yielding = [run for run in recent if (run.articles_fetched or 0) > 0]
    observed["no_yield"] = {
        "hours": settings.no_yield_hours,
        "terminal_runs": len(recent),
        "runs_with_new_articles": len(yielding),
        "new_articles": sum(run.articles_fetched or 0 for run in recent),
        "running_rows": sum(
            1 for run in runs if not run.terminal and run.started_at >= yield_start
        ),
    }
    if not yielding:
        fired.append("no_yield")

    # low_yield
    current = [run for run in counted if run.started_at >= now - _WINDOW]
    current_new, current_fetches = _per_fetch(current)
    baseline: list[float] = []
    for k in range(1, settings.baseline_days + 1):
        end = now - k * _WINDOW
        start = end - _WINDOW
        window = [run for run in counted if start <= run.started_at < end]
        new, fetches = _per_fetch(window)
        if fetches > 0:
            baseline.append(new / fetches)
    needed = math.ceil(settings.baseline_days * MIN_BASELINE_FRACTION)
    median = statistics.median(baseline) if baseline else None
    current_rate = current_new / current_fetches if current_fetches else None
    observed["low_yield"] = {
        "current_new_articles": current_new,
        "current_successful_fetches": current_fetches,
        "current_per_fetch": round(current_rate, 4) if current_rate is not None else None,
        "baseline_median_per_fetch": round(median, 4) if median is not None else None,
        "baseline_windows_used": len(baseline),
        "baseline_windows": settings.baseline_days,
    }
    if current_fetches == 0:
        not_judged["low_yield"] = "no successful fetch in the last 24h"
    elif len(baseline) < needed:
        not_judged["low_yield"] = (
            f"{len(baseline)} of {settings.baseline_days} baseline days hold a "
            f"successful fetch, fewer than the {needed} needed"
        )
    elif median == 0:
        not_judged["low_yield"] = "the baseline median is 0 new articles per fetch"
    elif current_rate < settings.yield_ratio * median:
        fired.append("low_yield")

    verdict = HealthVerdict.DEGRADED if fired else HealthVerdict.HEALTHY
    return {
        "verdict": verdict.value,
        "conditions": fired,
        "not_judged": not_judged,
        "observed": observed,
    }


def evaluate_sources(
    runs: Iterable[SourceRun],
    sources: Iterable[str],
    now: datetime,
    settings: SourceHealthSettings,
) -> dict[str, dict[str, Any]]:
    """Judge every watched source; a source with no runs is still judged."""
    by_source: dict[str, list[SourceRun]] = {source: [] for source in sources}
    for run in runs:
        if run.source in by_source:
            by_source[run.source].append(run)
    return {
        source: evaluate_source(source_runs, now, settings)
        for source, source_runs in by_source.items()
    }


def describe_conditions(result: Mapping[str, Any]) -> str:
    """One line naming each condition that fired and what it observed."""
    observed = result.get("observed", {})
    parts = []
    for condition in result.get("conditions", []):
        values = observed.get(condition, {})
        if condition == "failure_rate":
            parts.append(
                f"failure rate {values.get('rate')} ({values.get('fetches_failed')} of "
                f"{values.get('fetches_attempted')} fetches failed in the last "
                f"{values.get('span_hours'):g}h)"
            )
        elif condition == "no_yield":
            parts.append(
                f"no new articles in the last {values.get('hours'):g}h "
                f"({values.get('terminal_runs')} finished runs, "
                f"{values.get('running_rows')} still marked running)"
            )
        elif condition == "low_yield":
            parts.append(
                f"yield {values.get('current_per_fetch')} new articles per fetch in the "
                f"last 24h against a baseline median of "
                f"{values.get('baseline_median_per_fetch')}"
            )
    return "; ".join(parts)
