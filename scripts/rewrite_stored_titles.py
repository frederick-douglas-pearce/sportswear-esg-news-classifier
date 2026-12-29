#!/usr/bin/env python3
"""Report what rewriting stored titles to the title-storage rule would change (#430).

``upsert_article`` stores a title as ``stored_title(title)`` (normalized, then stripped; #412);
rows stored earlier may be padded or not normalized. This reports, from one read-only snapshot:

- every row a rewrite would change, by kind (``padded``, ``not_normalized``, or both) and source;
- every collision group: rows sharing PostgreSQL's ``lower()`` of their rewritten titles, which
  ``ix_articles_title_lower`` would refuse, so existing duplicates the old title check missed.
  Each row's id, source, ``published_at``, labeling status and labels; whether both are labeled
  and whether their labels agree (the scorecard dedup's label guard: the same (brand, category)
  set); whether the group falls in the digest's window or trend window; and whether it holds a
  ``HUMAN_RULINGS`` id, an ``FP_EVAL_HOLDOUTS`` id or an eval-case article.

The owner rules on each group; this resolves none. Writing the titles is #430's second PR, so
``--dry-run`` is required for now. Exit 0 with no collision group, 1 with any (the report is the
output either way).

Usage:
    uv run python scripts/rewrite_stored_titles.py --dry-run                    # windows end on the latest issue Sunday
    uv run python scripts/rewrite_stored_titles.py --dry-run --end 2026-12-27 --list-changes   # each title as ascii(), so an NFC change shows
"""

import argparse
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection import provenance  # noqa: E402
from src.data_collection.title_rewrite import CHANGE_KINDS, DryRun, Window, dry_run  # noqa: E402
from src.digest.pack import DEFAULT_TREND_DAYS, DEFAULT_WINDOW_DAYS, window_start  # noqa: E402

WINDOW = "window"
TREND_WINDOW = "trend window"


def latest_issue_end(today: date) -> date:
    """The most recent Sunday on or before yesterday: an issue's default window end (D061)."""
    yesterday = today - timedelta(days=1)
    return yesterday - timedelta(days=(yesterday.weekday() + 1) % 7)


def digest_windows(end: date, window_days: int, trend_days: int) -> tuple[Window, Window]:
    return (
        Window(WINDOW, window_start(end, window_days), end),
        Window(TREND_WINDOW, window_start(end, trend_days), end),
    )


def print_report(result: DryRun, list_changes: bool) -> None:
    print(f"Rows read: {result.total}")
    print(f"Rows a rewrite would change: {len(result.changed)}")
    by_kind: dict[tuple[str, ...], int] = {}
    by_source: dict[str, int] = {}
    for row in result.changed:
        by_kind[row.kinds] = by_kind.get(row.kinds, 0) + 1
        by_source[row.source] = by_source.get(row.source, 0) + 1
    for kinds in sorted(by_kind, key=lambda k: [CHANGE_KINDS.index(x) for x in k]):
        print(f"  {' + '.join(kinds)}: {by_kind[kinds]}")
    print("  By source: " + (", ".join(f"{s} {n}" for s, n in sorted(by_source.items())) or "none"))
    if list_changes:
        for row in result.changed:
            print(f"    {row.id}  {row.source:<9}  {'+'.join(row.kinds):<21}  {ascii(row.title)} -> {ascii(row.candidate)}")

    for w in result.windows:
        print(f"Digest {w.name}: {w.start} to {w.end} (published_at, UTC)")
    print(f"Collision groups: {len(result.groups)}")
    for name in (w.name for w in result.windows):
        print(f"  in the {name}: {sum(1 for g in result.groups if name in g.windows)}")
    for i, group in enumerate(result.groups, 1):
        agree = {None: "fewer than two labeled", True: "yes", False: "no"}[group.labels_agree]
        print(f"\nGroup {i}: {len(group.rows)} rows, {group.labeled} labeled, labels agree: {agree}; "
              f"windows: {', '.join(group.windows) or 'none'}")
        for row in group.rows:
            published = row.published_at.isoformat() if row.published_at else "no published_at"
            print(f"  {row.id}  {row.source}  {row.source_name or '-'}  {published}  {row.labeling_status}"
                  + (f"  [{'+'.join(row.kinds)}]" if row.kinds else "")
                  + (f"  MARKED: {', '.join(row.marks)}" if row.marks else ""))
            print(f"    title: {ascii(row.title)}")
            for line in row.labels:
                print(f"    {line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", required=True,
                        help="Report only (required: the rewrite is #430's second PR)")
    parser.add_argument("--end", type=date.fromisoformat,
                        help="Last day of the digest windows (default: the most recent Sunday on or before yesterday, UTC)")
    parser.add_argument("--days", type=int, default=DEFAULT_WINDOW_DAYS, help=f"Window length (default {DEFAULT_WINDOW_DAYS})")
    parser.add_argument("--trend-days", type=int, default=DEFAULT_TREND_DAYS[0], help=f"Trend window length (default {DEFAULT_TREND_DAYS[0]})")
    parser.add_argument("--list-changes", action="store_true", help="List every row a rewrite would change")
    args = parser.parse_args(argv)
    if args.days < 1 or args.trend_days < args.days:
        parser.error("--days must be at least 1 and --trend-days at least --days")

    end = args.end or latest_issue_end(datetime.now(timezone.utc).date())
    marked = {
        "HUMAN_RULINGS": provenance.HUMAN_RULINGS,
        "FP_EVAL_HOLDOUTS": provenance.FP_EVAL_HOLDOUTS,
        "eval case": provenance.eval_case_ids(),
    }
    from src.data_collection.database import db

    with db.get_session() as session:
        result = dry_run(session, digest_windows(end, args.days, args.trend_days), marked)
        print_report(result, args.list_changes)
    return 1 if result.groups else 0


if __name__ == "__main__":
    sys.exit(main())
