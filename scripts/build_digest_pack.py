#!/usr/bin/env python3
"""Build the data pack for one Sportswear Sustainability Review issue (#311, D052).

Every number a post states comes from this JSON file; the drafting prompt never counts rows.
The same database state, arguments and environment (embedding model and library versions,
`DEDUP_*`, `NOVELTY_EMBEDDING_MODEL`) give the same bytes and `content_sha256`. The loader reads
the database in one repeatable-read transaction. `--end` must be a complete UTC day (before
today).

A pack is published only when the post PR commits it as `data/digest_packs/<end>.json` on main;
the next issue compares against that file, not a recomputation. This script writes drafts
(and back-issues) to the gitignored `data/digest_packs/drafts/` by default.

Usage:
    uv run python scripts/build_digest_pack.py --dry-run                 # Summary only, writes nothing
    uv run python scripts/build_digest_pack.py                           # 14 days ending yesterday (UTC)
    uv run python scripts/build_digest_pack.py --start 2026-11-01 --end 2026-11-14
    uv run python scripts/build_digest_pack.py --days 14 --end 2026-11-15 --trend-days 91 --min-n 5
"""

import argparse
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection.config import settings  # noqa: E402
from src.digest.changes import DigestInputError  # noqa: E402
from src.digest.charts import funnel_values  # noqa: E402
from src.digest.pack import (  # noqa: E402
    DEFAULT_MIN_N,
    DEFAULT_TOP_EVIDENCE,
    DEFAULT_TREND_DAYS,
    DEFAULT_WINDOW_DAYS,
    PackParams,
    build_pack,
    content_hash,
    render_pack,
    window_start,
)

PROJECT_ROOT = Path(__file__).parent.parent
DRAFTS_DIR = PROJECT_ROOT / "data" / "digest_packs" / "drafts"
PUBLISHED_DIR = PROJECT_ROOT / "data" / "digest_packs"


def today_utc(now: datetime | None = None) -> date:
    """The UTC date of ``now`` (default: the current time), never the local date."""
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).date()


def last_complete_day(now: datetime | None = None) -> date:
    """Yesterday in UTC: today is still filling up, so a same-day re-run would change the bytes."""
    return today_utc(now) - timedelta(days=1)


def default_output(end: date) -> Path:
    """Where a pack goes without ``-o``: the drafts directory, never the published one."""
    return DRAFTS_DIR / f"{end.isoformat()}.json"


def _trend_days(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(v) for v in text.split(",") if v.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of days: {text!r}") from exc
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError(f"trend days must be positive: {text!r}")
    return values


def parse_args(argv: list[str] | None = None, now: datetime | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, help="First day of the window (UTC)")
    parser.add_argument("--end", type=date.fromisoformat, help="Last day of the window, inclusive (default: yesterday UTC)")
    parser.add_argument("--days", type=int, help=f"Window length ending --end (default {DEFAULT_WINDOW_DAYS}); not with --start")
    parser.add_argument("--trend-days", type=_trend_days, default=DEFAULT_TREND_DAYS, help=f"Trend windows, comma-separated, each at least the window's length (default: {','.join(map(str, DEFAULT_TREND_DAYS))})")
    parser.add_argument("--min-n", type=int, default=DEFAULT_MIN_N, help="Judged articles a brand needs for a per-brand share; the digest also reports only trend rows with at least this many items (default: 5)")
    parser.add_argument("--top-evidence", type=int, default=DEFAULT_TOP_EVIDENCE, help="Excerpts per brand and category")
    parser.add_argument("-o", "--output", type=Path, help="Output file (default: data/digest_packs/drafts/<end>.json)")
    parser.add_argument("--stdout", action="store_true", help="Print the pack instead of writing a file")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    parser.add_argument("--dry-run", action="store_true", help="Print the summary and write nothing")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    today = today_utc(now)
    args.end = args.end or last_complete_day(now)
    if args.end >= today:
        parser.error(f"--end {args.end} is not a complete UTC day (today is {today})")
    if args.start is not None and args.days is not None:
        parser.error("--start and --days are alternatives; give one")
    if args.start is None:
        days = DEFAULT_WINDOW_DAYS if args.days is None else args.days
        if days < 1:
            parser.error("--days must be at least 1")
        args.start = window_start(args.end, days)
    if args.start > args.end:
        parser.error(f"--start {args.start} is after --end {args.end}")
    window_days = (args.end - args.start).days + 1
    if any(d < window_days for d in args.trend_days):
        parser.error(f"--trend-days must each be at least the window's {window_days} days")
    if args.min_n < 1 or args.top_evidence < 1:
        parser.error("--min-n and --top-evidence must be at least 1")
    return args


def summary(pack: dict) -> str:
    """The go/no-go summary --dry-run prints (and #313's skill will show): the funnel, with its
    skips outside the judged count and any refusal of the funnel caption (#420), thin categories,
    story groups, below-min-n brands, prompt versions and duplicates."""
    funnel = pack["funnel"]
    share = pack["esg_share"]
    lines = [
        f"Window {pack['window']['start']} .. {pack['window']['end']} ({pack['window']['days']} days)",
        f"Funnel: {funnel['collected']} collected; " + ", ".join(
            f"{status} {count}" for status, count in sorted(funnel["by_status"].items())
        ),
        f"  skipped: judged {funnel['skipped']['judged']}, unjudged {funnel['skipped']['unjudged']}, "
        f"unattributed {funnel['skipped']['unattributed']}",
        "  skipped with no sportswear judgment row (by class): " + ", ".join(
            f"{cls} {n}" for cls, n in funnel["skips_outside_judged"].items()
        ),
        f"Labeled after dedup: {pack['dedup']['after']} of {pack['dedup']['before']}",
        f"ESG share: {share['labeled_judged_articles']}/{share['judged_articles']} judged = {share['share']}"
        f" ({share['labeled_without_judgment']} labeled without a judgment,"
        f" {share['labeled_judged_not_sportswear']} labeled but judged not sportswear)",
    ]
    try:
        funnel_values(pack)
    except DigestInputError as e:
        # Shown here, at the go/no-go, so the owner sees it before step 4; draft_digest.py refuses
        # the same pack before any call (its pre-call methods footer, #420, D080 §5 amended)
        lines.append(f"REFUSED: the funnel chart, methods footer and OG card cannot use this pack: {e}")
    categories = pack["tallies"]["categories"]
    for category in ("environmental", "social", "governance", "digital_transformation"):
        n = categories.get(category, {}).get("n", 0)
        lines.append(f"  {category}: {n}{'  <- thin' if n < 2 else ''}")
    stories = pack["story_groups"]
    titles = {a["id"]: a["title"] for a in pack["articles"]}
    lines.append(f"Story groups (similarity >= {stories['threshold']}, no label guard): "
                 f"{len(stories['groups'])}; check each is one story")
    for group in stories["groups"]:
        lines.append(f"  {titles.get(group['anchor_id'])}")
        for member in group["members"]:
            lines.append(f"    {member['similarity']:.4f}  {titles.get(member['id'])}")
    for days, trend in pack["trends"].items():
        below = ", ".join(f"{b} ({n})" for b, n in sorted(trend["below_min_n"].items()))
        lines.append(f"Trend {days}d: {len(trend['esg_share_by_brand'])} brands at min n; below: {below or 'none'}")
        versions = trend["prompt_versions"]
        if versions["spans_promotion"]:
            lines.append(f"  spans a prompt promotion: {', '.join(versions['versions'])}")
        if versions["unrecorded_llm_rows"] or versions["human_label_rows"]:
            lines.append(f"  label rows with no recorded prompt: {versions['unrecorded_llm_rows']};"
                         f" written by a person: {versions['human_label_rows']}")
    dup = pack["label_duplicates"]
    lines.append(f"Duplicate label rows collapsed: {dup['label_rows_collapsed']}; conflicting tuples: {len(dup['conflicts'])}")
    lines.append(f"Positive items: {len(pack['positive_items']['items'])}"
                 f"{' (fallback)' if pack['positive_items']['fallback'] else ''}")
    lines.append(f"content_sha256: {content_hash(pack)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    params = PackParams(
        start=args.start,
        end=args.end,
        trend_days=args.trend_days,
        min_n=args.min_n,
        top_evidence=args.top_evidence,
        similarity_threshold=settings.dedup_similarity_threshold,
        require_label_match=settings.dedup_require_label_match,
    )
    output = args.output or default_output(args.end)
    if not (args.dry_run or args.stdout) and output.exists() and not args.force:
        print(f"Refusing to overwrite {output} (pass --force)", file=sys.stderr)
        return 1

    from src.data_collection.database import db
    from src.deployment.novelty import NoveltyScorer
    from src.digest.pack import load_pack_inputs

    # Built now so the pack records the model the scorer resolved; the model itself loads lazily
    scorer = NoveltyScorer()

    def embed(texts):
        return scorer.embed_texts(texts, show_progress=False)

    with db.get_session() as session:
        inputs = load_pack_inputs(session, params)
    pack = build_pack(
        inputs,
        params,
        embed=embed,
        embedding_model=scorer.embedding_model,
    )

    if args.stdout:
        sys.stdout.write(render_pack(pack))
        return 0
    print(summary(pack))
    if args.dry_run:
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_pack(pack), encoding="utf-8")
    print(f"Wrote {output}")
    if output.resolve().parent == PUBLISHED_DIR.resolve():
        print("Note: a pack is published when the post PR commits it here on main.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
