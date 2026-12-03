#!/usr/bin/env python3
"""Build the data pack for one Sportswear Sustainability Review issue (#311, D052).

Every number a post states comes from this JSON file; the drafting prompt never counts rows.
The same database state and arguments give the same bytes and `content_sha256`.

A pack is published only when the post PR commits it as `data/digest_packs/<end>.json` on main;
the next issue compares against that file, not a recomputation. This script writes drafts
(and back-issues) to the gitignored `data/digest_packs/drafts/` by default.

Usage:
    uv run python scripts/build_digest_pack.py --dry-run                 # Summary only, writes nothing
    uv run python scripts/build_digest_pack.py                           # 14 days ending yesterday (UTC)
    uv run python scripts/build_digest_pack.py --start 2026-11-01 --end 2026-11-14
    uv run python scripts/build_digest_pack.py --days 14 --end 2026-11-14 --trend-days 90,60 --min-n 5
"""

import argparse
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection.config import settings  # noqa: E402
from src.digest.pack import (  # noqa: E402
    DEFAULT_MIN_N,
    DEFAULT_TOP_EVIDENCE,
    DEFAULT_TREND_DAYS,
    DEFAULT_WINDOW_DAYS,
    PackParams,
    build_pack,
    content_hash,
    render_pack,
)

PROJECT_ROOT = Path(__file__).parent.parent
DRAFTS_DIR = PROJECT_ROOT / "data" / "digest_packs" / "drafts"
PUBLISHED_DIR = PROJECT_ROOT / "data" / "digest_packs"


def last_complete_day() -> date:
    """Yesterday in UTC: today is still filling up, so a same-day re-run would change the bytes."""
    return datetime.now(timezone.utc).date() - timedelta(days=1)


def _trend_days(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(v) for v in text.split(",") if v.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of days: {text!r}") from exc
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError(f"trend days must be positive: {text!r}")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, help="First day of the window (UTC)")
    parser.add_argument("--end", type=date.fromisoformat, help="Last day of the window, inclusive (default: yesterday UTC)")
    parser.add_argument("--days", type=int, default=DEFAULT_WINDOW_DAYS, help="Window length when --start is not given")
    parser.add_argument("--trend-days", type=_trend_days, default=DEFAULT_TREND_DAYS, help="Trend windows, comma-separated (default: 90,60)")
    parser.add_argument("--min-n", type=int, default=DEFAULT_MIN_N, help="Judged articles a brand needs for a per-brand share")
    parser.add_argument("--top-evidence", type=int, default=DEFAULT_TOP_EVIDENCE, help="Excerpts per brand and category")
    parser.add_argument("-o", "--output", type=Path, help="Output file (default: data/digest_packs/drafts/<end>.json)")
    parser.add_argument("--stdout", action="store_true", help="Print the pack instead of writing a file")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    parser.add_argument("--dry-run", action="store_true", help="Print the summary and write nothing")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    args.end = args.end or last_complete_day()
    if args.start is None:
        if args.days < 1:
            parser.error("--days must be at least 1")
        args.start = args.end - timedelta(days=args.days - 1)
    if args.start > args.end:
        parser.error(f"--start {args.start} is after --end {args.end}")
    if args.min_n < 1 or args.top_evidence < 1:
        parser.error("--min-n and --top-evidence must be at least 1")
    return args


def summary(pack: dict) -> str:
    """What the skill shows for a go/no-go: the funnel, thin categories, below-n brands."""
    funnel = pack["funnel"]
    share = pack["esg_share"]
    lines = [
        f"Window {pack['window']['start']} .. {pack['window']['end']} ({pack['window']['days']} days)",
        f"Funnel: {funnel['collected']} collected; " + ", ".join(
            f"{status} {count}" for status, count in sorted(funnel["by_status"].items())
        ),
        f"  skipped: judged {funnel['skipped']['judged']}, unjudged {funnel['skipped']['unjudged']}, "
        f"unattributed {funnel['skipped']['unattributed']}",
        f"Labeled after dedup: {pack['dedup']['after']} of {pack['dedup']['before']}",
        f"ESG share: {share['labeled_judged_articles']}/{share['judged_articles']} judged = {share['share']}"
        f" ({share['labeled_without_judgment']} labeled without a judgment)",
    ]
    categories = pack["tallies"]["categories"]
    for category in ("environmental", "social", "governance", "digital_transformation"):
        n = categories.get(category, {}).get("n", 0)
        lines.append(f"  {category}: {n}{'  <- thin' if n < 2 else ''}")
    for days, trend in pack["trends"].items():
        below = ", ".join(f"{b} ({n})" for b, n in sorted(trend["below_min_n"].items()))
        lines.append(f"Trend {days}d: {len(trend['esg_share_by_brand'])} brands at min n; below: {below or 'none'}")
        if trend["prompt_versions"]["spans_promotion"]:
            lines.append(f"  spans a prompt promotion: {', '.join(trend['prompt_versions']['versions'])}")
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
    output = args.output or DRAFTS_DIR / f"{args.end.isoformat()}.json"
    if not (args.dry_run or args.stdout) and output.exists() and not args.force:
        print(f"Refusing to overwrite {output} (pass --force)", file=sys.stderr)
        return 1

    import os

    from src.data_collection.database import db
    from src.deployment.novelty import DEFAULT_EMBEDDING_MODEL, NoveltyScorer
    from src.digest.pack import load_pack_inputs

    scorer = None

    def embed(texts):
        nonlocal scorer
        scorer = scorer or NoveltyScorer()
        return scorer.embed_texts(texts, show_progress=False)

    with db.get_session() as session:
        inputs = load_pack_inputs(session, params)
    pack = build_pack(
        inputs,
        params,
        embed=embed,
        embedding_model=os.getenv("NOVELTY_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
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
