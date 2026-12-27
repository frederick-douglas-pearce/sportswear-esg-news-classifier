#!/usr/bin/env python3
"""Draft one Sportswear Sustainability Review issue from its data pack (#312, D053).

The digest prompt version pins the model, max_tokens and effort (`prompts/digest/<version>/
config.json`); there is no override. The version's view (D054) decides what the prompt reads
besides the pack, computed in code (`src/digest/changes.py`): the trend changes since the previous
issue's pack (view 1, v0.1.0), the trend window's current levels (view 2, v0.2.0 and v0.2.1), or
those levels with each excerpt marked by whether it names its brand (view 3, v0.2.2 to v0.2.3), or
the window's articles by citation key and brand (view 4, v0.3.0 and v0.3.1, D065; v0.3.1 is
production, #361, D067, and needs a pack of schema 1.2 or later). The raw
draft goes to the gitignored `social/drafts/`, with upstream-only frontmatter recording the prompt
version, model, both packs' `content_sha256` and the request's sha256. A truncated, refused or
empty reply writes nothing. A view-4 version's reply is JSON constrained by its reply schema; the
raw draft holds it byte for byte with no methods footer, and `digest_issue.py render` writes the
working copy from it. A view-4 reply that is not JSON of the schema's shape writes nothing.

Exit codes: 0 written (or a dry run that would proceed); 1 refused before any call (inputs,
a pack whose methods footer cannot be written, which for view 4 the render step would refuse,
cost, an existing output, no API key), and a dry run that would be refused; 2 the reply was unusable
(truncated, refused, empty, or for view 4 not of the schema's shape, its text then printed to
stderr); 3 the API call failed; 4 the reply could not be written (its text is printed to stderr so
the paid reply is kept).

`--from-draft` regenerates a draft from its frontmatter: it rebuilds the same request from the
recorded packs and version, and refuses when any recorded hash no longer matches.

Usage:
    uv run python scripts/draft_digest.py --pack data/digest_packs/drafts/2026-12-06.json --trend-days 91 --dry-run
    uv run python scripts/draft_digest.py --pack <pack> --previous-pack <prev> --trend-days 91 --max-cost 0.5
    uv run python scripts/draft_digest.py --pack <pack> --version v0.1.0 --trend-days 91 --max-cost 0.5 -o <out>
    (--trend-days may be left out only when the pack holds one trend table)
    uv run python scripts/draft_digest.py --from-draft social/drafts/<draft>.raw.md --max-cost 0.5
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.digest.changes import (  # noqa: E402
    DigestInputError,
    load_pack,
    pack_min_n,
    select_trend_days,
)
from src.digest.draft import (  # noqa: E402
    DRAFTS_DIR,
    NONE,
    build_request,
    check_regeneration,
    display_path,
    load_prompt,
    methods_footer,
    read_frontmatter,
    render_draft,
    reply_problem,
    request_sha256,
    resolve_recorded_path,
    worst_case_cost,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pack", type=Path, help="This issue's data pack")
    source.add_argument("--from-draft", type=Path, help="Regenerate the draft from its frontmatter")
    parser.add_argument("--previous-pack", type=Path, help="The previous issue's pack (omit for the first issue)")
    parser.add_argument("--version", help="Digest prompt version (default: the registry's production)")
    parser.add_argument("--trend-days", type=int, help="Trend table to use, when the pack holds several")
    parser.add_argument("--max-cost", type=float, help="Refuse when the call's worst-case cost (USD) exceeds this; required unless --dry-run")
    parser.add_argument("-o", "--output", type=Path, help="Draft file (default: social/drafts/<window end>-sustainability-review.raw.md)")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file")
    parser.add_argument("--dry-run", action="store_true", help="Print the request summary, worst-case cost and any refusal a real run would make; no call, no write")
    args = parser.parse_args(argv)
    if args.from_draft and (args.previous_pack or args.version or args.trend_days is not None):
        parser.error("--from-draft takes its packs, version and trend days from the draft")
    if not args.dry_run:
        if args.max_cost is None:
            parser.error("--max-cost is required (or pass --dry-run)")
        if not args.max_cost > 0:
            parser.error("--max-cost must be positive")
    return args


def make_client():
    import anthropic

    from src.labeling.config import labeling_settings

    return anthropic.Anthropic(api_key=labeling_settings.anthropic_api_key or None)


def has_api_key() -> bool:
    """Whether a credential the client reads is set (the SDK raises at call time without one)."""
    import os

    from src.labeling.config import labeling_settings

    return bool(labeling_settings.anthropic_api_key or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def main(argv: list[str] | None = None, client_factory=make_client, now=None, credentials=has_api_key) -> int:
    args = parse_args(argv)
    try:
        if args.from_draft:
            fields = read_frontmatter(args.from_draft.read_text(encoding="utf-8"))
            pack_path = resolve_recorded_path(fields["digest_pack"])
            previous_path = (
                None if fields["digest_previous_pack"] == NONE
                else resolve_recorded_path(fields["digest_previous_pack"])
            )
            version, requested_days = fields["digest_prompt_version"], int(fields["digest_trend_days"])
        else:
            fields = None
            pack_path, previous_path = args.pack, args.previous_pack
            version, requested_days = args.version, args.trend_days

        prompt = load_prompt(version)
        pack = load_pack(pack_path, "pack")
        previous = load_pack(previous_path, "previous pack") if previous_path else None
        trend_days = select_trend_days(pack, requested_days)
        request = build_request(prompt, pack, previous, trend_days)
        if fields is not None:
            check_regeneration(fields, prompt, pack, previous, request)
        # Every view's methods footer, before any call and in a dry run too: view 4 writes no footer
        # into its raw draft, but the render step writes this one from the same pack, so a pack it
        # refuses (charts.funnel_values: #386's statuses, #420's undescribed skips) is refused here,
        # before the paid call, rather than at render (D080 §5, amended)
        footer = methods_footer(pack, prompt, trend_days)
    except (DigestInputError, OSError, KeyError, TypeError, ValueError) as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 1

    bound = worst_case_cost(request)
    if args.output:
        output = args.output
    elif args.from_draft:
        output = args.from_draft.with_name(args.from_draft.name.replace(".raw.md", "") + ".regen.raw.md")
    else:
        output = DRAFTS_DIR / f"{pack['window']['end']}-sustainability-review.raw.md"

    print(f"Digest prompt {prompt.version} on {prompt.model} (max_tokens {prompt.max_tokens}, effort {prompt.effort})")
    print(f"Window {pack['window']['start']} .. {pack['window']['end']}; trend {trend_days} days; min n {pack_min_n(pack)}")
    print(f"Previous pack: {display_path(previous_path) if previous_path else 'none (first issue)'}")
    print(f"Request sha256 {request_sha256(request)}; worst case ${bound:.4f}")

    refusals = []
    if args.max_cost is not None and bound > args.max_cost:
        refusals.append(f"worst-case cost ${bound:.4f} exceeds --max-cost ${args.max_cost:.4f}")
    if output.exists() and not args.force:
        refusals.append(f"{output} exists (pass --force)")
    if not credentials():
        refusals.append("no API key: set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN)")
    if refusals:
        verb = "Would refuse" if args.dry_run else "Refused"
        for reason in refusals:
            print(f"{verb}: {reason}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"Would write {output}")
        return 0

    # Everything that can fail without the reply is done before the paid call: a reply cannot be
    # regenerated byte for byte, so losing one costs more than its price
    # A view-4 raw draft holds the reply JSON verbatim; its footer is written by the render step
    if prompt.view == 4:
        footer = None
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"Refused: cannot create {output.parent}: {e}", file=sys.stderr)
        return 1

    import anthropic

    from src.labeling.config import llm_cost_usd
    from src.labeling.messages import reply_from_response

    try:
        client = client_factory()
        reply = reply_from_response(client.messages.create(**request))
    except anthropic.APIError as e:
        print(f"API call failed ({type(e).__name__}): {e}", file=sys.stderr)
        return 3
    cost = llm_cost_usd(reply.input_tokens, reply.output_tokens, prompt.model)
    print(f"Reply: {reply.input_tokens} in, {reply.output_tokens} out, ${cost:.4f}, stop_reason {reply.stop_reason}")
    problem = reply_problem(reply, prompt)
    if problem:
        print(f"No draft written: {problem}", file=sys.stderr)
        if prompt.reply_schema is not None and reply.text.strip():
            print("The reply follows:", file=sys.stderr)
            print(reply.text, file=sys.stderr)
        return 2

    generated = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    frontmatter = {
        "digest_prompt_version": prompt.version,
        "digest_model": prompt.model,
        "digest_pack": display_path(pack_path),
        "digest_pack_sha256": pack["content_sha256"],
        "digest_previous_pack": display_path(previous_path) if previous_path else NONE,
        "digest_previous_pack_sha256": previous["content_sha256"] if previous else NONE,
        "digest_trend_days": trend_days,
        "digest_min_n": pack_min_n(pack),
        "digest_system_prompt_hash": prompt.system_hash,
        "digest_user_prompt_hash": prompt.user_hash,
        "digest_request_sha256": request_sha256(request),
        "generated_at": generated,
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        "cost_usd": round(cost, 6),
        "stop_reason": reply.stop_reason,
    }
    try:
        output.write_text(render_draft(frontmatter, reply.text, footer), encoding="utf-8")
    except OSError as e:
        print(f"Could not write {output}: {e}; the reply follows", file=sys.stderr)
        print(reply.text, file=sys.stderr)
        return 4
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
