#!/usr/bin/env python3
"""Helpers the `sustainability-review` skill runs for one issue (#313, D056).

`predecessor` finds the previous issue's pack: the latest pack committed under
`data/digest_packs/` in `origin/main`'s tree (never the working tree, never `drafts/`). On a `main`
that passes #329's series check every committed pack belongs to exactly one digest post and
windows advance with post date, so the latest pack by window end is the latest digest post's pack;
posts are not parsed. It refuses when the fetch fails (no fallback to a stale ref), when an entry
is not a regular file or its name is not `<window.end>.json`, when the pack fails its checks, and
when the new window does not start after the pack's window ends. The pack is copied to the
gitignored `data/digest_packs/drafts/main-<its window end>.json`, named for itself so it is never
mistaken for the new issue's pack, and its `min_n` and trend lengths are printed as the new pack's
defaults.

`check` runs the quote and link check (`src/digest/claims.py`) on a draft or a post against its
pack. It refuses a pack whose hash does not match the `digest_pack_sha256` the file records: a raw
draft's or working copy's JSON frontmatter, or a post's YAML frontmatter, where the field is
required. It also reports Liquid tags, kramdown attribute lists and extensions, and `$$` math
anywhere after the frontmatter, by file line (#337), except inside a chart block, which the chart
pass below checks instead. `--write-input` also writes the request the
raw draft was made from, its system prompt and its user message
(rebuilt as `draft_digest.py --from-draft` rebuilds it), for the claim-check reader, which needs
the rules to tell wording they require from a claim; it refuses an existing file, so it can never
replace the raw draft. `--context` reads the article text of each quote whose
excerpt does not name its brand or that matched only an article the paragraph does not link, and
prints the passage around the excerpt and the nearest mention of the brand (on a view-4 file, for a
quote in a brand section, the section's brand), the evidence the owner
needs before a paraphrase replaces the quote (D056 §1); it decides nothing. A quote with no matching
excerpt has no passage to show: a paraphrase of it needs the source article.

`check` also verifies the issue's charts (#359, D064): each block between
`<!-- digest-chart: <id> -->` markers must equal what the pack generates from the trend table the
file's `digest_trend_days` names (`src/digest/charts.py`), and a post on a schema 1.1 pack must
hold every chart (the funnel, the weekly totals, one per window brand); a draft has only the
charts it holds verified. The blocks are blanked before the quote check reads the prose, keeping
line numbers.

`charts` writes those blocks into a post or working copy between its markers (`--write`, every byte
outside the markers unchanged, written atomically), reporting each expected chart with no marker;
the trend table and the pack hash come from the file's frontmatter, and a pack other than the
recorded one is refused. `--preview` writes a standalone page showing each chart on the site's
light and dark backgrounds and at a phone's width.

`render` writes the working copy of a view-4 raw draft (#360, D065), whose body is the model's reply
JSON: the post body code writes around the reply (`src/digest/render.py`), with its citations
numbered and its Sources list and brand row written. It refuses an existing `--out`, so the raw
draft is never replaced, and a reply whose brands, keys or strings the pack does not admit.

`refs` numbers the citation tokens of a view-4 working copy or post by first citation and writes its
Sources list and "Brands in this issue" row between their markers (`--write`, every other byte
unchanged, written atomically; `src/digest/refs.py`), and reports what differs without `--write`.
Run it after any edit that adds, moves or removes a citation, before `charts --write` and `check`.

`check` on a view-4 file (its `digest_prompt_version` reads view 4) also reports citation markup
that `refs --write` would change (`REFS`), blanks the two blocks before the quote check, and counts
a token's articles as linked by its paragraph; on a raw view-4 draft it refuses ("render first").
On any other file it reports a refs or nav marker and any citation token (`REFS`) and blanks nothing.
On a view-4 file it also reads the brand sections (`SECTION`, #361, D067): their structure, each
tag line against the pack's labels, a paragraph with text after its last citation token, a token
citing an article not labeled for the section's brand, a quote whose excerpt is not stored under
the section's brand naming it, an indented code line, and in the body an inline link,
citation-like text that is not a token and a backtick; and each brand chart must sit in its
brand's section (`CHART`). From `## Sources` to the end, a view-4 file must be exactly what the
render step writes (`LAYOUT`, #335, D068): the Sources block, the weekly heading and chart, and
the methods footer byte for byte with one newline after it and nothing else; the block contents
are `REFS` and `CHART`'s. A view-4 file that records no `digest_trend_days` is refused. In every view a quote that holds a
quotation of its own is reported (`QUOTE`), for the owner to cut it to the speaker's words, and so
is a quote that dropped quotation marks its excerpt holds (#370, D070). In every view, a run of 8 or
more words of prose, outside quotation marks (as the check pairs them; link text joins the words
around it), that a window article's title, description, lede or excerpt (or a positive item's
title) holds verbatim is reported per sentence with each source's citation key, field and URL
(`COPY`, #370, D070), for the owner to rewrite, quote (an excerpt only) or drop. The order of these checks is
`src/digest/postcheck.py`'s `check_text`.
On a post it reports the render step's headline and owner-note comments if either is left
(`PLACEHOLDER`).

`card` writes the issue's OG-card brief from its pack (`src/digest/card.py`, #343, #365, D069):
the funnel chart's three counts and the methods footer's count after near-duplicate removal, then
each window brand with its ESG items in this issue, worded as the post states them. `--trend-days`
names the trend table the window brands are read from, the post's `digest_trend_days` (required
when the pack holds several tables). It refuses an existing `--out` unless `--force`.

Writes nothing but that copy, the `--write-input` file, the `render` working copy, the `refs` and
`charts` file, the `card` brief, the chart preview, and stdout.

Exit codes: 0 done (predecessor found or none; check or charts found nothing); 1 findings; 2 refused
(including a database error under `--context`).

Usage:
    uv run python scripts/digest_issue.py predecessor --end 2026-12-17
    uv run python scripts/digest_issue.py check --draft social/drafts/<end>-sustainability-review.md
    uv run python scripts/digest_issue.py check --draft posts/<post>.md --pack data/digest_packs/<end>.json
    uv run python scripts/digest_issue.py check --draft <raw.md> --write-input <scratch file>
    uv run python scripts/digest_issue.py check --draft <working copy> --context   # needs the database
    uv run python scripts/digest_issue.py render --draft social/drafts/<end>-sustainability-review.raw.md --out social/drafts/<end>-sustainability-review.md
    uv run python scripts/digest_issue.py refs --pack data/digest_packs/drafts/<end>.json --post posts/<post>.md --write
    uv run python scripts/digest_issue.py charts --pack data/digest_packs/drafts/<end>.json --post posts/<post>.md --write --preview <scratch>.html
    uv run python scripts/digest_issue.py card --pack data/digest_packs/drafts/<end>.json --trend-days 91 --out posts/images/<slug>/og-card.toml
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.digest import refs as digest_refs  # noqa: E402
from src.digest.card import card_brief  # noqa: E402
from src.digest.charts import (  # noqa: E402
    fill,
    parse_markers,
    preview,
    render_blocks,
    verify,
)
from src.digest.changes import (  # noqa: E402
    DigestInputError,
    check_pack,
    check_predecessor,
    load_pack,
    pack_min_n,
    select_trend_days,
)
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from src.digest.claims import (  # noqa: E402
    NOT_NAMING,
    NOT_NAMING_SECTION,
    OTHER_ARTICLE,
    excerpt_context,
    render_context,
    render_report,
)
from src.digest.draft import (  # noqa: E402
    NONE,
    build_request,
    check_regeneration,
    display_path,
    draft_body,
    load_prompt,
    read_frontmatter,
    resolve_recorded_path,
)
from src.digest.postcheck import check_text  # noqa: E402
from src.digest.render import render as render_working_copy  # noqa: E402
from src.digest.pack import DEFAULT_WINDOW_DAYS, window_start  # noqa: E402

PROJECT_ROOT = Path(__file__).parent.parent
PUBLISHED = "data/digest_packs"
DRAFTS_DIR = PROJECT_ROOT / PUBLISHED / "drafts"
REGULAR_FILE = "100644"
_PACK_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")

EXIT_OK, EXIT_FINDINGS, EXIT_REFUSED = 0, 1, 2

GitRunner = Callable[[list[str]], subprocess.CompletedProcess]


def run_git(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True)


def select_predecessor(listing: str) -> tuple[str, str] | None:
    """The latest published pack in a non-recursive `git ls-tree` listing of `data/digest_packs/`:
    (path, window end), or None when there is none. Refuses an entry that is not a regular file and
    a `.json` whose name is not a date; subtrees (`drafts/`) and other files are not packs."""
    found: list[tuple[str, str]] = []
    for line in listing.splitlines():
        if not line.strip():
            continue
        meta, _, path = line.partition("\t")
        mode, kind, _sha = meta.split()
        name = path.rsplit("/", 1)[-1]
        if kind == "tree" or not name.endswith(".json"):
            continue
        if mode != REGULAR_FILE:
            raise DigestInputError(f"{path} on main is not a regular file (mode {mode})")
        match = _PACK_NAME.match(name)
        if not match:
            raise DigestInputError(f"{path} on main is not named <window end>.json")
        found.append((path, match.group(1)))
    return max(found, key=lambda item: item[1]) if found else None


def check_published(pack: dict[str, Any], end_from_name: str) -> dict[str, Any]:
    """A pack read from main: its checks pass and its window ends on the date its name says.
    (#334 will give one strict reader; until then `check_pack`, as drafting itself refuses on it.)"""
    check_pack(pack, "previous pack")
    if pack.get("window", {}).get("end") != end_from_name:
        raise DigestInputError(
            f"previous pack {end_from_name}.json has window end {pack.get('window', {}).get('end')!r}"
        )
    return pack


def write_copy(target: Path, data: bytes) -> None:
    """Write the predecessor's copy; an existing file with other bytes is refused, not replaced."""
    if target.exists():
        if target.read_bytes() != data:
            raise DigestInputError(f"{display_path(target)} exists with other bytes; not replaced")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def predecessor(
    end: date, days: int, remote: str = "origin", branch: str = "main",
    git: GitRunner = run_git, drafts_dir: Path = DRAFTS_DIR,
) -> dict[str, Any] | None:
    """Find, check and copy the previous issue's pack; None when main has none (first issue)."""
    # An explicit refspec, so the remote-tracking ref is updated whatever remote.<name>.fetch says
    fetched = git(["fetch", remote, f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}"])
    if fetched.returncode != 0:
        first = (fetched.stderr or b"").decode(errors="replace").strip().splitlines()[:1]
        raise DigestInputError(f"git fetch {remote} {branch} failed: {first[0] if first else 'no stderr'}")
    ref = f"{remote}/{branch}"
    listing = git(["ls-tree", ref, f"{PUBLISHED}/"])
    if listing.returncode != 0:
        raise DigestInputError(f"git ls-tree {ref} failed")
    selected = select_predecessor(listing.stdout.decode())
    if selected is None:
        return None
    path, end_from_name = selected
    shown = git(["show", f"{ref}:{path}"])
    if shown.returncode != 0:
        raise DigestInputError(f"git show {ref}:{path} failed")
    try:
        pack = json.loads(shown.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise DigestInputError(f"{path} on main is not JSON: {e}") from e
    if not isinstance(pack, dict):
        raise DigestInputError(f"{path} on main is not a JSON object")
    check_published(pack, end_from_name)
    start = window_start(end, days)
    check_predecessor(pack, {"window": {"start": start.isoformat()}})
    target = drafts_dir / f"main-{end_from_name}.json"
    write_copy(target, shown.stdout)
    return {
        "path": target,
        "window_end": end_from_name,
        "min_n": pack_min_n(pack),
        "trend_days": sorted(int(d) for d in pack.get("trends", {})),
        "content_sha256": pack["content_sha256"],
        "new_window_start": start.isoformat(),
    }


def prompt_input(fields: dict[str, Any], pack: dict[str, Any]) -> str:
    """The request a raw draft was made from, its system prompt then its user message, rebuilt and
    checked against the draft's recorded hashes (as `draft_digest.py --from-draft` does)."""
    prompt = load_prompt(fields["digest_prompt_version"])
    previous_recorded = fields["digest_previous_pack"]
    previous = None if previous_recorded == NONE else load_pack(resolve_recorded_path(previous_recorded), "previous pack")
    trend_days = select_trend_days(pack, int(fields["digest_trend_days"]))
    request = build_request(prompt, pack, previous, trend_days)
    check_regeneration(fields, prompt, pack, previous, request)
    return (
        f"<system_prompt>\n{request['system']}\n</system_prompt>\n\n"
        f"<user_message>\n{request['messages'][0]['content']}\n</user_message>\n"
    )


def fetch_article_text(article_ids: list[str]) -> dict[str, str | None]:
    """The stored scraped text of each article (``articles.full_content``); read-only."""
    from sqlalchemy import text

    from src.data_collection.database import db

    with db.get_session() as session:
        rows = session.execute(
            text("SELECT id::text, full_content FROM articles WHERE id::text = ANY(:ids)"),
            {"ids": list(article_ids)},
        ).all()
    return {row[0]: row[1] for row in rows}


# Quote statuses that carry excerpts to show in context; an unmatched quote has none
CONTEXT_STATUSES = (NOT_NAMING, NOT_NAMING_SECTION, OTHER_ARTICLE)


def yaml_field(text: str, key: str) -> str | None:
    """One scalar from a post's YAML frontmatter (``key: value``, quotes stripped), or None;
    refused when the key appears more than once. Enough for the hex hash a digest post records;
    not a YAML parser."""
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    values = []
    for line in text[4 : end if end >= 0 else 0].splitlines():
        name, sep, value = line.partition(":")
        if sep and name.strip() == key:
            values.append(value.strip().strip("'\"") or None)
    if len(values) > 1:
        # Jekyll reads the last; this check would read the first. Refuse rather than guess.
        raise DigestInputError(f"{key} appears {len(values)} times in the frontmatter")
    return values[0] if values else None


def render_contexts(result, fetch: Callable[[list[str]], dict[str, str | None]]) -> str:
    """The context block for every quote in ``CONTEXT_STATUSES``: an excerpt that does not name
    its brand, one not stored under its view-4 section's brand naming it, or a match only in an
    article the paragraph does not link. A quote in a brand section is searched for the section's
    brand (the question its finding asks is whether the quote is about that brand); any other for
    the brand its excerpt is stored under."""
    flagged = [(q, m) for q in result.quotes if q.status in CONTEXT_STATUSES for m in q.matches]
    lines = [
        "",
        "Context for each quote whose excerpt does not name its brand (in a brand section, the "
        "section's brand) or that matched only an article the paragraph does not link (from the "
        "stored article text):",
    ]
    if not flagged:
        return "\n".join(lines + ["  (none)"])
    texts = fetch(sorted({m.article_id for _, m in flagged}))
    for quote, match in flagged:
        brand = quote.section or match.brand
        content = texts.get(match.article_id)
        context = excerpt_context(content, match.excerpt, brand) if content else None
        lines.append(render_context(quote, match, context, brand))
    return "\n".join(lines)


def check(
    draft: Path, pack_path: Path | None, write_input: Path | None, context: bool = False,
    fetch: Callable[[list[str]], dict[str, str | None]] | None = None,
) -> int:
    text = draft.read_text(encoding="utf-8").replace("\r\n", "\n")
    post = False
    try:
        fields = read_frontmatter(text)
    except DigestInputError:
        # A post's YAML frontmatter: --pack names the pack, and the post must record its hash
        post = True
        fields = {"digest_pack_sha256": yaml_field(text, "digest_pack_sha256")}
        if fields["digest_pack_sha256"] is None:
            raise DigestInputError(f"{draft} records no digest_pack_sha256; is it a digest post?")
    if pack_path is None:
        if post or "digest_pack" not in fields:
            raise DigestInputError(f"{draft} records no digest_pack; pass --pack")
        pack_path = resolve_recorded_path(fields["digest_pack"])
    pack = load_pack(pack_path, "pack")
    recorded = fields.get("digest_pack_sha256")
    if recorded is not None and recorded != pack["content_sha256"]:
        raise DigestInputError(
            f"draft records digest_pack_sha256 {recorded}, the pack is {pack['content_sha256']}"
        )
    if write_input is not None:
        if post or "digest_prompt_version" not in fields:
            raise DigestInputError("--write-input needs a raw draft's frontmatter")
        if write_input.exists():
            raise DigestInputError(f"--write-input {write_input} exists; not replaced")
        write_input.write_text(prompt_input(fields, pack), encoding="utf-8")
        print(f"Request (system prompt and user message) written to {write_input}")
    trend_raw = yaml_field(text, "digest_trend_days") if post else fields.get("digest_trend_days")
    trend_days = _trend_days(trend_raw)
    version = yaml_field(text, "digest_prompt_version") if post else fields.get("digest_prompt_version")
    prompt = load_prompt(version) if version is not None else None
    view4 = prompt is not None and prompt.view == 4
    if view4 and trend_days is None:
        raise DigestInputError(f"{draft} records no digest_trend_days, which its brand row and sections are read from")
    if view4 and not post and draft_body(text).lstrip().startswith("{"):
        raise DigestInputError(
            f"{draft} is a raw view-4 draft (the reply JSON); run digest_issue.py render --draft {draft} --out <working copy>"
        )
    checked = check_text(text, pack, trend_days, prompt=prompt, post=post)
    result = checked.result
    print(f"Pack: {display_path(pack_path)} ({pack['content_sha256'][:12]})")
    print(render_report(result))
    print(render_chart_findings(checked.charts))
    if view4 or checked.refs:
        print("\n".join([f"Citations: {len(checked.refs)} finding(s)"] + [f"  REFS {f}" for f in checked.refs]))
    if view4:
        print("\n".join([f"Layout: {len(checked.layout)} finding(s)"] + [f"  LAYOUT {f}" for f in checked.layout]))
    if post:
        print("\n".join([f"Placeholders: {len(checked.placeholders)} finding(s)"] + [f"  PLACEHOLDER {f}" for f in checked.placeholders]))
    if context:
        print(render_contexts(result, fetch or fetch_article_text))
    return EXIT_OK if checked.clean else EXIT_FINDINGS


def _trend_days(value: Any) -> int | None:
    """A frontmatter ``digest_trend_days`` as an int, None when absent."""
    if value is None:
        return None
    if isinstance(value, bool) or not str(value).isdigit():
        raise DigestInputError(f"digest_trend_days {value!r} is not a whole number of days")
    return int(value)


def render_chart_findings(findings: list[str]) -> str:
    return "\n".join([f"Charts: {len(findings)} finding(s)"] + [f"  CHART {f}" for f in findings])


def file_fields(text: str, path: Path) -> tuple[str, int | None]:
    """The pack hash and trend table a raw draft, working copy or post records."""
    try:
        fields = read_frontmatter(text)
        recorded, trend_raw = fields.get("digest_pack_sha256"), fields.get("digest_trend_days")
    except DigestInputError:
        recorded, trend_raw = yaml_field(text, "digest_pack_sha256"), yaml_field(text, "digest_trend_days")
    if recorded is None:
        raise DigestInputError(f"{path} records no digest_pack_sha256; is it a digest post?")
    return recorded, _trend_days(trend_raw)


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one rename, so an interrupted write leaves the old file;
    the file keeps its permissions. A symlink is refused rather than replaced by a regular file."""
    if path.is_symlink():
        raise DigestInputError(f"{path} is a symlink; only a regular file is written")
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def charts(pack_path: Path, post: Path, write: bool, preview_path: Path | None) -> int:
    raw = post.read_text(encoding="utf-8")
    if "\r" in raw:
        raise DigestInputError(f"{post} has CR line endings; charts writes LF files only")
    pack = load_pack(pack_path, "pack")
    recorded, trend_days = file_fields(raw, post)
    if recorded != pack["content_sha256"]:
        raise DigestInputError(f"{post} records digest_pack_sha256 {recorded}, the pack is {pack['content_sha256']}")
    if trend_days is None:
        raise DigestInputError(f"{post} records no digest_trend_days, which the charts are drawn from")
    blocks = render_blocks(pack, trend_days)
    text = raw
    if write:
        text, _missing = fill(raw, blocks)
        source = f"{display_path(pack_path)} ({pack['content_sha256'][:12]}, {trend_days}-day table)"
        if text != raw:
            write_atomic(post, text)
            print(f"Charts written into {display_path(post)} from {source}")
        elif not parse_markers(raw)[0]:
            print(f"No chart markers in {display_path(post)}; nothing written")
        else:
            print(f"Charts in {display_path(post)} already match {source}; nothing written")
    if preview_path is not None:
        preview_path.write_text(preview(blocks, f"Charts for {post.name}"), encoding="utf-8")
        print(f"Preview (light, dark and phone width) written to {preview_path}")
    findings = verify(text, blocks, require_all=True)
    print(render_chart_findings(findings))
    return EXIT_OK if not findings else EXIT_FINDINGS


def render(draft: Path, out: Path, pack_path: Path | None) -> int:
    raw = draft.read_text(encoding="utf-8")
    if "\r" in raw:
        raise DigestInputError(f"{draft} has CR line endings")
    if out.exists() or out.is_symlink():
        raise DigestInputError(f"--out {out} exists; not replaced")
    fields = read_frontmatter(raw)
    if pack_path is None:
        pack_path = resolve_recorded_path(fields["digest_pack"])
    pack = load_pack(pack_path, "pack")
    if fields.get("digest_pack_sha256") != pack["content_sha256"]:
        raise DigestInputError(
            f"{draft} records digest_pack_sha256 {fields.get('digest_pack_sha256')}, the pack is {pack['content_sha256']}"
        )
    trend_days = _trend_days(fields.get("digest_trend_days"))
    if trend_days is None:
        raise DigestInputError(f"{draft} records no digest_trend_days")
    text = render_working_copy(raw, pack, trend_days, load_prompt(fields["digest_prompt_version"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)
    print(f"Working copy written to {display_path(out)} from {display_path(draft)}")
    print(f"Next: edit it, then refs --write, charts --write and check (pack {display_path(pack_path)})")
    return EXIT_OK


def refs(pack_path: Path, post: Path, write: bool) -> int:
    raw = post.read_text(encoding="utf-8")
    if "\r" in raw:
        raise DigestInputError(f"{post} has CR line endings; refs writes LF files only")
    pack = load_pack(pack_path, "pack")
    recorded, trend_days = file_fields(raw, post)
    if recorded != pack["content_sha256"]:
        raise DigestInputError(f"{post} records digest_pack_sha256 {recorded}, the pack is {pack['content_sha256']}")
    if trend_days is None:
        raise DigestInputError(f"{post} records no digest_trend_days, which its brand row is drawn from")
    text = raw
    if write:
        try:
            text, _missing = digest_refs.fill(raw, pack, trend_days)
        except digest_refs.RefsError as e:
            raise DigestInputError(str(e)) from e
        if text != raw:
            write_atomic(post, text)
            print(f"Citations numbered and blocks written in {display_path(post)}")
        else:
            print(f"Citations in {display_path(post)} already match; nothing written")
    findings = digest_refs.verify(text, pack, trend_days)
    print("\n".join([f"Citations: {len(findings)} finding(s)"] + [f"  REFS {f}" for f in findings]))
    return EXIT_OK if not findings else EXIT_FINDINGS


def card(pack_path: Path, out: Path, trend_days: int | None, force: bool) -> int:
    pack = load_pack(pack_path, "pack")
    if out.exists() and not force:
        raise DigestInputError(f"--out {out} exists; pass --force to replace it")
    text = card_brief(pack, trend_days)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Card brief written to {display_path(out)} from {display_path(pack_path)} ({pack['content_sha256'][:12]})")
    print(f"Render: uv run tooling/render-og-card.py {display_path(out)}")
    return EXIT_OK


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("predecessor", help="Find and copy the previous issue's pack from origin/main")
    pre.add_argument("--end", type=date.fromisoformat, required=True, help="The new issue's window end")
    pre.add_argument("--days", type=int, default=DEFAULT_WINDOW_DAYS, help=f"The new window's length (default {DEFAULT_WINDOW_DAYS})")
    chk = sub.add_parser("check", help="Check a draft's or post's links, quotes and copied article text against its pack")
    chk.add_argument("--draft", type=Path, required=True, help="Raw draft, working copy or post")
    chk.add_argument("--pack", type=Path, help="The pack (default: the draft's digest_pack)")
    chk.add_argument("--write-input", type=Path, help="Also write the request the raw draft was made from (its system prompt and user message)")
    chk.add_argument("--context", action="store_true", help="Show each flagged quote's article passage and nearest brand mention (reads the database)")
    cht = sub.add_parser("charts", help="Write the issue's charts into a post between its chart markers")
    cht.add_argument("--pack", type=Path, required=True, help="The issue's pack (the post's digest_pack_sha256)")
    cht.add_argument("--post", type=Path, required=True, help="The post or working copy holding the markers")
    cht.add_argument("--write", action="store_true", help="Fill the markers in place (otherwise report only)")
    cht.add_argument("--preview", type=Path, help="Also write a page showing each chart on light and dark backgrounds and at a phone's width")
    rnd = sub.add_parser("render", help="Write the working copy of a view-4 raw draft")
    rnd.add_argument("--draft", type=Path, required=True, help="The raw draft (the reply JSON after its frontmatter)")
    rnd.add_argument("--out", type=Path, required=True, help="The working copy to write (refused if it exists)")
    rnd.add_argument("--pack", type=Path, help="The pack (default: the draft's digest_pack)")
    rfs = sub.add_parser("refs", help="Number a view-4 post's citations and write its Sources list and brand row")
    rfs.add_argument("--pack", type=Path, required=True, help="The issue's pack (the post's digest_pack_sha256)")
    rfs.add_argument("--post", type=Path, required=True, help="The post or working copy")
    rfs.add_argument("--write", action="store_true", help="Write in place (otherwise report only)")
    crd = sub.add_parser("card", help="Write the issue's OG-card brief from its pack")
    crd.add_argument("--pack", type=Path, required=True, help="The issue's pack")
    crd.add_argument("--out", type=Path, required=True, help="The brief, posts/images/<slug>/og-card.toml")
    crd.add_argument("--trend-days", type=int, help="The post's digest_trend_days (required when the pack holds several tables)")
    crd.add_argument("--force", action="store_true", help="Replace an existing --out")
    args = parser.parse_args(argv)
    if args.command == "predecessor" and args.days < 1:
        parser.error("--days must be at least 1")
    return args


def main(argv: list[str] | None = None, git: GitRunner = run_git) -> int:
    args = parse_args(argv)
    try:
        if args.command == "check":
            return check(args.draft, args.pack, args.write_input, args.context)
        if args.command == "card":
            return card(args.pack, args.out, args.trend_days, args.force)
        if args.command == "charts":
            return charts(args.pack, args.post, args.write, args.preview)
        if args.command == "render":
            return render(args.draft, args.out, args.pack)
        if args.command == "refs":
            return refs(args.pack, args.post, args.write)
        found = predecessor(args.end, args.days, git=git)
    except (DigestInputError, OSError, KeyError, TypeError, ValueError, SQLAlchemyError) as e:
        print(f"Refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    if found is None:
        print("Previous pack: none (no pack on origin/main; this is the first issue)")
        return EXIT_OK
    print(f"Previous pack: {display_path(found['path'])} (window end {found['window_end']}, {found['content_sha256'][:12]})")
    print(f"New window starts {found['new_window_start']}, after it")
    print(f"Defaults for build_digest_pack.py: --min-n {found['min_n']} --trend-days {','.join(map(str, found['trend_days']))}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
