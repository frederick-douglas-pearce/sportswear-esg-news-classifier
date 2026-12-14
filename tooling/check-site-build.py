#!/usr/bin/env python3
"""Check this repo's posts in a built copy of the Pages site (#342, D071).

`jekyll build` exits 0 on most things that break a post: a layout the site does not
have, frontmatter it cannot read, a post it skips. So `.github/workflows/site-build-check.yml`
builds the site with the posts copied in, and this script reads the built output.

Usage:
    check-site-build.py --site PAGES/_site --log build.log --config PAGES/_config.yml
                        posts/<date>-<slug>.md...

For each post it reports (exit 1) when:

* a line of the build log names the post's file and says ``warning``, ``error`` or
  ``exception``;
* the page is missing at the permalink the site's ``_config.yml`` gives it, or its
  ``twitter:title`` meta tag (the bare ``page.title``) is not the post's title (the site
  writes ``page.title`` unescaped, so a ``"`` in a title breaks the tag; the frontmatter
  contract refuses one);
* the page's ``og:image`` meta tag is not the post's ``og_image``, or that image is
  missing from ``_site/assets/img/``;
* on a post tagged ``digest`` (the kind tag, so a digest that lost its markup is
  reported rather than skipped): the post has no chart figure, or the built page
  differs from the source in its chart figures (``<figure class="digest-figure"
  id="digest-chart-...">``, each holding an ``<svg>``), citation tokens, citation
  anchors, brand headings, Sources entries or brand row, or holds footnote markup.
  Elements are compared, never HTML comments: the production build's minifier may
  strip the ``<!-- digest-chart -->`` markers.

A post dated after the build is reported as a notice only: the workflow builds with
``--future``, and the site shows the post from its first build after that date.

Exit 0 when every post passes, 1 on any finding, 2 on a usage or input error (for
example a missing ``_site``, log, config or post, a post with no frontmatter, a
permalink with a placeholder this script does not handle, or a post-level ``permalink``
or ``slug``). Stdlib only, like the rest of tooling/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Sequence

_POST_NAME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})-(.+)\.md$")
_LOG_PROBLEM = re.compile(r"warning|error|exception", re.IGNORECASE)
_PLACEHOLDER = re.compile(r":([a-z_]+)")
_HANDLED = {"year", "month", "day", "title"}
_DATE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?\s*(?:([+-])(\d{2}):?(\d{2})|Z)?)?$"
)


class InputError(Exception):
    """A usage or input error: exit 2, never a pass."""


def frontmatter(text: str) -> dict[str, object]:
    """Flat ``key: value`` lines, as the frontmatter contract allows.

    Inline lists and double-quoted strings are decoded as JSON (YAML's double-quoted
    escapes are JSON's for what a title holds); single quotes are dropped.
    """
    if not text.startswith("---\n"):
        raise InputError("no frontmatter block")
    end = text.find("\n---\n", 3)
    if end == -1:
        raise InputError("no frontmatter block")
    fields: dict[str, object] = {}
    for line in text[4:end].split("\n"):
        key, sep, raw = line.partition(":")
        if not sep or key != key.strip() or not key:
            continue
        value: object = raw.strip()
        assert isinstance(value, str)
        if (value.startswith("[") and value.endswith("]")) or (
            len(value) >= 2 and value[0] == value[-1] == '"'
        ):
            try:
                value = json.loads(value)
            except ValueError:
                value = value[1:-1] if value.startswith('"') else value
        elif len(value) >= 2 and value[0] == value[-1] == "'":
            value = value[1:-1]
        fields[key] = value
    return fields


def body_of(text: str) -> str:
    end = text.find("\n---\n", 3)
    return text[end + 5 :] if end != -1 else ""


def post_datetime(value: str) -> dt.datetime:
    """The frontmatter date in UTC (a date with no offset is read as UTC).

    The runner's clock and the site's build are UTC (its ``_config.yml`` sets no
    ``timezone``), so the year in the permalink is the UTC year.
    """
    m = _DATE.match(value.strip())
    if not m:
        raise InputError(f"unreadable date {value!r}")
    y, mo, d, h, mi, s, sign, oh, om = m.groups()
    when = dt.datetime(int(y), int(mo), int(d), int(h or 0), int(mi or 0), int(s or 0), tzinfo=dt.timezone.utc)
    if sign:
        offset = dt.timedelta(hours=int(oh), minutes=int(om))
        when -= offset if sign == "+" else -offset
    return when


def permalink_template(config_text: str) -> str:
    for line in config_text.splitlines():
        if line.startswith("permalink:"):
            value = line.partition(":")[2].split("#", 1)[0].strip().strip("\"'")
            names = set(_PLACEHOLDER.findall(value))
            if not value or names - _HANDLED:
                raise InputError(f"permalink {value!r} uses a placeholder this check does not handle")
            return value
    raise InputError("the site's _config.yml has no top-level permalink")


def page_path(site: Path, template: str, post: Path, fields: dict[str, object]) -> Path:
    m = _POST_NAME.match(post.name)
    if not m:
        raise InputError(f"{post.name}: not named <YYYY-MM-DD>-<slug>.md")
    for key in ("permalink", "slug"):
        # Either moves the page off the path computed here (Jekyll's :title is the slug).
        if key in fields:
            raise InputError(f"{post.name}: a post-level {key} is not handled")
    date = fields.get("date")
    when = post_datetime(date) if isinstance(date, str) else post_datetime("-".join(m.groups()[:3]))
    parts = {"year": f"{when.year:04d}", "month": f"{when.month:02d}", "day": f"{when.day:02d}", "title": m.group(4)}
    url = _PLACEHOLDER.sub(lambda p: parts[p.group(1)], template)
    rel = url.strip("/")
    return site / rel / "index.html" if url.endswith("/") else site / rel


class _Collect(HTMLParser):
    """The elements this check compares, from source markup or a built page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.figures: list[str] = []
        self.figures_with_svg: set[str] = set()
        self.tokens = 0
        self.anchors: Counter[str] = Counter()
        self.headings: list[str] = []
        self.sources: list[str] = []
        self.nav = 0
        self.footnotes = 0
        self._open_figure: list[str | None] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        classes = a.get("class", "").split()
        ident = a.get("id", "")
        if tag == "meta":
            key = a.get("property") or a.get("name")
            if key and key not in self.meta:
                self.meta[key] = a.get("content", "")
        elif tag == "figure":
            fid = ident if "digest-figure" in classes and ident.startswith("digest-chart-") else None
            if fid:
                self.figures.append(fid)
            self._open_figure.append(fid)
        elif tag == "svg":
            for fid in self._open_figure:
                if fid:
                    self.figures_with_svg.add(fid)
        elif tag == "sup" and "digest-ref" in classes:
            self.tokens += 1
        elif tag == "a" and a.get("href", "").startswith("#digest-ref-"):
            self.anchors[a["href"]] += 1
        elif tag == "h3" and ident.startswith("digest-brand-"):
            self.headings.append(ident)
        elif tag == "li" and ident.startswith("digest-ref-"):
            self.sources.append(ident)
        elif tag == "nav" and "digest-brands" in classes:
            self.nav += 1
        if "footnotes" in classes or ident.startswith("fnref") or ident.startswith("fn:"):
            self.footnotes += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "figure" and self._open_figure:
            self._open_figure.pop()


def collect(markup: str) -> _Collect:
    parser = _Collect()
    parser.feed(markup)
    parser.close()
    return parser


def digest_problems(source: _Collect, built: _Collect) -> list[str]:
    problems: list[str] = []
    if not source.figures:
        problems.append("tagged digest but its source holds no chart figure (digest-chart-*)")
    if sorted(built.figures) != sorted(source.figures):
        problems.append(f"chart figures differ: source {sorted(source.figures)}, built {sorted(built.figures)}")
    missing_svg = sorted(f for f in built.figures if f not in built.figures_with_svg)
    if missing_svg:
        problems.append(f"chart figures with no <svg> in the built page: {missing_svg}")
    if built.tokens != source.tokens:
        problems.append(f"citation tokens: source {source.tokens}, built {built.tokens}")
    if built.anchors != source.anchors:
        problems.append("citation anchors (#digest-ref-*) differ between source and built page")
    if built.headings != source.headings:
        problems.append(f"brand headings differ: source {source.headings}, built {built.headings}")
    if built.sources != source.sources:
        problems.append(f"Sources entries differ: source {len(source.sources)}, built {len(built.sources)}")
    if built.nav != source.nav:
        problems.append(f"brand rows (nav.digest-brands): source {source.nav}, built {built.nav}")
    if built.footnotes:
        problems.append("the built page holds footnote markup")
    return problems


def check_post(post: Path, site: Path, template: str, log_lines: list[str], now: dt.datetime) -> tuple[list[str], list[str]]:
    """(problems, notices) for one post."""
    text = post.read_text(encoding="utf-8")
    try:
        fields = frontmatter(text)
    except InputError as err:
        raise InputError(f"{post.name}: {err}") from None
    problems: list[str] = []
    notices: list[str] = []

    for line in log_lines:
        if post.name in line and _LOG_PROBLEM.search(line):
            problems.append(f"build log: {line.strip()}")

    date = fields.get("date")
    if isinstance(date, str) and post_datetime(date) > now:
        notices.append(
            f"dated {date}, after this build: built with --future here; the site shows it from its first build after that time"
        )

    page = page_path(site, template, post, fields)
    if not page.is_file():
        problems.append(f"no built page at {page.relative_to(site)} (skipped by the build, or its permalink differs)")
        return problems, notices
    built = collect(page.read_text(encoding="utf-8"))

    title = fields.get("title")
    shown = html.unescape(built.meta.get("twitter:title", ""))
    if not isinstance(title, str) or shown != title:
        why = " (the site writes page.title unescaped, so a '\"' in it breaks the tag)" if '"' in str(title) else ""
        problems.append(f"page title {shown!r} is not the post's title {title!r}{why}")

    og_image = fields.get("og_image")
    og_meta = html.unescape(built.meta.get("og:image", ""))
    if not isinstance(og_image, str) or og_meta != og_image:
        problems.append(f"og:image {og_meta!r} is not the post's og_image {og_image!r}")
    elif not (site / "assets" / "img" / og_image.rsplit("/", 1)[-1]).is_file():
        problems.append(f"OG image {og_image.rsplit('/', 1)[-1]} is not in the built assets/img/")

    tags = fields.get("tags")
    if isinstance(tags, list) and "digest" in tags:
        problems += digest_problems(collect(body_of(text)), built)
    return problems, notices


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("posts", nargs="+", type=Path, help="this repo's dated posts")
    ap.add_argument("--site", required=True, type=Path, help="the built _site directory")
    ap.add_argument("--log", required=True, type=Path, help="the jekyll build's output")
    ap.add_argument("--config", required=True, type=Path, help="the site's _config.yml")
    args = ap.parse_args(argv)
    try:
        for path, what in ((args.site, "_site"), (args.log, "build log"), (args.config, "_config.yml")):
            if not (path.is_dir() if what == "_site" else path.is_file()):
                raise InputError(f"{what} not found: {path}")
        template = permalink_template(args.config.read_text(encoding="utf-8"))
        log_lines = args.log.read_text(encoding="utf-8", errors="replace").splitlines()
        now = dt.datetime.now(dt.timezone.utc)
        failed = 0
        for post in args.posts:
            if not post.is_file():
                raise InputError(f"post not found: {post}")
            problems, notices = check_post(post, args.site, template, log_lines, now)
            for notice in notices:
                print(f"::notice::{post.name}: {notice}")
            if problems:
                failed += 1
                print(f"FAIL {post.name}")
                for problem in problems:
                    print(f"  - {problem}")
            else:
                print(f"ok   {post.name}")
    except InputError as err:
        print(f"::error::check-site-build: {err}", file=sys.stderr)
        return 2
    if failed:
        print(
            f"::error::{failed} post(s) do not build correctly on the Pages site. Fix the post; "
            "a pages-sync publish is recovered by a dispatch from main, never a re-run (#320)."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
