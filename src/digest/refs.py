"""A digest post's numbered references: citation keys, the inline citation token, and the
code-written Sources list and brand row (#360, D065).

The model cites by key, never by URL or number. ``citation_keys`` is the one map from key to
article, shared by the prompt view, the render step, this module and the claim check: ``a1``,
``a2``, ... are the pack's window articles in pack order, and ``p1``, ``p2``, ... the positive items
that are not window articles (a fallback from the trend window), in pack order, one key per article.

In the post a citation point is one generated token,

    <sup class="digest-ref"><a href="#digest-ref-a2">1</a>, <a href="#digest-ref-a5">2</a></sup>

whose links carry the keys and whose numbers are the order of each key's first citation. Two
blocks are written by code between marker lines, each alone on its line with a blank line before
the opener and after the closer, like the charts (D064):

- ``<!-- digest-refs -->`` ... ``<!-- /digest-refs -->``: the Sources list, one ``<li
  id="digest-ref-<key>">`` per cited key in number order, each the article's linked title, source
  and date;
- ``<!-- digest-nav -->`` ... ``<!-- /digest-nav -->``: the "Brands in this issue" row, one link per
  window brand (the trend table's ``brand_items`` keys), alphabetical, to the brand's heading,
  ``<h3 id="digest-brand-<slug>">``.

``fill`` renumbers every token and writes both blocks; ``verify`` reports a token, block or marker
that differs from what ``fill`` would write; ``excise`` blanks both blocks (keeping line numbers) so
the prose check reads the prose alone. Text inside an HTML comment, a chart block or one of these
blocks is not prose: a token there is neither numbered nor listed. Third-party titles and sources
are HTML-escaped and their braces written as entities, so nothing in a generated block reaches
Liquid (D058).

``sections`` reads the brand sections a view-4 post holds, between ``## What the news said`` and
``## Sources``, split only at generated brand headings, and reports structure this reader and
kramdown could read differently (#361, D067); it is the one reader of the sections, and
``section_at`` names the section a line is in for the claim check and the chart check. ``bounds``
is its lookup of the two bounding headings, shared with the check of the code-written tail after
``## Sources`` (#335, D068).

``placeholders`` finds the render step's two comments a post must not keep: the working headline
and the owner-note scaffold.

Pure: no I/O, and no import from another ``src.digest`` module.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

KEY = r"[ap][1-9][0-9]*"
_ANCHOR = r'<a href="#digest-ref-(' + KEY + r')">([0-9]+)</a>'
TOKEN = re.compile(r'<sup class="digest-ref">' + _ANCHOR + r"(?:, " + _ANCHOR.replace("(", "(?:") + r")*</sup>")
_TOKEN_ANCHOR = re.compile(_ANCHOR)
# Anything that names the token's class or anchor prefix; outside a well-formed token it is malformed
_TOKEN_LIKE = re.compile(r"digest-ref\b(?!s)")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# A link the Sources list may carry: http(s), no whitespace, quote, angle bracket or control character
SAFE_URL = re.compile(r"https?://[^\s\"'<>\x00-\x1f\x7f]+\Z", re.IGNORECASE)

REFS, NAV = "refs", "nav"
BLOCKS = (NAV, REFS)
_CHART_OPEN = re.compile(r"^<!-- digest-chart: .* -->$")
_CHART_CLOSE = "<!-- /digest-chart -->"
SCROLL_MARGIN_PX = 66  # the site's fixed navbar, so a jumped-to source is not hidden under it
NAV_LABEL = "Brands in this issue"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# The headings that bound the brand sections (render writes both, once each)
NEWS_HEADING = "## What the news said"
SOURCES_HEADING = "## Sources"
# A line kramdown renders as a heading or a rule: ATX (also after list markers, as a list item's
# heading), a setext underline, a thematic break (one looks like the other), or an HTML heading
# anywhere on the line
_ANY_HEADING = re.compile(
    r"^ {0,3}(?:(?:[-*+]|\d+[.)])[ \t]+)*#{1,6}(?:[ \t]|$)|^ {0,3}(?:=+[ \t]*$|-+[ \t]*$|(?:[-*_][ \t]*){3,}$)"
    r"|<h[1-6][\s>]",
    re.IGNORECASE,
)

HEADLINE_PLACEHOLDER = "<!-- HEADLINE:"
OWNER_NOTE_PLACEHOLDER = "<!-- OWNER NOTE"


class RefsError(ValueError):
    """Citation markup ``fill`` refuses to number."""


def open_marker(name: str) -> str:
    return f"<!-- digest-{name} -->"


def close_marker(name: str) -> str:
    return f"<!-- /digest-{name} -->"


def slug(name: str) -> str:
    """The id fragment for a brand or chart id: lowercase, runs of other characters as one hyphen."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def escape(text: str) -> str:
    """HTML-escaped, with braces as entities so no Liquid tag can form (D058)."""
    return html.escape(text, quote=True).replace("{", "&#123;").replace("}", "&#125;")


def token(keys: list[str], numbers: dict[str, int] | None = None) -> str:
    """The citation token for ``keys``; numbers default to 0 until ``fill`` numbers them."""
    numbers = numbers or {}
    anchors = ", ".join(f'<a href="#digest-ref-{k}">{numbers.get(k, 0)}</a>' for k in keys)
    return f'<sup class="digest-ref">{anchors}</sup>'


def token_keys(match: re.Match) -> list[str]:
    return [m.group(1) for m in _TOKEN_ANCHOR.finditer(match.group(0))]


def brand_heading(brand: str) -> str:
    return f'<h3 id="digest-brand-{slug(brand)}">{escape(brand)}</h3>'


# ---------------------------------------------------------------- keys


def citation_keys(pack: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every citable key and its article: url, title, source, date (YYYY-MM-DD or None), id."""
    keys: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for i, article in enumerate(pack.get("articles") or [], start=1):
        keys[f"a{i}"] = {
            "url": article["url"],
            "title": article.get("title") or article["url"],
            "source": article.get("source"),
            "date": (article.get("published_at") or "")[:10] or None,
            "article_id": article.get("id"),
        }
        seen.add(article.get("id"))
    n = 0
    for item in (pack.get("positive_items") or {}).get("items") or []:
        if item.get("article_id") in seen:
            continue
        seen.add(item.get("article_id"))
        n += 1
        keys[f"p{n}"] = {
            "url": item["url"],
            "title": item.get("title") or item["url"],
            "source": None,
            "date": None,
            "article_id": item.get("article_id"),
        }
    return keys


def keys_by_article(pack: dict[str, Any]) -> dict[str, str]:
    """Article id to its citation key."""
    return {entry["article_id"]: key for key, entry in citation_keys(pack).items()}


def alphabetical(brands) -> list[str]:
    """Brands as a reader looks them up: by letter, ignoring case ("Adidas" before "ASICS")."""
    return sorted(brands, key=lambda b: (b.casefold(), b))


def window_brands(pack: dict[str, Any], trend_days: int) -> list[str]:
    """The issue's brands, alphabetical: the trend table's ``brand_items`` keys (D063 §4)."""
    table = (pack.get("trends") or {}).get(str(trend_days))
    if not isinstance(table, dict) or not isinstance(table.get("brand_items"), dict):
        raise RefsError(f"pack has no {trend_days}-day trend table with brand_items")
    return alphabetical(table["brand_items"])


def article_brands(pack: dict[str, Any]) -> set[str]:
    """Every brand a window article is labeled for."""
    return {brand for article in pack.get("articles") or [] for brand in article.get("brands") or {}}


def brand_headings(pack: dict[str, Any]) -> re.Pattern:
    """A line that is exactly the generated heading of one of the pack's brands; any other
    ``digest-brand`` heading is not code's and is read as prose."""
    lines = sorted(re.escape(brand_heading(b)) for b in article_brands(pack))
    return re.compile("^(?:" + "|".join(lines) + ")$" if lines else r"(?!)", re.MULTILINE)


# ---------------------------------------------------------------- generated blocks


def _short(day: str) -> str:
    year, month, dom = day.split("-")
    return f"{_MONTHS[int(month) - 1]} {int(dom)}"


def source_line(key: str, entry: dict[str, Any]) -> str:
    parts = [f'<a href="{escape(entry["url"])}">{escape(entry["title"])}</a>']
    if entry.get("source"):
        parts.append(escape(entry["source"]))
    if entry.get("date"):
        parts.append(_short(entry["date"]))
    return (
        f'<li id="digest-ref-{key}" style="scroll-margin-top: {SCROLL_MARGIN_PX}px">'
        + " · ".join(parts) + "</li>"
    )


def refs_block(order: list[str], keys: dict[str, dict[str, Any]]) -> str:
    lines = ['<ol class="digest-refs">', *(source_line(k, keys[k]) for k in order), "</ol>"]
    return "\n".join(lines)


def nav_block(brands: list[str]) -> str:
    links = " · ".join(f'<a href="#digest-brand-{slug(b)}">{escape(b)}</a>' for b in brands)
    return f'<nav class="digest-brands" aria-label="{NAV_LABEL}">{NAV_LABEL}: {links}</nav>'


# ---------------------------------------------------------------- structure


@dataclass(frozen=True)
class Block:
    name: str
    open_line: int  # 1-based
    close_line: int
    content: str


def parse_blocks(text: str) -> tuple[list[Block], list[str]]:
    """The refs and nav blocks, and structure findings: a nested, unclosed, stray or repeated
    marker, a marker without its blank line, any other comment naming ``digest-refs`` or
    ``digest-nav``."""
    lines = text.split("\n")
    blocks: list[Block] = []
    findings: list[str] = []
    current: tuple[str, int] | None = None
    body: list[str] = []
    seen: set[str] = set()
    opens = {open_marker(n): n for n in BLOCKS}
    closes = {close_marker(n): n for n in BLOCKS}
    for number, line in enumerate(lines, start=1):
        if current is None:
            if line in opens:
                current, body = (opens[line], number), []
                if number > 1 and lines[number - 2].strip():
                    findings.append(f"line {number}: {line} needs a blank line before it")
            elif line in closes:
                findings.append(f"line {number}: {line} with no opening marker")
            elif "<!--" in line and re.search(r"digest-(?:refs|nav)\b", line):
                findings.append(f"line {number}: marker not in the form <!-- digest-refs --> or <!-- digest-nav -->")
            continue
        name, start = current
        if line == close_marker(name):
            if name in seen:
                findings.append(f"line {start}: the {name} block appears twice")
            seen.add(name)
            blocks.append(Block(name, start, number, "\n".join(body)))
            if number < len(lines) and lines[number].strip():
                findings.append(f"line {number}: {line} needs a blank line after it")
            current = None
        elif line in opens or line in closes or "<!--" in line:
            findings.append(f"line {number}: marker or comment inside the {name} block (opened at line {start})")
        else:
            body.append(line)
    if current is not None:
        findings.append(f"line {current[1]}: the {current[0]} block has no closing marker")
    return blocks, findings


def _line_starts(text: str) -> list[int]:
    starts, at = [], 0
    for line in text.split("\n"):
        starts.append(at)
        at += len(line) + 1
    return starts


def not_prose(text: str) -> list[tuple[int, int]]:
    """Character spans that are not prose: HTML comments, chart blocks, refs and nav blocks."""
    spans = [(m.start(), m.end()) for m in _COMMENT.finditer(text)]
    starts = _line_starts(text)
    lines = text.split("\n")

    def line_span(a: int, b: int) -> tuple[int, int]:
        return starts[a - 1], starts[b - 1] + len(lines[b - 1])

    blocks, _ = parse_blocks(text)
    spans += [line_span(b.open_line, b.close_line) for b in blocks]
    opened = None
    for number, line in enumerate(lines, start=1):
        if opened is None and _CHART_OPEN.match(line):
            opened = number
        elif opened is not None and line == _CHART_CLOSE:
            spans.append(line_span(opened, number))
            opened = None
    return sorted(spans)


def _inside(pos: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in spans)


def prose_tokens(text: str) -> tuple[list[re.Match], list[str]]:
    """The citation tokens in prose, in order, and findings for token-like text that is not one
    (a malformed token, a stray anchor naming ``digest-ref``)."""
    skip = not_prose(text)
    tokens = [m for m in TOKEN.finditer(text) if not _inside(m.start(), skip)]
    covered = [(m.start(), m.end()) for m in tokens]
    findings = []
    for m in _TOKEN_LIKE.finditer(text):
        if not _inside(m.start(), skip) and not _inside(m.start(), covered):
            line = text.count("\n", 0, m.start()) + 1
            findings.append(f"line {line}: citation markup that is not a well-formed token")
    return tokens, findings


@dataclass(frozen=True)
class Section:
    brand: str
    heading_line: int  # 1-based line of the brand's generated heading
    end_line: int  # 1-based last line of the section (the line before the next heading or Sources)


def _frontmatter_lines(lines: list[str]) -> int:
    """How many leading lines a ``---`` frontmatter block takes (0 when there is none)."""
    if lines and lines[0] == "---":
        for i in range(1, len(lines)):
            if lines[i] == "---":
                return i + 1
    return 0


def blank(line: str) -> bool:
    """Whether kramdown reads ``line`` as blank: nothing but spaces, tabs, vertical tabs, form
    feeds and carriage returns (Ruby's ``\\s``, which kramdown's blank-line rule uses). Not
    ``str.strip()``'s wider set: a no-break space is text to kramdown. The one rule for the claim
    check's units and this module's section reader (#361, D067)."""
    return not line.strip(" \t\v\f\r")


def _prose_lines(text: str) -> tuple[list[str], list[int], int, list[bool]]:
    """The text's lines, their start offsets, the frontmatter's line count, and for each line
    whether it is prose: after the frontmatter and not starting inside a comment, chart block or
    refs/nav block."""
    lines = text.split("\n")
    starts = _line_starts(text)
    skip = not_prose(text)
    first = _frontmatter_lines(lines)
    return lines, starts, first, [i >= first and not _inside(starts[i], skip) for i in range(len(lines))]


def bounds(text: str) -> tuple[list[int], list[int]]:
    """The 0-based lines of the prose ``## What the news said`` and ``## Sources`` headings (each
    whole line), in file order. A view-4 file holds each once; ``sections`` reports any other count.
    The one lookup of the headings that bound the brand sections and start the code-written tail
    (#335, D068)."""
    lines, _starts, _first, prose = _prose_lines(text)
    news = [i for i, line in enumerate(lines) if prose[i] and line == NEWS_HEADING]
    sources = [i for i, line in enumerate(lines) if prose[i] and line == SOURCES_HEADING]
    return news, sources


def sections(text: str, pack: dict[str, Any], trend_days: int) -> tuple[list[Section], list[str]]:
    """The brand sections of a view-4 file and findings on their structure (#361, D067).

    The sections are the region between the ``## What the news said`` and ``## Sources`` lines
    (each exactly once, in that order, with a blank line on each side), split only at generated
    brand headings (``brand_heading`` of a brand the pack's articles name, the whole line). Text
    in a comment, chart block or refs/nav block is not read. This is the one reader of the
    sections: the claim check takes their line ranges from it. These are findings: any other
    heading line in the region (ATX, also after list markers, a setext underline, which a
    thematic break also matches, or an HTML heading), text before the first brand heading, a line
    anywhere after the frontmatter where a comment shares the line with other text, a brand
    heading without a blank line on each side (``blank``, kramdown's rule), a brand heading for a
    brand not in the window, an exact generated brand heading outside the region, and a window
    brand's heading missing, repeated or out of alphabetical order. A heading that only resembles
    a generated one outside the region is not read yet (#373). Line endings are read as ``\\n``
    alone; the caller normalizes carriage returns."""
    lines, starts, first, prose = _prose_lines(text)
    findings: list[str] = []

    def lone(i: int) -> bool:
        return (i == 0 or blank(lines[i - 1])) and (i + 1 >= len(lines) or blank(lines[i + 1]))

    news, sources = bounds(text)
    for heading, found_at in ((NEWS_HEADING, news), (SOURCES_HEADING, sources)):
        if len(found_at) != 1:
            findings.append(f"the {heading!r} heading appears {len(found_at)} times; the brand sections need it once")
        findings += [f"line {i + 1}: the {heading!r} heading needs a blank line before and after it" for i in found_at if not lone(i)]
    by_line = {brand_heading(b): b for b in article_brands(pack)}
    bounded = len(news) == 1 and len(sources) == 1 and news[0] < sources[0]
    inside = range(news[0] + 1, sources[0]) if bounded else range(0)
    findings += [
        f"line {i + 1}: a heading for {by_line[line]} outside the brand sections"
        for i, line in enumerate(lines)
        if prose[i] and line in by_line and i not in inside
    ]
    # A comment shares no line with other text anywhere after the frontmatter: this reader skips
    # a line that starts inside a comment, the claim check reads what is left once it is removed
    comments = [(m.start(), m.end()) for m in _COMMENT.finditer(text)]
    for i in range(first, len(lines)):
        line_end = starts[i] + len(lines[i])
        touching = [(a, b) for a, b in comments if a < line_end and b > starts[i]]
        if not touching:
            continue
        rest = list(lines[i])
        for a, b in touching:
            for j in range(max(a, starts[i]), min(b, line_end)):
                rest[j - starts[i]] = " "
        if "".join(rest).strip():
            where = "inside" if i in inside else "outside"
            findings.append(f"line {i + 1}: a comment shares the line with other text {where} the brand sections")
    if not bounded:
        if len(news) == 1 and len(sources) == 1:
            findings.append(f"the {SOURCES_HEADING!r} heading comes before {NEWS_HEADING!r}")
        return [], findings
    window = window_brands(pack, trend_days)
    found: list[tuple[str, int]] = []
    for i in inside:
        line = lines[i]
        number = i + 1
        if not prose[i]:
            continue
        if line in by_line:
            brand = by_line[line]
            found.append((brand, i))
            if brand not in window:
                findings.append(f"line {number}: a heading for {brand}, which is not a window brand")
            if not lone(i):
                findings.append(f"line {number}: the {brand} heading needs a blank line before and after it")
        elif _ANY_HEADING.search(line):
            findings.append(f"line {number}: a heading or rule inside the brand sections that is not a generated brand heading")
        elif not blank(line) and not found:
            findings.append(f"line {number}: text before the first brand heading")
    headings = [brand for brand, _ in found]
    if headings != window:
        findings.append(f"brand headings {headings} are not the window brands in order {window}")
    out = []
    for n, (brand, i) in enumerate(found):
        end = found[n + 1][1] if n + 1 < len(found) else sources[0]
        out.append(Section(brand, i + 1, end))
    return out, findings


def section_at(found: list[Section], line: int) -> str | None:
    """The brand whose section holds 1-based ``line``, or None."""
    for section in found:
        if section.heading_line < line <= section.end_line:
            return section.brand
    return None


def citation_order(tokens: list[re.Match]) -> list[str]:
    """Each cited key once, in the order of its first citation."""
    return list(dict.fromkeys(k for m in tokens for k in token_keys(m)))


# ---------------------------------------------------------------- fill, verify, excise


def _expected(text: str, pack: dict[str, Any], trend_days: int) -> tuple[list[re.Match], dict[str, int], dict[str, str], list[str]]:
    keys = citation_keys(pack)
    tokens, findings = prose_tokens(text)
    order = citation_order(tokens)
    findings += [f"citation key {k} is not in the pack" for k in order if k not in keys]
    findings += [
        f"citation key {k}'s article URL is not an http(s) link: {keys[k]['url']!r}"
        for k in order if k in keys and not SAFE_URL.match(keys[k]["url"])
    ]
    known = [k for k in order if k in keys and SAFE_URL.match(keys[k]["url"])]
    numbers = {k: i for i, k in enumerate(known, start=1)}
    blocks = {REFS: refs_block(known, keys), NAV: nav_block(window_brands(pack, trend_days))}
    return tokens, numbers, blocks, findings


def fill(text: str, pack: dict[str, Any], trend_days: int) -> tuple[str, list[str]]:
    """``text`` with every prose token renumbered and both blocks written, every other byte
    unchanged, and the blocks with no marker. Refuses on malformed markup, an unknown key or a
    structure finding."""
    _blocks, structure = parse_blocks(text)
    tokens, numbers, expected, findings = _expected(text, pack, trend_days)
    if structure or findings:
        raise RefsError("citation markup needs fixing first:\n  " + "\n  ".join(structure + findings))
    for m in reversed(tokens):
        text = text[: m.start()] + token(token_keys(m), numbers) + text[m.end():]
    blocks, _ = parse_blocks(text)
    lines = text.split("\n")
    for block in sorted(blocks, key=lambda b: b.open_line, reverse=True):
        lines[block.open_line : block.close_line - 1] = expected[block.name].split("\n")
    present = {b.name for b in blocks}
    return "\n".join(lines), [name for name in BLOCKS if name not in present]


def verify(text: str, pack: dict[str, Any], trend_days: int) -> list[str]:
    """Findings for ``text``'s citation markup: structure, malformed or unknown citations, a token
    numbered otherwise than ``fill`` would number it, and a block that is missing or differs."""
    blocks, findings = parse_blocks(text)
    tokens, numbers, expected, token_findings = _expected(text, pack, trend_days)
    findings += token_findings
    for m in tokens:
        if m.group(0) != token(token_keys(m), numbers) and all(k in numbers for k in token_keys(m)):
            line = text.count("\n", 0, m.start()) + 1
            findings.append(f"line {line}: citation numbers are not in order of first citation; run digest_issue.py refs --write")
    by_name = {b.name: b for b in blocks}
    for name in BLOCKS:
        if name not in by_name:
            findings.append(f"the {name} block has no marker")
        elif by_name[name].content != expected[name]:
            findings.append(f"line {by_name[name].open_line}: the {name} block does not match; run digest_issue.py refs --write")
    return findings


def markers(text: str) -> list[str]:
    """Every line holding view-4 citation markup, which a file that is not view 4 must not hold: a
    refs or nav marker (``excise`` would hide what sits between them from the prose check) and a
    citation token or anything naming ``digest-ref`` (the claim check counts a token's article as
    linked, and with no Sources list to verify, nothing would check that link)."""
    found = []
    for number, line in enumerate(text.split("\n"), start=1):
        if "<!--" in line and re.search(r"digest-(?:refs|nav)\b", line):
            found.append(f"line {number}: a digest-refs or digest-nav marker in a file that is not view 4")
        if _TOKEN_LIKE.search(line):
            found.append(f"line {number}: citation markup (digest-ref) in a file that is not view 4")
    return found


def excise(text: str) -> str:
    """``text`` with each refs and nav block, markers included, replaced by as many empty lines."""
    blocks, _ = parse_blocks(text)
    lines = text.split("\n")
    for block in blocks:
        for i in range(block.open_line - 1, block.close_line):
            lines[i] = ""
    return "\n".join(lines)


def placeholders(text: str) -> list[str]:
    """The render step's comments still in ``text``: the working headline and the owner note."""
    found = []
    for number, line in enumerate(text.split("\n"), start=1):
        for marker, what in ((HEADLINE_PLACEHOLDER, "working headline"), (OWNER_NOTE_PLACEHOLDER, "owner-note scaffold")):
            if marker in line:
                found.append(f"line {number}: the {what} comment is still in the file")
    return found
