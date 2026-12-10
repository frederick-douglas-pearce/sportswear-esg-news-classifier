"""The digest issue's charts, drawn from its data pack as inline SVG (#359, D064).

Three charts, each one ``<figure>`` holding an ``<svg role="img">`` with a ``<title>``, a ``<desc>``
(the alt text) and a ``<figcaption>``, every number a pack field:

- ``funnel``: the window's three counts, ``funnel.collected`` (mentioned a tracked brand),
  ``esg_share.judged_articles`` (about the brands) and ``esg_share.labeled_judged_articles``
  (about ESG topics), counted before near-duplicate removal.
- ``weekly``: one bar per ``trends[<days>].weekly`` row, its height the week's ``judged`` articles
  with the ``labeled`` part in the ESG color, after near-duplicate removal (D063 §5); the window's
  weeks are marked. ``collected`` is not plotted. The two charts count differently, so neither
  caption compares them.
- ``brand:<Brand>``: one square per ``trends[<days>].brand_items[<Brand>]`` item, a row per
  category, grouped by sentiment (negative, neutral, positive, mixed) and by date within a group;
  neutral is hollow and mixed (``conflicting``) half red, half blue, so color is not the only cue;
  a ring marks the window's items. Each row states its counts in words.

The charts follow the site's light/dark toggle: text, axes, hollow squares and rings are
``currentColor``, which an inline SVG takes from the page's text color. The fixed fills
(``FIXED_COLORS``) each clear 3:1 against both site backgrounds. There is no ``<style>`` element
(it would apply to the whole page) and every id starts ``digest-chart-``.

In a post each chart sits between marker lines, ``<!-- digest-chart: <id> -->`` and
``<!-- /digest-chart -->``. ``fill`` writes the generated blocks between them, ``verify`` reports
any block that differs from what the pack generates, and ``excise`` blanks the blocks (keeping line
numbers) so the claim check reads the prose alone. A post must hold exactly
``expected_ids``; a draft has the blocks it holds verified.

Deterministic and pure: the same pack and trend table give the same bytes.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

from src.digest.card import CATEGORIES, _count, _day, _short, _window
from src.digest.changes import DigestInputError, check_pack
from src.digest.pack import BUCKETS, CONFLICTING

# Fixed fills; each clears 3:1 (WCAG non-text contrast) on both site backgrounds
NEGATIVE = "#e34948"
POSITIVE = "#2a78d6"
ESG = "#7a6ae0"
OTHER = "#878680"
FIXED_COLORS = (NEGATIVE, POSITIVE, ESG, OTHER)
# The site's backgrounds (al-folio `$white-color`, `$grey-color-dark`) and text colors
LIGHT_BG, DARK_BG = "#ffffff", "#1c1c1d"
LIGHT_TEXT, DARK_TEXT = "#000000", "#e8e8e8"

WIDTH = 640
FUNNEL, WEEKLY, BRAND_PREFIX = "funnel", "weekly", "brand:"
OPEN = re.compile(r"^<!-- digest-chart: (\S(?:.*\S)?) -->$")
CLOSE = "<!-- /digest-chart -->"
MARKER_WORD = "digest-chart"

# Squares grouped in this order; the label each count is stated with
SENTIMENT_ORDER = ("negative", "neutral", "positive", CONFLICTING)
SENTIMENT_WORDS = {"negative": "negative", "neutral": "neutral", "positive": "positive", CONFLICTING: "mixed"}
if set(SENTIMENT_ORDER) != set(BUCKETS):
    raise ImportError("src.digest.charts.SENTIMENT_ORDER does not match src.digest.pack.BUCKETS")
CATEGORY_LABELS = dict(CATEGORIES)

SQ, STEP, RING = 12, 20, 3  # square size, square pitch, ring offset
FUNNEL_LABELS = ("Mentioned a tracked brand", "About the brands", "About ESG topics")


# ---------------------------------------------------------------- formatting


def _n(x: float) -> str:
    """A coordinate: at most two decimals, no trailing zeros."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _slug(chart_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", chart_id.lower()).strip("-")


def _text(x: float, y: float, body: str, *, size: int = 12, anchor: str = "start", cls: str = "", weight: str = "") -> str:
    attrs = f' class="{cls}"' if cls else ""
    attrs += f' font-weight="{weight}"' if weight else ""
    return (
        f'<text{attrs} x="{_n(x)}" y="{_n(y)}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="currentColor">{_esc(body)}</text>'
    )


def _figure(chart_id: str, height: float, title: str, desc: str, caption: str, parts: list[str]) -> str:
    """One chart block: four lines, no blank line (kramdown ends an HTML block at one)."""
    slug = _slug(chart_id)
    t, d = f"digest-chart-{slug}-title", f"digest-chart-{slug}-desc"
    svg = (
        f'<svg viewBox="0 0 {WIDTH} {_n(height)}" width="100%" role="img" aria-labelledby="{t} {d}" '
        f'style="max-width:100%;height:auto" font-family="inherit">'
        f'<title id="{t}">{_esc(title)}</title><desc id="{d}">{_esc(desc)}</desc>'
        + "".join(parts) + "</svg>"
    )
    return "\n".join([
        f'<figure class="digest-figure" id="digest-chart-{slug}">',
        svg,
        f"<figcaption>{_esc(caption)}</figcaption>",
        "</figure>",
    ])


# ---------------------------------------------------------------- pack access


def chart_table(pack: dict[str, Any], trend_days: int) -> dict[str, Any]:
    """The trend table the charts read; refused for a pack without schema 1.1's sections."""
    check_pack(pack)
    table = pack.get("trends", {}).get(str(trend_days))
    if table is None:
        raise DigestInputError(f"pack has no {trend_days}-day trend table")
    missing = [key for key in ("brand_items", "weekly") if key not in table]
    if missing:
        raise DigestInputError(
            f"pack schema {pack.get('schema_version')} has no chart data ({', '.join(missing)}); "
            "charts need a schema 1.1 pack (D063)"
        )
    return table


def expected_ids(pack: dict[str, Any], trend_days: int) -> list[str]:
    """The charts a post on this pack holds: the funnel, the weekly totals, one per window brand."""
    table = chart_table(pack, trend_days)
    return [FUNNEL, WEEKLY] + [BRAND_PREFIX + brand for brand in sorted(table["brand_items"])]


# ---------------------------------------------------------------- the charts


def funnel_svg(pack: dict[str, Any]) -> str:
    """The window's funnel: three bars, counted before near-duplicate removal."""
    try:
        window = pack["window"]
        start, end = _day(window["start"]), _day(window["end"])
        values = (
            _count(pack["funnel"]["collected"], "funnel.collected"),
            _count(pack["esg_share"]["judged_articles"], "esg_share.judged_articles"),
            _count(pack["esg_share"]["labeled_judged_articles"], "esg_share.labeled_judged_articles"),
        )
    except KeyError as e:
        raise DigestInputError(f"pack has no {e.args[0]}") from e
    collected, judged, labeled = values
    dates = _window(start, end)
    top = max(values)
    bar_x, bar_max, row_h, first = 200.0, 380.0, 32.0, 34.0
    parts = [_text(0, 16, dates, size=12, cls="dc-dates")]
    for i, (label, value) in enumerate(zip(FUNNEL_LABELS, values)):
        y = first + i * row_h
        width = value / top * bar_max if top else 0.0
        fill = ESG if i == 2 else OTHER
        parts.append(_text(0, y + 14, label, size=13))
        parts.append(
            f'<rect class="dc-funnel-bar" x="{_n(bar_x)}" y="{_n(y)}" width="{_n(width)}" height="20" fill="{fill}" />'
        )
        parts.append(_text(bar_x + width + 6, y + 14, str(value), size=13, cls="dc-value", weight="600"))
    height = first + 3 * row_h
    about_esg = "none" if judged == 0 else f"{labeled}"
    desc = (
        f"From {dates}, {_plural(collected, 'article')} mentioned a brand we track; {judged} were about "
        f"the brands themselves, and {about_esg} of those were about environmental, social or "
        "governance topics."
    )
    caption = desc + " Counted before near-duplicate stories were removed."
    return _figure(FUNNEL, height, "From news coverage to ESG news", desc, caption, parts)


def weekly_svg(pack: dict[str, Any], trend_days: int) -> str:
    """Articles about the brands per week ending Sunday, the ESG part in color; window weeks marked."""
    weeks = chart_table(pack, trend_days)["weekly"]
    if not weeks:
        raise DigestInputError(f"the {trend_days}-day trend table has no weeks")
    rows = []
    for w in weeks:
        judged = _count(w["judged"], "weekly.judged")
        labeled = _count(w["labeled"], "weekly.labeled")
        if labeled > judged:
            raise DigestInputError(f"week ending {w['week_end']}: labeled {labeled} > judged {judged}")
        rows.append((_day(w["week_end"]), judged, labeled,
                     _count(w["days_in_trend"], "weekly.days_in_trend"),
                     _count(w["days_in_window"], "weekly.days_in_window")))
    left, right, top_y, bottom = 40.0, 630.0, 34.0, 200.0
    slot = (right - left) / len(rows)
    bar_w = slot * 0.7
    top = max(r[1] for r in rows)
    scale = (bottom - top_y) / top if top else 0.0
    parts: list[str] = []
    in_window = [i for i, r in enumerate(rows) if r[4] > 0]
    for i in in_window:
        parts.append(
            f'<rect class="dc-week-window" x="{_n(left + i * slot)}" y="{_n(top_y - 14)}" '
            f'width="{_n(slot)}" height="{_n(bottom - top_y + 14)}" fill="currentColor" fill-opacity="0.08" />'
        )
    if in_window:
        mid = left + (in_window[0] + in_window[-1] + 1) / 2 * slot
        parts.append(_text(mid, top_y - 20, "this issue", size=11, anchor="middle"))
    for i, (week, judged, labeled, days_in_trend, _) in enumerate(rows):
        x = left + i * slot + (slot - bar_w) / 2
        h_j, h_l = judged * scale, labeled * scale
        parts.append(
            f'<rect class="dc-week-judged" x="{_n(x)}" y="{_n(bottom - h_j)}" width="{_n(bar_w)}" height="{_n(h_j)}" fill="{OTHER}" />'
        )
        parts.append(
            f'<rect class="dc-week-labeled" x="{_n(x)}" y="{_n(bottom - h_l)}" width="{_n(bar_w)}" height="{_n(h_l)}" fill="{ESG}" />'
        )
        parts.append(_text(x + bar_w / 2, bottom - h_j - 4, str(judged), size=10, anchor="middle", cls="dc-value"))
        parts.append(_text(x + bar_w / 2, bottom + 14, _short(week), size=10, anchor="middle"))
        if days_in_trend < 7:
            parts.append(_text(x + bar_w / 2, bottom + 26, f"{days_in_trend} days", size=9, anchor="middle"))
    parts.append(
        f'<line x1="{_n(left)}" y1="{_n(bottom)}" x2="{_n(right)}" y2="{_n(bottom)}" stroke="currentColor" stroke-width="1" />'
    )
    legend_y = bottom + 46
    parts.append(f'<rect class="dc-legend" x="{_n(left)}" y="{_n(legend_y - 10)}" width="12" height="12" fill="{ESG}" />')
    parts.append(_text(left + 18, legend_y, "about ESG topics", size=11))
    parts.append(f'<rect class="dc-legend" x="{_n(left + 150)}" y="{_n(legend_y - 10)}" width="12" height="12" fill="{OTHER}" />')
    parts.append(_text(left + 168, legend_y, "about the brands, other topics", size=11))
    n_weeks = len(rows)
    listed = "; ".join(
        f"week ending {_short(week)}: {judged} ({labeled} about ESG)"
        + (f", {days_in_trend} days only" if days_in_trend < 7 else "")
        for week, judged, labeled, days_in_trend, _ in rows
    )
    marked = ", ".join(_short(rows[i][0]) for i in in_window)
    desc = (
        f"Articles about the brands each week over the last {_plural(n_weeks, 'week')}, after "
        f"near-duplicate stories were removed: {listed}. This issue covers the weeks ending {marked}."
    )
    caption = (
        f"Articles about the brands each week over the last {_plural(n_weeks, 'week')}, all brands "
        f"together, after near-duplicate stories were removed; the part about ESG topics is in color, "
        f"and the shaded weeks are this issue's ({marked})."
    )
    return _figure(WEEKLY, legend_y + 8, f"The last {_plural(n_weeks, 'week')}", desc, caption, parts)


@dataclass(frozen=True)
class _Row:
    category: str
    items: tuple[dict[str, Any], ...]

    def count(self, sentiment: str) -> int:
        return sum(1 for item in self.items if item["sentiment"] == sentiment)

    @property
    def in_window(self) -> int:
        return sum(1 for item in self.items if item["in_window"])

    def words(self) -> str:
        label = CATEGORY_LABELS[self.category]
        split = ", ".join(
            f"{self.count(s)} {SENTIMENT_WORDS[s]}" for s in SENTIMENT_ORDER if self.count(s)
        )
        text = f"{label}: {_plural(len(self.items), 'item')} ({split})"
        return text + (f", {self.in_window} in this issue" if self.in_window else "")


def _brand_rows(items: list[dict[str, Any]], brand: str) -> list[_Row]:
    by_category: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        if item.get("category") not in CATEGORY_LABELS:
            raise DigestInputError(f"{brand}: item category {item.get('category')!r} is not a known category")
        if item.get("sentiment") not in SENTIMENT_WORDS:
            raise DigestInputError(f"{brand}: item sentiment {item.get('sentiment')!r} is not a known sentiment")
        if not isinstance(item.get("in_window"), bool):
            raise DigestInputError(f"{brand}: item in_window {item.get('in_window')!r} is not true or false")
        by_category.setdefault(item["category"], []).append(item)
    order = {s: i for i, s in enumerate(SENTIMENT_ORDER)}
    return [
        _Row(key, tuple(sorted(by_category[key], key=lambda r: (order[r["sentiment"]], r["date"], r["article_id"]))))
        for key in CATEGORY_LABELS if key in by_category
    ]


def _square(x: float, y: float, sentiment: str) -> list[str]:
    cls = f"dc-sq dc-{sentiment}"
    if sentiment == "negative":
        return [f'<rect class="{cls}" x="{_n(x)}" y="{_n(y)}" width="{SQ}" height="{SQ}" rx="2" fill="{NEGATIVE}" />']
    if sentiment == "positive":
        return [f'<rect class="{cls}" x="{_n(x)}" y="{_n(y)}" width="{SQ}" height="{SQ}" rx="2" fill="{POSITIVE}" />']
    if sentiment == "neutral":
        return [
            f'<rect class="{cls}" x="{_n(x + 1)}" y="{_n(y + 1)}" width="{SQ - 2}" height="{SQ - 2}" rx="2" '
            'fill="none" stroke="currentColor" stroke-width="2" />'
        ]
    return [  # mixed: blue square, its lower-right half red
        f'<rect class="{cls}" x="{_n(x)}" y="{_n(y)}" width="{SQ}" height="{SQ}" fill="{POSITIVE}" />',
        f'<polygon class="dc-half" points="{_n(x + SQ)},{_n(y)} {_n(x + SQ)},{_n(y + SQ)} {_n(x)},{_n(y + SQ)}" fill="{NEGATIVE}" />',
    ]


def brand_context_svg(pack: dict[str, Any], trend_days: int, brand: str) -> str:
    """One brand's ESG items over the trend window, a row of squares per category."""
    table = chart_table(pack, trend_days)
    if brand not in table["brand_items"]:
        raise DigestInputError(f"{brand} has no items in the {trend_days}-day trend table")
    rows = _brand_rows(table["brand_items"][brand], brand)
    per_line = int((WIDTH - 2 * RING) // STEP)
    parts = [_text(0, 16, f"{brand} · last {trend_days} days", size=13, weight="600")]
    y = 28.0
    for row in rows:
        y += 14
        parts.append(_text(0, y, row.words(), size=12, cls="dc-row-label"))
        y += 10
        for i, item in enumerate(row.items):
            line, col = divmod(i, per_line)
            x, sq_y = RING + col * STEP, y + line * STEP
            if item["in_window"]:
                parts.append(
                    f'<rect class="dc-ring" x="{_n(x - RING)}" y="{_n(sq_y - RING)}" width="{SQ + 2 * RING}" '
                    f'height="{SQ + 2 * RING}" rx="4" fill="none" stroke="currentColor" stroke-width="1.5" />'
                )
            parts.extend(_square(x, sq_y, item["sentiment"]))
        y += (-(-len(row.items) // per_line)) * STEP + 4
    legend_y = y + 14
    x = 0.0
    for sentiment in SENTIMENT_ORDER:
        parts.extend(s.replace(f'class="dc-sq dc-{sentiment}"', 'class="dc-legend"').replace('class="dc-half"', 'class="dc-legend"')
                     for s in _square(x + RING, legend_y - 10, sentiment))
        parts.append(_text(x + RING + SQ + 5, legend_y, SENTIMENT_WORDS[sentiment], size=11))
        x += 86
    parts.append(
        f'<rect class="dc-legend" x="{_n(x)}" y="{_n(legend_y - 10 - RING)}" width="{SQ + 2 * RING}" '
        f'height="{SQ + 2 * RING}" rx="4" fill="none" stroke="currentColor" stroke-width="1.5" />'
    )
    parts.append(_text(x + SQ + 2 * RING + 5, legend_y, "in this issue", size=11))
    total = sum(len(r.items) for r in rows)
    now = sum(r.in_window for r in rows)
    desc = (
        f"{brand}'s ESG items over the last {trend_days} days, one per article and topic: "
        + "; ".join(r.words() for r in rows) + "."
    )
    caption = (
        f"{brand}: {_plural(total, 'ESG item')} over the last {trend_days} days, {now} of them in this "
        "issue. One square per article and topic: red negative, blue positive, hollow neutral, half "
        "red and half blue mixed; a ring marks this issue's items. "
        + "; ".join(r.words() for r in rows) + "."
    )
    return _figure(BRAND_PREFIX + brand, legend_y + 8, f"{brand} · last {trend_days} days", desc, caption, parts)


def render_blocks(pack: dict[str, Any], trend_days: int) -> dict[str, str]:
    """Every chart a post on this pack holds, by chart id."""
    ids = expected_ids(pack, trend_days)
    slugs = [_slug(i) for i in ids]
    if len(set(slugs)) != len(slugs):
        raise DigestInputError("two charts would share an element id")
    blocks = {FUNNEL: funnel_svg(pack), WEEKLY: weekly_svg(pack, trend_days)}
    for chart_id in ids[2:]:
        blocks[chart_id] = brand_context_svg(pack, trend_days, chart_id[len(BRAND_PREFIX):])
    return blocks


# ---------------------------------------------------------------- markers in a post


@dataclass(frozen=True)
class Block:
    chart_id: str
    open_line: int  # 1-based file lines of the markers
    close_line: int
    content: str


def parse_markers(text: str) -> tuple[list[Block], list[str]]:
    """The marked blocks in ``text`` and the structure findings: a nested, unclosed, stray or
    duplicate marker, and any other HTML comment naming ``digest-chart``."""
    blocks: list[Block] = []
    findings: list[str] = []
    seen: dict[str, int] = {}
    current: tuple[str, int] | None = None
    body: list[str] = []
    for number, line in enumerate(text.split("\n"), start=1):
        opened = OPEN.match(line)
        if current is None:
            if opened:
                current, body = (opened.group(1), number), []
            elif line == CLOSE:
                findings.append(f"line {number}: closing chart marker with no opening marker")
            elif MARKER_WORD in line and "<!--" in line:
                findings.append(f"line {number}: chart marker not in the form <!-- digest-chart: <id> -->")
            continue
        if line == CLOSE:
            chart_id, start = current
            if chart_id in seen:
                findings.append(f"line {start}: chart {chart_id} is marked twice (first at line {seen[chart_id]})")
            else:
                seen[chart_id] = start
                blocks.append(Block(chart_id, start, number, "\n".join(body)))
            current = None
        elif opened:
            findings.append(f"line {number}: chart marker inside chart {current[0]} (opened at line {current[1]})")
        elif "<!--" in line:
            findings.append(f"line {number}: HTML comment inside chart {current[0]} (opened at line {current[1]})")
        else:
            body.append(line)
    if current is not None:
        findings.append(f"line {current[1]}: chart {current[0]} has no closing marker")
    return blocks, findings


def _id_findings(blocks: list[Block], expected: dict[str, str]) -> list[str]:
    findings = []
    for block in blocks:
        if block.chart_id in expected:
            continue
        if block.chart_id.startswith(BRAND_PREFIX):
            findings.append(
                f"line {block.open_line}: chart {block.chart_id} names a brand with no items in the "
                "pack's trend window"
            )
        else:
            findings.append(f"line {block.open_line}: unknown chart id {block.chart_id!r}")
    return findings


def verify(text: str, expected: dict[str, str], require_all: bool) -> list[str]:
    """Findings for ``text``'s chart blocks against the blocks the pack generates (``expected``):
    structure, unknown ids, a block that differs, and, when ``require_all``, an expected chart
    with no marker."""
    blocks, findings = parse_markers(text)
    findings += _id_findings(blocks, expected)
    for block in blocks:
        if block.chart_id in expected and block.content != expected[block.chart_id]:
            what = "is empty" if not block.content.strip() else "does not match the pack"
            findings.append(f"line {block.open_line}: chart {block.chart_id} {what}; run digest_issue.py charts --write")
    if require_all:
        present = {b.chart_id for b in blocks}
        findings += [f"chart {chart_id} has no marker in the post" for chart_id in expected if chart_id not in present]
    return findings


def fill(text: str, expected: dict[str, str]) -> tuple[str, list[str]]:
    """``text`` with every marked block replaced by its generated chart, every byte outside the
    blocks unchanged, and the expected charts that have no marker. Refuses on a structure finding
    or an unknown id."""
    blocks, findings = parse_markers(text)
    findings += _id_findings(blocks, expected)
    if findings:
        raise DigestInputError("chart markers need fixing first:\n  " + "\n  ".join(findings))
    lines = text.split("\n")
    for block in sorted(blocks, key=lambda b: b.open_line, reverse=True):
        lines[block.open_line : block.close_line - 1] = expected[block.chart_id].split("\n")
    present = {b.chart_id for b in blocks}
    return "\n".join(lines), [chart_id for chart_id in expected if chart_id not in present]


def has_chart_data(pack: dict[str, Any]) -> bool:
    """Whether the pack's trend tables carry schema 1.1's chart sections; a 1.0 pack has none, so
    a post on one holds no charts (D064)."""
    tables = pack.get("trends", {}).values()
    return bool(tables) and all("brand_items" in t and "weekly" in t for t in tables)


def check_charts(text: str, pack: dict[str, Any], trend_days: int | None, post: bool) -> list[str]:
    """The chart findings for a post or draft on ``pack``. A post on a 1.1 pack must hold exactly
    the expected charts, each equal to what the pack generates; a draft has only the charts it
    holds verified (markers arrive with the post). A pack without chart data admits no marker.
    ``trend_days`` is the file's ``digest_trend_days``; it is needed only when charts are checked."""
    blocks, structure = parse_markers(text)
    if not has_chart_data(pack):
        return structure + [
            f"line {b.open_line}: chart {b.chart_id} on a pack with no chart data (schema "
            f"{pack.get('schema_version')})" for b in blocks
        ]
    if not post and not blocks and not structure:
        return []
    if trend_days is None:
        raise DigestInputError("the file records no digest_trend_days, which the charts are drawn from")
    return verify(text, render_blocks(pack, trend_days), require_all=post)


def excise(text: str) -> str:
    """``text`` with each well-formed chart block, markers included, replaced by as many empty
    lines, so later checks read the prose alone and report the same file lines."""
    blocks, _ = parse_markers(text)
    lines = text.split("\n")
    for block in blocks:
        for i in range(block.open_line - 1, block.close_line):
            lines[i] = ""
    return "\n".join(lines)


def preview(blocks: dict[str, str], title: str) -> str:
    """A standalone page showing every chart on the site's light and dark backgrounds."""
    panes = []
    for chart_id, block in blocks.items():
        for name, bg, fg in (("light", LIGHT_BG, LIGHT_TEXT), ("dark", DARK_BG, DARK_TEXT)):
            panes.append(
                f'<section style="background:{bg};color:{fg};padding:16px;font-family:sans-serif">'
                f"<p><code>{_esc(chart_id)}</code> · {name}</p>\n{block}\n</section>"
            )
    return (
        "<!doctype html>\n<html><head><meta charset=\"utf-8\">"
        f"<title>{_esc(title)}</title></head>\n<body style=\"margin:0;display:grid;"
        "grid-template-columns:1fr 1fr;gap:0;max-width:1400px\">\n"
        + "\n".join(panes) + "\n</body></html>\n"
    )
