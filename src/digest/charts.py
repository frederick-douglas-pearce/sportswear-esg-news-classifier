"""The digest issue's charts, drawn from its data pack as inline SVG (#359, D064).

Three charts, each one ``<figure>`` holding an ``<svg role="img">`` named by its ``<title>`` and a
``<figcaption>`` that states every number in words (the one place the numbers are written out, so a
screen reader hears them once and a feed reader that drops SVG keeps them):

- ``funnel``: the window's three counts, ``funnel.collected`` (mentioned a tracked brand),
  ``esg_share.judged_articles`` (about the brands) and ``esg_share.labeled_judged_articles``
  (about ESG topics, which the caption names as environmental, social, governance or digital:
  a Digital-only article counts, #386), counted before near-duplicate removal. The caption
  counts the articles between the first and second bars without calling them a judgment.
- ``weekly``: one bar per ``trends[<days>].weekly`` row, its height the week's ``judged`` articles,
  the ``labeled`` part at its foot in the ESG color and set off by a gap; the window's weeks are
  outlined. After near-duplicate removal (D063 §5); ``collected`` is not plotted, and the caption
  never compares it with the funnel, which counts before removal.
- ``brand:<Brand>``: one mark per ``trends[<days>].brand_items[<Brand>]`` item, a row per category,
  grouped by sentiment (negative, neutral, positive, mixed) and by date within a group. The
  sentiments differ in shape as well as color: negative a filled square, neutral a hollow square,
  positive a filled circle, mixed (``conflicting``) an outlined square half filled; a ring marks
  the window's items. The legend and the caption name the mixed mark only on a chart that draws
  one (#367). The caption states each category's counts and, for a category with fewer
  items than the pack's ``min_n``, that there are too few to call a trend (#360, D065): the post's
  one statement of the brand's trend-window context, which the prompt does not restate.

The charts follow the site's light/dark toggle: text, axes, outlines and rings are ``currentColor``,
which an inline SVG takes from the page's text color. The fixed fills (``FIXED_COLORS``) each clear
3:1 against both site backgrounds. Every chart is drawn on a ``WIDTH``-unit canvas shown at most
``MAX_WIDTH_PX`` wide, so its text reads at phone width (``MIN_FONT`` units are about 11px at a
343px column) and the largest about 17px on a desktop. There is no ``<style>`` element (it
would apply to the whole page) and every id starts ``digest-chart-``.

In a post each chart sits between marker lines, ``<!-- digest-chart: <id> -->`` and
``<!-- /digest-chart -->``, with a blank line before the opener and after the closer. ``fill``
writes the generated blocks between them, ``verify`` reports any block that differs from what the
pack generates, and ``excise`` blanks the blocks (keeping line numbers) so the claim check reads the
prose alone. A post on a schema 1.1 pack must hold exactly ``expected_ids``; a draft has the blocks
it holds verified, an empty one counting as absent.

Deterministic and pure: the same pack and trend table give the same bytes.
"""

from __future__ import annotations

import html
import re
from datetime import date
from dataclasses import dataclass
from typing import Any

from src.digest.changes import DigestInputError, check_pack, pack_min_n
from src.digest.pack import (
    BUCKETS,
    CONFLICTING,
    SKIP_CLASS_HUMAN_RULED,
    SKIP_CLASS_INSUFFICIENT_CONTENT,
    SKIP_CLASS_NO_BRANDS_MENTIONED,
)
from src.digest.pack import CATEGORIES as PACK_CATEGORIES
from src.digest.refs import alphabetical, section_at, sections
from src.digest.refs import slug as _slug

# Fixed fills; each clears 3:1 (WCAG non-text contrast) on both site backgrounds
NEGATIVE = "#e34948"
POSITIVE = "#2a78d6"
ESG = "#7a6ae0"
OTHER = "#878680"
FIXED_COLORS = (NEGATIVE, POSITIVE, ESG, OTHER)
# The site's backgrounds (al-folio `$white-color`, `$grey-color-dark`) and text colors
LIGHT_BG, DARK_BG = "#ffffff", "#1c1c1d"
LIGHT_TEXT, DARK_TEXT = "#000000", "#e8e8e8"

WIDTH = 360  # viewBox width of every chart
MAX_WIDTH_PX = 432  # rendered width cap (CSS px): text at most 1.2 times its unit size
PHONE_PX = 343  # a phone's post column: text at 343/360 of its unit size
MIN_FONT = 12  # smallest font size used, in viewBox units: 11.4px at a phone's 343px column
PAD = 2  # left inset, so a glyph's side bearing is not clipped
SCHEMA_WITHOUT_CHARTS = "1.0"

FUNNEL, WEEKLY, BRAND_PREFIX = "funnel", "weekly", "brand:"
OPEN = re.compile(r"^<!-- digest-chart: (\S(?:.*\S)?) -->$")
CLOSE = "<!-- /digest-chart -->"
MARKER_WORD = "digest-chart"

# Marks grouped in this order; the word each count is stated with
SENTIMENT_ORDER = ("negative", "neutral", "positive", CONFLICTING)
SENTIMENT_WORDS = {"negative": "negative", "neutral": "neutral", "positive": "positive", CONFLICTING: "mixed"}
if set(SENTIMENT_ORDER) != set(BUCKETS):
    raise ImportError("src.digest.charts.SENTIMENT_ORDER does not match src.digest.pack.BUCKETS")
# Pack category keys in display order, with the label a reader sees. Moved here from
# `src/digest/card.py` with the date and count helpers below (#365, D069): the card depends on this
# module, never the reverse
CATEGORIES = (
    ("environmental", "Environmental"),
    ("social", "Social"),
    ("governance", "Governance"),
    ("digital_transformation", "Digital"),
)
if {key for key, _ in CATEGORIES} != {key for key, _, _ in PACK_CATEGORIES}:
    raise ImportError("src.digest.charts.CATEGORIES does not match src.digest.pack.CATEGORIES")
CATEGORY_LABELS = dict(CATEGORIES)

SQ, STEP, RING = 12, 20, 3  # mark size, mark pitch, ring offset
GAP = 2  # between a weekly bar's ESG part and the rest
MIN_PART = 2  # smallest drawn height of a non-zero ESG part, and width of a non-zero funnel bar
FUNNEL_LABELS = ("Mentioned a tracked brand", "About the brands", "About ESG topics")
# The labeling statuses the funnel caption's remainder sentence describes ("not about the brands,
# could not be read, or repeated another article's headline"), with the two inside the counts; a
# pack holding any other status is refused (#386)
FUNNEL_STATUSES = frozenset({"labeled", "skipped", "false_positive", "unlabelable", "deduplicated"})
# funnel.skips_outside_judged's classes, by the pack schema that defines them (#420, D080): pinned
# per version, so a later schema's classes never change what a committed 1.3 post is checked against
SKIP_CLASSES_BY_SCHEMA = {
    "1.3": frozenset({
        "insufficient_content",
        "no_brands_mentioned",
        "no_verdict",
        "brand_unjudged",
        "human_ruled",
        "llm_judged_without_row",
        "unattributed",
    }),
}
# Schemas with no skips_outside_judged: the outside-judged count is read from existing fields only
SCHEMAS_WITHOUT_SKIP_CLASSES = frozenset({"1.0", "1.1", "1.2"})
# The classes the remainder sentence describes: an article too short to read ("could not be read")
# and one naming no brand ("not about the brands"); a pack holding any other class is refused
FUNNEL_DESCRIBED_SKIPS = frozenset({SKIP_CLASS_INSUFFICIENT_CONTENT, SKIP_CLASS_NO_BRANDS_MENTIONED})
if not all(FUNNEL_DESCRIBED_SKIPS <= classes for classes in SKIP_CLASSES_BY_SCHEMA.values()):
    raise ImportError("src.digest.charts.FUNNEL_DESCRIBED_SKIPS is not in every SKIP_CLASSES_BY_SCHEMA set")
# Counting a human sportswear ruling as judged (D052 §2) is #426
HUMAN_RULED_FOLLOW_UP = "#426"
TOO_FEW = "too few to call a trend"  # a category row with fewer items than the pack's min_n
GLYPH_EM = 0.62  # a conservative average glyph width, in ems, for spacing labels in an unknown font
LABEL_MARGIN = 4  # least space between two labels on one line


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _day(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as e:
        raise DigestInputError(f"pack window date {value!r} is not YYYY-MM-DD") from e


def _short(d: date) -> str:
    return f"{_MONTHS[d.month - 1]} {d.day}"


def _long(d: date) -> str:
    return f"{_short(d)}, {d.year}"


def _window(start: date, end: date) -> str:
    """``Nov 20 – Dec 3, 2026``; the start's year too when the window crosses one."""
    head = _long(start) if start.year != end.year else _short(start)
    return f"{head} – {_long(end)}"


def _count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DigestInputError(f"pack field {field} is {value!r}, not a count")
    return value


def text_width(body: str, size: int) -> float:
    """An upper estimate of a label's width in viewBox units (the font is the page's)."""
    return len(body) * GLYPH_EM * size


def _label_at(bar_x: float, bar_w: float, label: str, left: float, right: float) -> tuple[float, str, float, float]:
    """Where a date label goes under its bar: centered on its own bar, or, where centering would
    run off the canvas, aligned to that bar's outer edge, so it is never centered under another week.
    Returns (x, anchor, span start, span end)."""
    width, center = text_width(label, MIN_FONT), bar_x + bar_w / 2
    if center - width / 2 < left:
        return bar_x, "start", bar_x, bar_x + width
    if center + width / 2 > right:
        return bar_x + bar_w, "end", bar_x + bar_w - width, bar_x + bar_w
    return center, "middle", center - width / 2, center + width / 2


def _date_labels(bars: list[float], bar_w: float, labels: list[str], left: float, right: float) -> dict[int, tuple[float, str]]:
    """Which weeks get a date label, and its x and anchor: every k-th week counted back from the
    last, k the smallest stride at which no two labels come within ``LABEL_MARGIN`` of each
    other."""
    n = len(bars)
    for k in range(1, n + 1):
        chosen = sorted(i for i in range(n) if (n - 1 - i) % k == 0)
        placed = {i: _label_at(bars[i], bar_w, labels[i], left, right) for i in chosen}
        spans = [placed[i][2:] for i in chosen]
        if all(a[1] + LABEL_MARGIN <= b[0] for a, b in zip(spans, spans[1:])):
            return {i: placed[i][:2] for i in chosen}
    return {n - 1: _label_at(bars[-1], bar_w, labels[-1], left, right)[:2]}


# ---------------------------------------------------------------- formatting


def _n(x: float) -> str:
    """A coordinate: at most two decimals, no trailing zeros."""
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _were(n: int) -> str:
    return "was" if n == 1 else "were"


def _text(x: float, y: float, body: str, *, size: int = 12, anchor: str = "start", cls: str = "", weight: str = "") -> str:
    attrs = f' class="{cls}"' if cls else ""
    attrs += f' font-weight="{weight}"' if weight else ""
    return (
        f'<text{attrs} x="{_n(x)}" y="{_n(y)}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="currentColor">{_esc(body)}</text>'
    )


def _figure(chart_id: str, height: float, title: str, caption: str, parts: list[str]) -> str:
    """One chart block: four lines with no blank line, which would end the HTML block for a
    CommonMark tool (Prettier, GitHub's preview) and leave the rest to be read as Markdown."""
    slug = _slug(chart_id)
    t = f"digest-chart-{slug}-title"
    svg = (
        f'<svg viewBox="0 0 {WIDTH} {_n(height)}" width="100%" role="img" aria-labelledby="{t}" '
        f'style="max-width:{MAX_WIDTH_PX}px;height:auto" font-family="inherit">'
        f'<title id="{t}">{_esc(title)}</title>'
        + "".join(parts) + "</svg>"
    )
    return "\n".join([
        f'<figure class="digest-figure" id="digest-chart-{slug}">',
        svg,
        f"<figcaption>{_esc(caption)}</figcaption>",
        "</figure>",
    ])


# ---------------------------------------------------------------- pack access


def _dict(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DigestInputError(f"pack {what} is not an object")
    return value


def _list(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise DigestInputError(f"pack {what} is not a list")
    return value


def chart_table(pack: dict[str, Any], trend_days: int) -> dict[str, Any]:
    """The trend table the charts read; refused for a schema 1.0 pack and for a later one whose
    table lacks the chart sections (a 1.1 pack fails closed, never as a pack without charts)."""
    check_pack(pack)
    if pack.get("schema_version") == SCHEMA_WITHOUT_CHARTS:
        raise DigestInputError(f"pack schema {SCHEMA_WITHOUT_CHARTS} has no chart data; charts need schema 1.1 (D063)")
    table = _dict(pack.get("trends"), "trends").get(str(trend_days))
    if table is None:
        raise DigestInputError(f"pack has no {trend_days}-day trend table")
    table = _dict(table, f"trends[{trend_days}]")
    missing = [key for key in ("brand_items", "weekly") if key not in table]
    if missing:
        raise DigestInputError(
            f"pack schema {pack.get('schema_version')} {trend_days}-day table has no {', '.join(missing)}"
        )
    _dict(table["brand_items"], "brand_items")
    _list(table["weekly"], "weekly")
    return table


def expected_ids(pack: dict[str, Any], trend_days: int) -> list[str]:
    """The charts a post on this pack holds: the funnel, the weekly totals, one per window brand."""
    table = chart_table(pack, trend_days)
    return [FUNNEL, WEEKLY] + [BRAND_PREFIX + brand for brand in alphabetical(table["brand_items"])]


# ---------------------------------------------------------------- the charts


def funnel_values(pack: dict[str, Any]) -> tuple[date, date, tuple[int, int, int]]:
    """The window's dates and the funnel's three counts, in ``FUNNEL_LABELS``' order.

    Refuses a pack the funnel caption would misstate (#386): counts out of order, an article in
    a labeling status the caption's remainder sentence does not describe (``FUNNEL_STATUSES``),
    a labeled article outside the third count, or a skip outside the second count that the
    sentence does not describe (#420): on a 1.3 pack, a ``funnel.skips_outside_judged`` class
    outside ``FUNNEL_DESCRIBED_SKIPS`` (the section must hold exactly its schema's classes and
    add up to the outside-judged skips); on an earlier pack, which does not split them, any such
    skip. The chart, the view-4 methods footer and the OG card all read the counts here, so they
    refuse together.
    """
    try:
        window = _dict(pack["window"], "window")
        start, end = _day(window["start"]), _day(window["end"])
        funnel = _dict(pack["funnel"], "funnel")
        collected, judged, labeled = values = (
            _count(funnel["collected"], "funnel.collected"),
            _count(_dict(pack["esg_share"], "esg_share")["judged_articles"], "esg_share.judged_articles"),
            _count(pack["esg_share"]["labeled_judged_articles"], "esg_share.labeled_judged_articles"),
        )
        by_status = {
            status: _count(n, f"funnel.by_status.{status}")
            for status, n in _dict(funnel["by_status"], "funnel.by_status").items()
        }
    except KeyError as e:
        raise DigestInputError(f"pack has no {e.args[0]}") from e
    if judged > collected:
        raise DigestInputError(f"pack esg_share.judged_articles {judged} exceeds funnel.collected {collected}")
    if labeled > judged:
        raise DigestInputError(
            f"pack esg_share.labeled_judged_articles {labeled} exceeds esg_share.judged_articles {judged}"
        )
    undescribed = sorted(status for status, n in by_status.items() if n and status not in FUNNEL_STATUSES)
    if undescribed:
        listed = ", ".join(f"{by_status[status]} {status}" for status in undescribed)
        raise DigestInputError(
            f"pack funnel.by_status holds {listed}: the funnel caption would call them not about "
            "the brands, unreadable or duplicates; label them, or resolve them, and rebuild the pack"
        )
    if by_status.get("labeled", 0) > labeled:
        raise DigestInputError(
            f"pack funnel.by_status holds {by_status['labeled']} labeled articles but "
            f"esg_share.labeled_judged_articles is {labeled}: the funnel caption would call the "
            "labeled articles without a sportswear judgment not about the brands"
        )
    _refuse_undescribed_skips(pack, funnel, by_status.get("skipped", 0) - (judged - labeled))
    return start, end, values


def _refuse_undescribed_skips(pack: dict[str, Any], funnel: dict[str, Any], outside: int) -> None:
    """Refuse a skip outside ``esg_share.judged_articles`` the remainder sentence does not
    describe; ``outside`` is ``by_status.skipped`` less the judged skips (#420, D080)."""
    version = pack.get("schema_version")
    if version in SCHEMAS_WITHOUT_SKIP_CLASSES:
        # Below 0 only on a hand-made pack whose statuses do not cover the judged count
        if outside > 0:
            raise DigestInputError(
                f"pack schema {version} holds {outside} skipped articles outside "
                "esg_share.judged_articles and does not say why: the funnel caption could call "
                "them not about the brands; rebuild the pack with build_digest_pack.py"
            )
        return
    expected = SKIP_CLASSES_BY_SCHEMA.get(version)
    if expected is None:
        raise DigestInputError(f"the funnel does not read pack schema {version!r}")
    section = _dict(funnel.get("skips_outside_judged"), "funnel.skips_outside_judged")
    if set(section) != expected:
        raise DigestInputError(
            f"pack funnel.skips_outside_judged holds {sorted(section)}, not schema {version}'s "
            f"classes {sorted(expected)}"
        )
    counts = {cls: _count(n, f"funnel.skips_outside_judged.{cls}") for cls, n in section.items()}
    if sum(counts.values()) != outside:
        raise DigestInputError(
            f"pack funnel.skips_outside_judged adds up to {sum(counts.values())}, but "
            f"funnel.by_status.skipped less the judged skips is {outside}"
        )
    undescribed = sorted(cls for cls, n in counts.items() if n and cls not in FUNNEL_DESCRIBED_SKIPS)
    if undescribed:
        listed = ", ".join(f"{counts[cls]} {cls}" for cls in undescribed)
        follow_up = (
            f"; counting a human ruling as judged is {HUMAN_RULED_FOLLOW_UP}"
            if SKIP_CLASS_HUMAN_RULED in undescribed else ""
        )
        raise DigestInputError(
            f"pack funnel.skips_outside_judged holds {listed}: the funnel caption would call them "
            "not about the brands, unreadable or duplicates; relabel or rule them, and rebuild "
            f"the pack{follow_up}"
        )


def funnel_caption(pack: dict[str, Any]) -> str:
    """The funnel's three counts in words, and the articles between the first two (left out at
    0): the chart's caption and the methods footer's funnel (one wording, D065)."""
    start, end, (collected, judged, labeled) = funnel_values(pack)
    of_those = "none" if judged == 0 else str(labeled)
    # The third count is every labeled judged article, so it names every category, Digital
    # included (#386). The remainder can hold articles never judged (unlabelable, a title
    # duplicate) beside ones judged not about the brands, so it is not called a judgment.
    # funnel_values refuses a status the sentence does not describe, a labeled article outside
    # the third count, and a skip outside the second count of a class the sentence does not
    # describe (#420, D080). The pack splits the remainder by labeling status, and a status is
    # not a cause (an unlabelable article failed to scrape or named none of its brands), so the
    # sentence names the causes without counting them (D065, amended #386)
    other = collected - judged
    if other == 0:
        remainder = ""
    else:
        subject = "The other article was" if other == 1 else f"The other {other} were"
        remainder = (
            f"{subject} not about the brands, could not be read, or repeated another article's "
            "headline. "
        )
    return (
        f"From {_window(start, end)}, {_plural(collected, 'article')} mentioned a brand we track; {judged} "
        f"{_were(judged)} about the brands themselves, and {of_those} of those "
        f"{_were(labeled if judged else 0)} about environmental, social, governance or digital topics. "
        f"{remainder}Counted before near-duplicate stories were removed."
    )


def funnel_svg(pack: dict[str, Any]) -> str:
    """The window's funnel: a label above each of three bars, counted before near-duplicate removal."""
    start, end, values = funnel_values(pack)
    dates = _window(start, end)
    top = max(values)
    bar_max, row_h, first = WIDTH - PAD - 56, 46.0, 30.0
    parts = [_text(PAD, 14, dates, size=12, cls="dc-dates")]
    for i, (label, value) in enumerate(zip(FUNNEL_LABELS, values)):
        y = first + i * row_h
        width = max(MIN_PART, value / top * bar_max) if value else 0.0
        parts.append(_text(PAD, y + 12, label, size=12, cls="dc-funnel-label"))
        parts.append(
            f'<rect class="dc-funnel-bar" x="{PAD}" y="{_n(y + 18)}" width="{_n(width)}" height="18" '
            f'fill="{ESG if i == 2 else OTHER}" />'
        )
        parts.append(_text(PAD + width + 6, y + 32, str(value), size=14, cls="dc-value", weight="600"))
    return _figure(FUNNEL, first + 3 * row_h, "From news coverage to ESG news", funnel_caption(pack), parts)


def _week_rows(weeks: list[Any]) -> list[tuple[Any, int, int, int, int]]:
    rows = []
    for w in weeks:
        w = _dict(w, "weekly row")
        try:
            judged = _count(w["judged"], "weekly.judged")
            labeled = _count(w["labeled"], "weekly.labeled")
            row = (_day(w["week_end"]), judged, labeled,
                   _count(w["days_in_trend"], "weekly.days_in_trend"),
                   _count(w["days_in_window"], "weekly.days_in_window"))
        except KeyError as e:
            raise DigestInputError(f"pack weekly row has no {e.args[0]}") from e
        if labeled > judged:
            raise DigestInputError(f"week ending {w['week_end']}: labeled {labeled} > judged {judged}")
        rows.append(row)
    return rows


def weekly_svg(pack: dict[str, Any], trend_days: int) -> str:
    """Articles about the brands per week ending Sunday, the ESG part in color; window weeks outlined."""
    rows = _week_rows(chart_table(pack, trend_days)["weekly"])
    if not rows:
        raise DigestInputError(f"the {trend_days}-day trend table has no weeks")
    left, right, top_y, bottom = float(PAD), float(WIDTH - PAD), 40.0, 180.0
    slot = (right - left) / len(rows)
    bar_w = slot * 0.72
    top = max(r[1] for r in rows)
    scale = (bottom - top_y) / top if top else 0.0
    parts: list[str] = []
    in_window = [i for i, r in enumerate(rows) if r[4] > 0]
    if in_window:
        x0 = left + in_window[0] * slot
        parts.append(
            f'<rect class="dc-week-window" x="{_n(x0)}" y="{_n(top_y - 22)}" width="{_n(len(in_window) * slot)}" '
            f'height="{_n(bottom - top_y + 22)}" rx="4" fill="none" stroke="currentColor" stroke-width="1.5" '
            'stroke-dasharray="4 3" />'
        )
        parts.append(_text(x0 + len(in_window) * slot, top_y - 28, "this issue", size=MIN_FONT, anchor="end"))
    bars = [left + i * slot + (slot - bar_w) / 2 for i in range(len(rows))]
    dates = _date_labels(bars, bar_w, [_short(r[0]) for r in rows], left, right)
    # Values on every bar or on none: an unlabeled bar would read as a missing number
    show_values = text_width(str(top), MIN_FONT) + LABEL_MARGIN <= slot
    for i, (week, judged, labeled, days_in_trend, _) in enumerate(rows):
        x = left + i * slot + (slot - bar_w) / 2
        h_j = judged * scale
        h_l = max(MIN_PART, labeled * scale) if labeled else 0.0
        h_o = max(h_j - h_l - (GAP if labeled else 0.0), 0.0)
        parts.append(
            f'<rect class="dc-week-other" x="{_n(x)}" y="{_n(bottom - h_j)}" width="{_n(bar_w)}" height="{_n(h_o)}" fill="{OTHER}" />'
        )
        parts.append(
            f'<rect class="dc-week-esg" x="{_n(x)}" y="{_n(bottom - h_l)}" width="{_n(bar_w)}" height="{_n(h_l)}" fill="{ESG}" />'
        )
        if show_values:
            parts.append(_text(x + bar_w / 2, bottom - h_j - 4, str(judged), size=MIN_FONT, anchor="middle", cls="dc-value"))
        if i in dates:
            at, anchor = dates[i]
            parts.append(_text(at, bottom + 15, _short(week), size=MIN_FONT, anchor=anchor, cls="dc-date"))
    parts.append(
        f'<line x1="{_n(left)}" y1="{_n(bottom)}" x2="{_n(right)}" y2="{_n(bottom)}" stroke="currentColor" stroke-width="1" />'
    )
    legend_y = bottom + 38
    parts.append(f'<rect class="dc-legend" x="{PAD}" y="{_n(legend_y - 10)}" width="12" height="12" fill="{ESG}" />')
    parts.append(_text(PAD + 18, legend_y, "about ESG topics", size=MIN_FONT))
    parts.append(f'<rect class="dc-legend" x="{PAD}" y="{_n(legend_y + 8)}" width="12" height="12" fill="{OTHER}" />')
    parts.append(_text(PAD + 18, legend_y + 18, "about the brands, other topics", size=MIN_FONT))
    n_weeks = len(rows)
    listed = "; ".join(
        f"week ending {_short(week)}: {judged} ({labeled} about ESG)"
        + (f", {days_in_trend} days only" if days_in_trend < 7 else "")
        for week, judged, labeled, days_in_trend, _ in rows
    )
    marked = ", ".join(_short(rows[i][0]) for i in in_window)
    caption = (
        f"Articles about the brands each week over the last {_plural(n_weeks, 'week')}, all brands "
        f"together, after near-duplicate stories were removed; the part about ESG topics is in color "
        f"at the foot of each bar, and the outlined weeks are this issue's ({marked}). By week: {listed}."
    )
    return _figure(WEEKLY, legend_y + 26, f"The last {_plural(n_weeks, 'week')}", caption, parts)


@dataclass(frozen=True)
class _Row:
    category: str
    items: tuple[dict[str, Any], ...]

    def count(self, sentiment: str) -> int:
        return sum(1 for item in self.items if item["sentiment"] == sentiment)

    @property
    def in_window(self) -> int:
        return sum(1 for item in self.items if item["in_window"])

    def label(self) -> str:
        """The row's visible label: category and counts, short enough for a phone."""
        text = f"{CATEGORY_LABELS[self.category]} · {_plural(len(self.items), 'item')}"
        return text + (f" · {self.in_window} in this issue" if self.in_window else "")

    def words(self, min_n: int) -> str:
        """The row's counts in full, for the caption, and below ``min_n`` that they are too few to
        call a trend (D062, D065)."""
        split = ", ".join(f"{self.count(s)} {SENTIMENT_WORDS[s]}" for s in SENTIMENT_ORDER if self.count(s))
        text = f"{CATEGORY_LABELS[self.category]}: {_plural(len(self.items), 'item')} ({split})"
        text += f", {self.in_window} in this issue" if self.in_window else ""
        return text + (f", {TOO_FEW}" if len(self.items) < min_n else "")


def _brand_rows(items: Any, brand: str) -> list[_Row]:
    by_category: dict[str, list[dict[str, Any]]] = {}
    for item in _list(items, f"brand_items[{brand}]"):
        item = _dict(item, f"brand_items[{brand}] item")
        if item.get("category") not in CATEGORY_LABELS:
            raise DigestInputError(f"{brand}: item category {item.get('category')!r} is not a known category")
        if item.get("sentiment") not in SENTIMENT_WORDS:
            raise DigestInputError(f"{brand}: item sentiment {item.get('sentiment')!r} is not a known sentiment")
        if not isinstance(item.get("in_window"), bool):
            raise DigestInputError(f"{brand}: item in_window {item.get('in_window')!r} is not true or false")
        by_category.setdefault(item["category"], []).append(item)
    order = {s: i for i, s in enumerate(SENTIMENT_ORDER)}
    return [
        _Row(key, tuple(sorted(by_category[key], key=lambda r: (order[r["sentiment"]], str(r.get("date")), str(r.get("article_id"))))))
        for key in CATEGORY_LABELS if key in by_category
    ]


def _mark(x: float, y: float, sentiment: str, cls: str) -> list[str]:
    """One item's mark, its shape telling the sentiment as well as its color."""
    if sentiment == "negative":
        return [f'<rect class="{cls}" x="{_n(x)}" y="{_n(y)}" width="{SQ}" height="{SQ}" rx="2" fill="{NEGATIVE}" />']
    if sentiment == "positive":
        r = SQ / 2
        return [f'<circle class="{cls}" cx="{_n(x + r)}" cy="{_n(y + r)}" r="{_n(r)}" fill="{POSITIVE}" />']
    if sentiment == "neutral":
        return [
            f'<rect class="{cls}" x="{_n(x + 1)}" y="{_n(y + 1)}" width="{SQ - 2}" height="{SQ - 2}" rx="2" '
            'fill="none" stroke="currentColor" stroke-width="2" />'
        ]
    return [  # mixed: an outlined square, its upper-left half blue, its lower-right half hollow
        f'<rect class="{cls}" x="{_n(x + 1)}" y="{_n(y + 1)}" width="{SQ - 2}" height="{SQ - 2}" '
        'fill="none" stroke="currentColor" stroke-width="2" />',
        f'<polygon class="dc-half" points="{_n(x)},{_n(y)} {_n(x + SQ)},{_n(y)} {_n(x)},{_n(y + SQ)}" fill="{POSITIVE}" />',
    ]


def _ring(x: float, y: float, cls: str) -> str:
    return (
        f'<rect class="{cls}" x="{_n(x - RING)}" y="{_n(y - RING)}" width="{SQ + 2 * RING}" '
        f'height="{SQ + 2 * RING}" rx="4" fill="none" stroke="currentColor" stroke-width="1.5" />'
    )


def _window_count(rows: list[_Row]) -> int:
    return sum(r.in_window for r in rows)


def brand_window_items(pack: dict[str, Any], trend_days: int) -> dict[str, int]:
    """Each window brand's ESG items in this issue: the count its chart caption states ("<M> of them
    in this issue"), read the way the caption reads it. The OG card's right panel (#365, D069)."""
    table = chart_table(pack, trend_days)
    return {brand: _window_count(_brand_rows(items, brand)) for brand, items in table["brand_items"].items()}


def brand_context_svg(pack: dict[str, Any], trend_days: int, brand: str) -> str:
    """One brand's ESG items over the trend window, a row of marks per category."""
    table = chart_table(pack, trend_days)
    if brand not in table["brand_items"]:
        raise DigestInputError(f"{brand} has no items in the {trend_days}-day trend table")
    rows = _brand_rows(table["brand_items"][brand], brand)
    min_n = pack_min_n(pack)
    x0 = PAD + RING
    per_line = int((WIDTH - x0 - RING) // STEP)
    parts = [_text(PAD, 15, f"{brand} · last {trend_days} days", size=13, weight="600")]
    y = 26.0
    for row in rows:
        y += 16
        parts.append(_text(PAD, y, row.label(), size=12, cls="dc-row-label"))
        y += 9
        for i, item in enumerate(row.items):
            line, col = divmod(i, per_line)
            x, mark_y = x0 + col * STEP, y + line * STEP
            if item["in_window"]:
                parts.append(_ring(x, mark_y, "dc-ring"))
            parts.extend(_mark(x, mark_y, item["sentiment"], f"dc-mark dc-{item['sentiment']}"))
        y += (-(-len(row.items) // per_line)) * STEP
    # The mixed key, and its caption phrase, only on a chart that draws a mixed mark (#367)
    mixed = any(item["sentiment"] == CONFLICTING for row in rows for item in row.items)
    keys = [s for s in SENTIMENT_ORDER if mixed or s != CONFLICTING]
    legend: list[tuple[str, str]] = [(s, SENTIMENT_WORDS[s]) for s in keys] + [("ring", "in this issue")]
    legend_y = y + 18
    for i, (key, word) in enumerate(legend):
        line, col = divmod(i, 3)
        lx, ly = x0 + col * 118, legend_y + line * 22
        if key == "ring":
            parts.append(f'<rect class="dc-legend" x="{_n(lx)}" y="{_n(ly - 10)}" width="{SQ}" height="{SQ}" rx="2" fill="{OTHER}" />')
            parts.append(_ring(lx, ly - 10, "dc-legend"))
        else:
            parts.extend(_mark(lx, ly - 10, key, "dc-legend"))
        parts.append(_text(lx + SQ + 6 + (RING if key == "ring" else 0), ly, word, size=MIN_FONT, cls="dc-legend-label"))
    total = sum(len(r.items) for r in rows)
    now = _window_count(rows)
    caption = (
        f"{brand}: {_plural(total, 'ESG item')} over the last {trend_days} days, {now} of them in this "
        "issue, one mark per article and topic: a red square negative, a hollow square neutral, a "
        f"blue circle positive{', a half-filled square mixed' if mixed else ''}; a ring marks this "
        "issue's items. "
        + "; ".join(r.words(min_n) for r in rows) + "."
    )
    return _figure(BRAND_PREFIX + brand, legend_y + 30, f"{brand} · last {trend_days} days", caption, parts)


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
    duplicate marker, a marker pair without a blank line before it or after it, and any other HTML
    comment naming ``digest-chart``."""
    blocks: list[Block] = []
    findings: list[str] = []
    seen: dict[str, int] = {}
    current: tuple[str, int] | None = None
    body: list[str] = []
    lines = text.split("\n")
    for number, line in enumerate(lines, start=1):
        opened = OPEN.match(line)
        if current is None:
            if opened:
                current, body = (opened.group(1), number), []
                if number > 1 and lines[number - 2].strip():
                    findings.append(f"line {number}: chart marker needs a blank line before it")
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
            if number < len(lines) and lines[number].strip():
                findings.append(f"line {number}: chart {chart_id} needs a blank line after its closing marker")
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
    structure, unknown ids, a block that differs, and, when ``require_all`` (a post), an expected
    chart with no marker or an empty one. Without it (a draft), an empty block counts as absent."""
    blocks, findings = parse_markers(text)
    findings += _id_findings(blocks, expected)
    for block in blocks:
        if block.chart_id not in expected or block.content == expected[block.chart_id]:
            continue
        if not block.content.strip():
            if require_all:
                findings.append(f"line {block.open_line}: chart {block.chart_id} is empty; run digest_issue.py charts --write")
        else:
            findings.append(f"line {block.open_line}: chart {block.chart_id} does not match the pack; run digest_issue.py charts --write")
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


def placement(text: str, pack: dict[str, Any], trend_days: int) -> list[str]:
    """A view-4 file's brand charts outside their brand's section (#361, D067): each
    ``brand:<B>`` marker must sit inside the brand sections, in B's (``refs.sections``; its
    structure findings are the claim check's to report)."""
    found, _ = sections(text, pack, trend_days)
    blocks, _ = parse_markers(text)
    out = []
    for block in blocks:
        if not block.chart_id.startswith(BRAND_PREFIX):
            continue
        brand = block.chart_id[len(BRAND_PREFIX):]
        holder = section_at(found, block.open_line)
        if holder != brand:
            where = f"in the {holder} section" if holder else "outside the brand sections"
            out.append(f"line {block.open_line}: chart {block.chart_id} is {where}, not under its brand's heading")
    return out


def check_charts(
    text: str, pack: dict[str, Any], trend_days: int | None, post: bool, view4: bool = False
) -> list[str]:
    """The chart findings for a post or draft on ``pack``. A schema 1.0 pack has no chart data and
    admits no marker; on any later schema a post must hold exactly the expected charts, each equal
    to what the pack generates (a pack missing a chart section is refused, never passed), and a
    draft has the charts it holds verified, an empty block counting as absent for completeness
    while its id is still checked. ``trend_days`` is the file's ``digest_trend_days``; it is needed
    whenever a block is checked, and a draft whose pairs are all empty is passed without it. On a
    view-4 file (``view4``) each brand chart must also sit in its brand's section (``placement``),
    which needs ``trend_days``."""
    found = _check_charts(text, pack, trend_days, post)
    if view4:
        if trend_days is None:
            raise DigestInputError("the file records no digest_trend_days, which its brand sections are read from")
        found += placement(text, pack, trend_days)
    return found


def _check_charts(text: str, pack: dict[str, Any], trend_days: int | None, post: bool) -> list[str]:
    blocks, structure = parse_markers(text)
    if pack.get("schema_version") == SCHEMA_WITHOUT_CHARTS:
        return structure + [
            f"line {b.open_line}: chart {b.chart_id} on a pack with no chart data (schema "
            f"{SCHEMA_WITHOUT_CHARTS})" for b in blocks
        ]
    if not post and trend_days is None and not structure and not any(b.content.strip() for b in blocks):
        return []  # nothing to check that needs the trend table; with it, an empty pair's id is checked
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
    """A standalone page showing every chart on the site's light and dark backgrounds at desktop
    width, and on the light background at a phone's column width."""
    panes = []
    for chart_id, block in blocks.items():
        for name, bg, fg, width in (
            ("light", LIGHT_BG, LIGHT_TEXT, f"{MAX_WIDTH_PX}px"),
            ("dark", DARK_BG, DARK_TEXT, f"{MAX_WIDTH_PX}px"),
            (f"phone, {PHONE_PX}px", LIGHT_BG, LIGHT_TEXT, f"{PHONE_PX}px"),
        ):
            panes.append(
                f'<section style="background:{bg};color:{fg};padding:16px;font-family:sans-serif;font-size:16px">'
                f'<p><code>{_esc(chart_id)}</code> · {name}</p>\n<div style="width:{width}">{block}</div>\n</section>'
            )
    return (
        "<!doctype html>\n<html><head><meta charset=\"utf-8\">"
        # The site's Bootstrap reboot sets this; a browser's default 40px side margins would shrink the charts
        f"<title>{_esc(title)}</title><style>figure{{margin:0 0 1rem}}</style></head>\n<body style=\"margin:0;display:grid;"
        "grid-template-columns:repeat(3,max-content);gap:0\">\n"
        + "\n".join(panes) + "\n</body></html>\n"
    )
