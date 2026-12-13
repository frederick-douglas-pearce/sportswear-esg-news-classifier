"""The digest issue's OG-card brief, filled from its data pack (#343, D060; redesigned #365, D069).

`card_brief` fills `tooling/og-card.digest.toml`. Every count in the panel rows but the overflow
row's is a figure the post states, in its words; the left sublabel's day count is derived from the
window dates the post states, and the overflow row's count of further brands from the post's brand
row:

- Left panel, `This issue`: the funnel chart's three labels and counts (`charts.FUNNEL_LABELS`,
  `charts.funnel_values`: `funnel.collected`, `esg_share.judged_articles`,
  `esg_share.labeled_judged_articles`, counted before near-duplicate removal), then `dedup.after`,
  which the view-4 methods footer states as the ESG articles that remain after near-duplicate
  stories were removed (`DEDUP_LABEL`).
- Right panel, `Brands in this issue`: each window brand (`refs.window_brands`, in the post's
  `refs.alphabetical` order) with its ESG items in this issue, the count its brand chart caption
  states ("<M> of them in this issue", `charts.brand_window_items`). An item is one per article and
  topic, so the brand rows can sum past the left panel's last row; the panel's sublabel says so.
  The count is read through the same `charts._brand_rows` and `charts._window_count` the caption
  uses.
  More than `MAX_BRAND_ROWS` brands: the five with the most window items, listed in the same order,
  then a row naming how many more.

The panels have equal row counts (the renderer aligns them by index), the shorter padded with blank
rows. The subhead's "about 50 sportswear and outdoor brands" is the template's fixed description of
the series, not a pack field.

Coupling (D069): the funnel labels, funnel counts and per-brand window items come from
`src.digest.charts`, so they change with the charts; `DEDUP_LABEL` is this module's own wording and
follows `draft.methods_footer`'s view-4 sentence. This module depends on `charts`, never the reverse.

Deterministic: the same pack, arguments and template give the same bytes (no date or locale is
read).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.digest.changes import DigestInputError, check_pack, select_trend_days
from src.digest.charts import (
    FUNNEL_LABELS,
    _count,
    _day,
    _long,
    _window,
    brand_window_items,
    chart_table,
    funnel_values,
)
from src.digest.refs import alphabetical

TEMPLATE = Path(__file__).resolve().parent.parent.parent / "tooling" / "og-card.digest.toml"

# The left panel's last row: `dedup.after`, as the view-4 methods footer states it
DEDUP_LABEL = "ESG, after removing duplicates"
MAX_BRAND_ROWS = 6  # brand rows shown before the panel lists the most-covered five and a count
NO_BRANDS = "No brand with ESG items"
MIN_ROWS = len(FUNNEL_LABELS) + 1  # the left panel's rows


def _items(n: int) -> str:
    return f"{n} ESG item" if n == 1 else f"{n} ESG items"


def funnel_rows(pack: dict[str, Any]) -> list[list[str]]:
    """The left panel: the funnel chart's labels and counts, then ``dedup.after``."""
    _, _, values = funnel_values(pack)
    try:
        after = _count(pack["dedup"]["after"], "dedup.after")
    except (KeyError, TypeError) as e:
        raise DigestInputError("pack has no dedup.after") from e
    return [[label, str(value)] for label, value in zip(FUNNEL_LABELS, values)] + [[DEDUP_LABEL, str(after)]]


def brand_rows(pack: dict[str, Any], trend_days: int) -> list[list[str]]:
    """The right panel: each window brand and its ESG items in this issue, in the post's order."""
    counts = brand_window_items(pack, trend_days)
    order = alphabetical(counts)
    if not order:
        return [[NO_BRANDS, ""]]
    if len(order) <= MAX_BRAND_ROWS:
        return [[brand, _items(counts[brand])] for brand in order]
    rank = {brand: i for i, brand in enumerate(order)}
    kept = set(sorted(order, key=lambda b: (-counts[b], rank[b]))[: MAX_BRAND_ROWS - 1])
    shown = [[brand, _items(counts[brand])] for brand in order if brand in kept]
    return shown + [[f"and {len(order) - len(kept)} more brands", ""]]


def _pad(rows: list[list[str]], n: int) -> list[list[str]]:
    return rows + [["", ""] for _ in range(n - len(rows))]


def _toml_string(value: str) -> str:
    """The body of a TOML basic string (the template supplies the quotes)."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _rows_toml(rows: list[list[str]]) -> str:
    lines = [f'  ["{_toml_string(label)}", "{_toml_string(value)}"],' for label, value in rows]
    return "[\n" + "\n".join(lines) + "\n]"


def card_brief(pack: dict[str, Any], trend_days: int | None, template: str | None = None) -> str:
    """The filled digest brief for ``pack``, reading window brands from its ``trend_days`` table."""
    check_pack(pack)  # the hash, before any field is read
    days = select_trend_days(pack, trend_days)
    chart_table(pack, days)  # refuses a pack without brand_items (schema 1.0)
    try:
        window = pack["window"]
        start, end = _day(window["start"]), _day(window["end"])
        recorded = _count(window["days"], "window.days")
    except KeyError as e:
        raise DigestInputError(f"pack window has no {e.args[0]}") from e
    # The sublabel states the day count of the dates the post states, never a field that could differ
    window_days = (end - start).days + 1
    if window_days != recorded:
        raise DigestInputError(
            f"pack window.days is {recorded}, but {window['start']} to {window['end']} is {window_days} days"
        )
    left, right = funnel_rows(pack), brand_rows(pack, days)
    n = max(MIN_ROWS, len(right))
    values = {"end": _long(end), "window": _window(start, end), "window_days": str(window_days)}
    text = TEMPLATE.read_text(encoding="utf-8") if template is None else template
    for key, value in values.items():
        text = text.replace("{" + key + "}", _toml_string(value))
    text = text.replace("{funnel_rows}", _rows_toml(_pad(left, n)))
    text = text.replace("{brand_rows}", _rows_toml(_pad(right, n)))
    # A brief records where it came from; the template's own header is about the template
    header = (
        f"# OG-card brief generated from digest pack {pack['content_sha256']} "
        f"({days}-day trend table) by scripts/digest_issue.py card (#343, #365).\n"
        "# Regenerate rather than edit: every count in the panels is a figure the post states or derives from one.\n\n"
    )
    body = text[text.index("[card]"):]
    if "{" in body:
        leftover = body[body.index("{"):].split("}", 1)[0] + "}"
        raise DigestInputError(f"card template has an unfilled placeholder {leftover}")
    return header + body
