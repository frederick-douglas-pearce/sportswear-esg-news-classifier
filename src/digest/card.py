"""The digest issue's OG-card brief, filled from its data pack (#343, D060).

`card_brief` fills `tooling/og-card.digest.toml` with the pack's figures, worded as the post states
them, so the card cannot show a number the post does not:

- Left panel, the window's funnel: `funnel.collected`, `esg_share.judged_articles`,
  "`esg_share.labeled_judged_articles` of `esg_share.judged_articles`" (digest prompt rule 7:
  counts, never a percent; a null share is stated as none judged) and `dedup.after`, the issue's
  n (rule 5).
- Right panel, the trend window's category rows from `trend_levels`: a category's deduplicated
  brand items only where they reach the pack's `min_n`, the gate the post's trends section uses.
  A row below it is left blank; when no row reaches it, the panel says so.

The trend table must be the post's (`digest_trend_days`): a pack can hold several.

Pure: pack in, brief text out; the same pack and arguments give the same bytes. A prompt version
that changes rule 7's share wording or the trend gate updates this module too.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from src.digest.changes import DigestInputError, check_pack, select_trend_days, trend_levels

TEMPLATE = Path(__file__).resolve().parent.parent.parent / "tooling" / "og-card.digest.toml"

# Pack category keys in card order, with the label the card shows
CATEGORIES = (
    ("environmental", "Environmental"),
    ("social", "Social"),
    ("governance", "Governance"),
    ("digital_transformation", "Digital"),
)


def _day(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as e:
        raise DigestInputError(f"pack window date {value!r} is not YYYY-MM-DD") from e


def _long(d: date) -> str:
    return f"{d:%b} {d.day}, {d.year}"


def _window(start: date, end: date) -> str:
    """``Nov 20 – Dec 3, 2026``; the start's year too when the window crosses one."""
    head = _long(start) if start.year != end.year else f"{start:%b} {start.day}"
    return f"{head} – {_long(end)}"


def _toml_string(value: str) -> str:
    """The body of a TOML basic string (the template supplies the quotes)."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DigestInputError(f"pack field {field} is {value!r}, not a count")
    return value


def funnel_rows(pack: dict[str, Any]) -> dict[str, str]:
    """The left panel's four values, each one pack field."""
    try:
        collected = _count(pack["funnel"]["collected"], "funnel.collected")
        share = pack["esg_share"]
        judged = _count(share["judged_articles"], "esg_share.judged_articles")
        labeled_judged = _count(share["labeled_judged_articles"], "esg_share.labeled_judged_articles")
        null_share = share["share"] is None
        after = _count(pack["dedup"]["after"], "dedup.after")
    except KeyError as e:
        raise DigestInputError(f"pack has no {e.args[0]}") from e
    return {
        "collected": str(collected),
        "judged": str(judged),
        "with_esg": "none judged" if null_share else f"{labeled_judged} of {judged}",
        "labeled": str(after),
    }


def trend_rows(pack: dict[str, Any], trend_days: int, share_min_labeled: int) -> tuple[list[list[str]], int]:
    """The right panel's rows and the pack's ``min_n``.

    ``share_min_labeled`` gates only ``trend_levels``' per-brand shares, which the card does not
    read; the caller passes the production digest prompt's value so the call is the post's.
    """
    levels = trend_levels(None, pack, trend_days, share_min_labeled)
    shown = {row["category"]: row["brand_items_deduplicated"] for row in levels["industry_by_category"]}
    min_n = levels["min_n"]
    if not any(key in shown for key, _ in CATEGORIES):
        return [[f"No category reached n ≥ {min_n}", ""], ["", ""], ["", ""], ["", ""]], min_n
    return [
        [label, f"{shown[key]} items" if key in shown else ""] for key, label in CATEGORIES
    ], min_n


def _rows_toml(rows: list[list[str]]) -> str:
    lines = [f'  ["{_toml_string(label)}", "{_toml_string(value)}"],' for label, value in rows]
    return "[\n" + "\n".join(lines) + "\n]"


def card_brief(
    pack: dict[str, Any],
    trend_days: int | None,
    share_min_labeled: int,
    template: str | None = None,
) -> str:
    """The filled digest brief for ``pack``, using its ``trend_days`` table (the post's)."""
    check_pack(pack)
    days = select_trend_days(pack, trend_days)
    try:
        window = pack["window"]
        start, end = _day(window["start"]), _day(window["end"])
        window_days = _count(window["days"], "window.days")
    except KeyError as e:
        raise DigestInputError(f"pack window has no {e.args[0]}") from e
    rows, min_n = trend_rows(pack, days, share_min_labeled)
    values = {
        "end": _long(end),
        "window": _window(start, end),
        "window_days": str(window_days),
        "trend_days": str(days),
        "min_n": str(min_n),
        **funnel_rows(pack),
    }
    text = TEMPLATE.read_text(encoding="utf-8") if template is None else template
    for key, value in values.items():
        text = text.replace("{" + key + "}", _toml_string(value))
    text = text.replace("{trend_rows}", _rows_toml(rows))
    # A brief records where it came from; the template's own header is about the template
    header = (
        f"# OG-card brief generated from digest pack {pack['content_sha256']} "
        f"({days}-day trend table) by scripts/digest_issue.py card (#343).\n"
        "# Regenerate rather than edit: every figure is a pack field.\n\n"
    )
    body = text[text.index("[card]"):]
    if "{" in body:
        leftover = body[body.index("{"):].split("}", 1)[0] + "}"
        raise DigestInputError(f"card template has an unfilled placeholder {leftover}")
    return header + body
