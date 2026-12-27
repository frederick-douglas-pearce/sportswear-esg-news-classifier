"""What the digest prompt reads from a pack: the trend changes between two issues (view 1, D053),
the trend window's current levels (view 2, D054), those levels with each excerpt marked by
whether it names the brand it is stored under (view 3, D057), or, for the reader-facing format,
the window's articles by citation key and brand with no pipeline count (view 4, D065).

The series rule is that the prompt receives numbers and never computes them (D052). Comparing
the previous issue's trend table with this one's, deciding which rows clear the minimum n, and
counting what a gate left out is counting, so it happens here. Everything in this module but ``load_pack`` (which reads a
file) is pure: it reads pack dicts and returns dicts.

A pack is checked before use: its ``schema_version`` must be one this module reads, and its
``content_sha256`` must match its body (``pack.content_hash``), so a pack edited by hand or
truncated is refused rather than summarized.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from src.digest.claims import names_brand
from src.digest.refs import alphabetical, citation_keys
from src.digest.pack import (
    SCHEMA_1_1_KEYS,
    SCHEMA_1_1_TREND_KEYS,
    SCHEMA_1_2_ARTICLE_KEYS,
    SCHEMA_1_3_FUNNEL_KEYS,
    content_hash,
)

# The pack schema versions this module reads (D052); 1.1, 1.2 and 1.3 add sections and fields views
# 1-3 drop (D063, D065, D080)
READABLE_SCHEMA_VERSIONS = frozenset({"1.0", "1.1", "1.2", "1.3"})

# The sentiment buckets a trend tally counts (pack.tally)
BUCKETS = ("positive", "neutral", "negative", "conflicting")


class DigestInputError(ValueError):
    """A pack, or a pair of packs, the digest refuses to draft from."""


def check_pack(pack: dict[str, Any], label: str = "pack") -> dict[str, Any]:
    """Refuse a pack whose schema this module does not read or whose hash does not match."""
    version = pack.get("schema_version")
    if version not in READABLE_SCHEMA_VERSIONS:
        raise DigestInputError(
            f"{label}: schema_version {version!r} is not one this draft reads "
            f"({sorted(READABLE_SCHEMA_VERSIONS)})"
        )
    recorded = pack.get("content_sha256")
    body = {k: v for k, v in pack.items() if k != "content_sha256"}
    actual = content_hash(body)
    if recorded != actual:
        raise DigestInputError(
            f"{label}: content_sha256 {recorded!r} does not match its body ({actual}); "
            "the file was changed after it was built"
        )
    return pack


def load_pack(path: Path, label: str = "pack") -> dict[str, Any]:
    """Read and check a pack file."""
    try:
        pack = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise DigestInputError(f"{label}: cannot read {path}: {e}") from e
    if not isinstance(pack, dict):
        raise DigestInputError(f"{label}: {path} is not a JSON object")
    return check_pack(pack, label)


def pack_min_n(pack: dict[str, Any]) -> int:
    """The minimum n the pack was built with; the digest never reads a code default (D053)."""
    try:
        return int(pack["provenance"]["arguments"]["min_n"])
    except (KeyError, TypeError, ValueError) as e:
        raise DigestInputError("pack records no provenance.arguments.min_n") from e


def select_trend_days(pack: dict[str, Any], requested: int | None) -> int:
    """The trend table to use: the pack's only one, or ``requested`` when it holds several."""
    available = sorted(int(days) for days in pack.get("trends", {}))
    if not available:
        raise DigestInputError("pack has no trend table")
    if requested is None:
        if len(available) > 1:
            raise DigestInputError(
                f"pack holds trend tables for {available} days; choose one with --trend-days"
            )
        return available[0]
    if requested not in available:
        raise DigestInputError(f"pack has no {requested}-day trend table (it has {available})")
    return requested


def prompt_view(pack: dict[str, Any], trend_days: int) -> dict[str, Any]:
    """The pack as the prompt sees it: one trend table, without what only an auditor reads.

    Left out: the dedup ``removed_pairs`` lists, the ``label_duplicates`` lists (their
    ``label_rows_collapsed`` count stays), ``provenance.row_counts``, every trend table but
    the one in use, schema 1.1's sections (``SCHEMA_1_1_KEYS``, ``SCHEMA_1_1_TREND_KEYS``) and
    schema 1.2's article fields (``SCHEMA_1_2_ARTICLE_KEYS``) and schema 1.3's funnel section
    (``SCHEMA_1_3_FUNNEL_KEYS``), so views 1-3 send a later pack's 1.0 fields only; its
    ``schema_version`` still reads as built (D063, D065, D080).
    Numbers the prompt states are
    untouched.
    """
    view = copy.deepcopy({
        k: v for k, v in pack.items() if k != "content_sha256" and k not in SCHEMA_1_1_KEYS
    })

    def trim(section: dict[str, Any]) -> None:
        dedup = section.get("dedup")
        if isinstance(dedup, dict):
            dedup.pop("removed_pairs", None)
        duplicates = section.get("label_duplicates")
        if isinstance(duplicates, dict):
            section["label_duplicates"] = {
                "label_rows_collapsed": duplicates.get("label_rows_collapsed", 0)
            }

    trim(view)
    funnel = view.get("funnel")
    if isinstance(funnel, dict):
        for field in SCHEMA_1_3_FUNNEL_KEYS:
            funnel.pop(field, None)
    for article in view.get("articles", []):
        for field in SCHEMA_1_2_ARTICLE_KEYS:
            article.pop(field, None)
    key = str(trend_days)
    if key not in view.get("trends", {}):
        raise DigestInputError(f"pack has no {trend_days}-day trend table")
    view["trends"] = {key: view["trends"][key]}
    trim(view["trends"][key])
    for field in SCHEMA_1_1_TREND_KEYS:
        view["trends"][key].pop(field, None)
    view.get("provenance", {}).pop("row_counts", None)
    return view


# The trend-table fields view 2's prompt reads only through ``trend_levels`` (D054): left in the
# pack view they would hand the prompt the same numbers again, without the gates
V2_TREND_FIELDS_DROPPED = ("tallies", "esg_share", "esg_share_by_brand", "below_min_n", "rank_movement")


def prompt_view_v2(pack: dict[str, Any], trend_days: int) -> dict[str, Any]:
    """View 2's pack: ``prompt_view`` without the trend table's raw counts.

    The trend table keeps its window, dedup counts, label-duplicate count and prompt versions;
    everything the trends section states comes from ``trend_levels``. ``rank_movement`` is left
    out of the prompt (it stays in the pack): scorecard snapshots can disagree with the
    recomputed labels, and ranks of brands with a few items invite causal stories.
    """
    view = prompt_view(pack, trend_days)
    trend = view["trends"][str(trend_days)]
    for key in V2_TREND_FIELDS_DROPPED:
        trend.pop(key, None)
    return view


def prompt_view_v3(pack: dict[str, Any], trend_days: int) -> dict[str, Any]:
    """View 3's pack: ``prompt_view_v2`` with each excerpt marked, and no pre-dedup sentiment split.

    Each excerpt string becomes ``{"text": ..., "names_brand": ...}``, in the same order;
    ``names_brand`` is ``claims.names_brand``, the excerpt half of the quote check (D056 §1), so the
    flag is true exactly when that half passes for the brand the excerpt is stored under.
    ``esg_share.numerator_tuples_by_sentiment`` is left out: it is counted before near-duplicate
    removal and can disagree with the deduplicated counts in the same post (D054 §7, #331).
    """
    view = prompt_view_v2(pack, trend_days)
    for article in view.get("articles", []):
        for brand, categories in (article.get("brands") or {}).items():
            for entry in categories.values():
                entry["excerpts"] = [
                    {"text": text, "names_brand": names_brand(text, brand) is not None}
                    for text in entry.get("excerpts") or []
                ]
    esg_share = view.get("esg_share")
    if isinstance(esg_share, dict):
        esg_share.pop("numerator_tuples_by_sentiment", None)
    return view


# The pack schemas view 4 reads: it needs 1.1's brand_items and story_groups and 1.2's article text;
# 1.3's funnel section is not in its input (it sends no funnel)
VIEW_4_SCHEMA_VERSIONS = frozenset({"1.2", "1.3"})


def _marked(text: str | None, brands: list[str]) -> dict[str, Any] | None:
    """Article text with, per brand, whether it names that brand (``claims.names_brand``)."""
    if text is None:
        return None
    return {"text": text, "names_brand": {b: names_brand(text, b) is not None for b in brands}}


def prompt_view_v4(pack: dict[str, Any], trend_days: int) -> dict[str, Any]:
    """View 4's input: the window's articles by citation key and the brands to write about.

    - ``window``: the issue's dates and length.
    - ``brands``: a list, one entry per window brand (the trend table's ``brand_items`` keys, which
      the post's brand sections and charts follow), alphabetical ignoring case, with the keys of the articles
      labeled for it and its story groups: the pack's ``story_groups`` restricted to members
      labeled for that brand, kept when two or more remain (a section never cites an article not
      labeled for its brand).
    - ``articles``: each window article as ``key`` (``refs.citation_keys``), title, source, date,
      ``description`` and ``lede`` marked per brand by whether they name it, and per brand and
      category its sentiment and excerpts marked as view 3 marks them. No URL, id or count.

    Left out on purpose: the funnel, ESG shares, tallies, trend rows, gates and positive items. No
    pipeline count appears above the post's methods footer (D062), the brand context is stated by
    the chart caption code writes (D065), and positive items go to the owner's note, which code
    scaffolds. Refused for a pack before schema 1.2, or one whose articles and ``brand_items``
    disagree on the window's brands.
    """
    check_pack(pack)
    version = pack.get("schema_version")
    if version not in VIEW_4_SCHEMA_VERSIONS:
        raise DigestInputError(
            f"view 4 reads pack schema {sorted(VIEW_4_SCHEMA_VERSIONS)}; this pack is {version!r} "
            "(rebuild it with build_digest_pack.py)"
        )
    table = pack.get("trends", {}).get(str(trend_days))
    if not isinstance(table, dict) or not isinstance(table.get("brand_items"), dict):
        raise DigestInputError(f"pack has no {trend_days}-day trend table with brand_items")
    keys = {entry["article_id"]: key for key, entry in citation_keys(pack).items()}
    labeled_for: dict[str, list[str]] = {}
    articles = []
    for article in pack.get("articles", []):
        key = keys[article["id"]]
        brands = sorted(article.get("brands") or {})
        for brand in brands:
            labeled_for.setdefault(brand, []).append(key)
        articles.append({
            "key": key,
            "title": article.get("title"),
            "source": article.get("source"),
            "date": (article.get("published_at") or "")[:10],
            "description": _marked(article.get("description"), brands),
            "lede": _marked(article.get("lede"), brands),
            "brands": {
                brand: {
                    category: {
                        "sentiment": entry["sentiment"],
                        "excerpts": [
                            {"text": text, "names_brand": names_brand(text, brand) is not None}
                            for text in entry.get("excerpts") or []
                        ],
                    }
                    for category, entry in article["brands"][brand].items()
                }
                for brand in brands
            },
        })
    window_brands = alphabetical(table["brand_items"])
    if set(labeled_for) != set(window_brands):
        raise DigestInputError(
            f"the pack's articles name brands {sorted(labeled_for)}, its {trend_days}-day brand_items "
            f"{window_brands}; the pack disagrees with itself"
        )
    groups = [
        [keys[group["anchor_id"]], *(keys[m["id"]] for m in group["members"])]
        for group in (pack.get("story_groups") or {}).get("groups") or []
    ]
    brands = []
    for brand in window_brands:
        mine = set(labeled_for[brand])
        brands.append({
            "brand": brand,
            "articles": labeled_for[brand],
            "story_groups": [
                [k for k in group if k in mine] for group in groups if sum(k in mine for k in group) >= 2
            ],
        })
    window = pack["window"]
    return {
        "window": {"start": window["start"], "end": window["end"], "days": window["days"]},
        "brands": brands,
        "articles": articles,
    }


def check_predecessor(previous: dict[str, Any], current: dict[str, Any]) -> None:
    """Refuse a previous issue's pack that is not a valid predecessor of the current one."""
    check_pack(previous, "previous pack")
    if not previous["window"]["end"] < current["window"]["start"]:
        raise DigestInputError(
            f"previous window ends {previous['window']['end']}, which is not before the current "
            f"window's start {current['window']['start']}"
        )


def _sentiment(counts: dict[str, int]) -> dict[str, int]:
    return {bucket: counts[bucket] for bucket in BUCKETS}


def _required_counts(counts: dict[str, Any]) -> dict[str, int]:
    """A tally row's n and sentiment buckets; a missing one raises KeyError (refused by the caller)."""
    return {bucket: int(counts[bucket]) for bucket in (*BUCKETS, "n")}


def trend_levels(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
    trend_days: int,
    share_min_labeled: int,
) -> dict[str, Any]:
    """The trend window's current levels, for view 2's trends section (D054).

    Computed from the current pack's trend table only; the previous pack is checked as the
    series predecessor and contributes only its window. ``min_n`` is the pack's own.

    - ``brand_category``: (brand, category) rows whose deduplicated brand items reach ``min_n``.
    - ``industry_by_category``: the trend tally's ``categories`` rows reaching ``min_n``. A brand
      item is one (article, brand, category) tuple, so an article naming two brands counts twice.
    - ``industry_esg_share``: judged and labeled articles over the trend window, before dedup.
    - ``brand_esg_share``: brands in the pack's per-brand shares (judged articles >= ``min_n``)
      whose labeled articles reach ``share_min_labeled`` (the version's setting).
    - ``below_gates``: how many brands or (brand, category) rows the brand gates left out (brands
      judged below ``min_n``, brands below ``share_min_labeled``, (brand, category) rows below
      ``min_n``), so the post can say so. Category rows below ``min_n`` are not counted.

    A trend table missing any field these read (a table, a row's n or sentiment bucket, a share
    field, ``below_min_n``, or the window's start, end or days) is refused, never read as empty.
    """
    check_pack(current, "current pack")
    min_n = pack_min_n(current)
    key = str(trend_days)
    if key not in current.get("trends", {}):
        raise DigestInputError(f"current pack has no {trend_days}-day trend table")
    if previous is not None:
        check_predecessor(previous, current)
    trend = current["trends"][key]
    share_fields = ("judged_articles", "labeled_judged_articles", "share")
    try:
        window = {field: trend[field] for field in ("start", "end", "days")}
        categories = {
            category: _required_counts(counts) for category, counts in trend["tallies"]["categories"].items()
        }
        rows = {
            (brand, category): _required_counts(counts)
            for brand, entry in trend["tallies"]["brands"].items()
            for category, counts in entry["categories"].items()
        }
        share = {field: trend["esg_share"][field] for field in share_fields}
        brand_shares = {
            brand: {field: entry[field] for field in share_fields}
            for brand, entry in trend["esg_share_by_brand"].items()
        }
        below = trend["below_min_n"]
    except KeyError as e:
        raise DigestInputError(f"current pack's {trend_days}-day trend table has no {e.args[0]}") from e

    brand_category = [
        {"brand": brand, "category": category, "brand_items_deduplicated": counts["n"],
         "by_sentiment": _sentiment(counts)}
        for (brand, category), counts in sorted(rows.items())
        if counts["n"] >= min_n
    ]
    industry = [
        {"category": category, "brand_items_deduplicated": counts["n"],
         "by_sentiment": _sentiment(counts)}
        for category, counts in sorted(categories.items())
        if counts["n"] >= min_n
    ]
    shown = {
        brand: entry for brand, entry in brand_shares.items()
        if int(entry["labeled_judged_articles"]) >= share_min_labeled
    }
    return {
        "trend_window": window,
        "min_n": min_n,
        "share_min_labeled": share_min_labeled,
        "previous_issue": None if previous is None else {"window": previous["window"]},
        "brand_category": brand_category,
        "industry_by_category": industry,
        "industry_esg_share": {
            "judged_articles": share["judged_articles"],
            "labeled_articles": share["labeled_judged_articles"],
            "share": share["share"],
        },
        "brand_esg_share": [
            {"brand": brand, "judged_articles": entry["judged_articles"],
             "labeled_articles": entry["labeled_judged_articles"], "share": entry["share"]}
            for brand, entry in sorted(shown.items())
        ],
        "below_gates": {
            "brands_judged_below_min_n": len(below),
            "brands_labeled_below_share_min": len(brand_shares) - len(shown),
            "brand_category_rows_below_min_n": sum(1 for c in rows.values() if c["n"] < min_n),
        },
    }


def _category_counts(pack: dict[str, Any], trend_days: int) -> dict[tuple[str, str], dict[str, int]]:
    table = pack["trends"][str(trend_days)]["tallies"].get("brands", {})
    return {
        (brand, category): {bucket: int(counts.get(bucket, 0)) for bucket in (*BUCKETS, "n")}
        for brand, entry in table.items()
        for category, counts in entry.get("categories", {}).items()
    }


def _side(pack: dict[str, Any], trend_days: int) -> dict[str, Any]:
    trend = pack["trends"][str(trend_days)]
    return {
        "content_sha256": pack["content_sha256"],
        "schema_version": pack["schema_version"],
        "window": pack["window"],
        "trend": {"start": trend["start"], "end": trend["end"], "days": trend["days"]},
        "prompt_versions": trend.get("prompt_versions"),
    }


def _versions(side: dict[str, Any]) -> list[str]:
    return sorted((side.get("prompt_versions") or {}).get("versions") or [])


def trend_changes(
    previous: dict[str, Any] | None, current: dict[str, Any], trend_days: int
) -> dict[str, Any]:
    """The changes in the trend table since the previous issue, for the prompt to state.

    n is the per-(brand, category) item count of the trend tally (``n``), and ``min_n`` is the
    packs' own. A row is ``changed`` when both sides reach ``min_n`` and any bucket count
    differs. A row is in ``crossed_min_n`` when one side reaches ``min_n`` and the other does not
    (a missing row counts 0): ``entered`` when only the current side does, ``left`` when only the
    previous side does. Both lists carry both sides' counts and are sorted by brand, category.

    ``labels_may_differ`` is true when the two sides' trend-window ``prompt_versions.versions``
    lists differ, so part of a change may come from relabeling rather than new coverage. It is a
    proxy (#328): the lists also differ when the window slid past an old version's labels, and a
    relabel under the same version leaves them equal. ``spans_promotion`` within one side says
    nothing about the two packs and is not read. False when there is no previous pack.
    """
    check_pack(current, "current pack")
    min_n = pack_min_n(current)
    if str(trend_days) not in current.get("trends", {}):
        raise DigestInputError(f"current pack has no {trend_days}-day trend table")
    result: dict[str, Any] = {
        "trend_days": trend_days,
        "min_n": min_n,
        "current": _side(current, trend_days),
        "previous": None,
        "labels_may_differ": False,
        "changed": [],
        "crossed_min_n": [],
    }
    if previous is None:
        return result

    check_pack(previous, "previous pack")
    if pack_min_n(previous) != min_n:
        raise DigestInputError(
            f"previous pack was built with min_n {pack_min_n(previous)}, current with {min_n}"
        )
    if str(trend_days) not in previous.get("trends", {}):
        raise DigestInputError(f"previous pack has no {trend_days}-day trend table")
    check_predecessor(previous, current)
    result["previous"] = _side(previous, trend_days)
    result["labels_may_differ"] = _versions(result["previous"]) != _versions(result["current"])

    before = _category_counts(previous, trend_days)
    after = _category_counts(current, trend_days)
    empty = {bucket: 0 for bucket in (*BUCKETS, "n")}
    for brand, category in sorted(set(before) | set(after)):
        old = before.get((brand, category), empty)
        new = after.get((brand, category), empty)
        old_in, new_in = old["n"] >= min_n, new["n"] >= min_n
        row = {"brand": brand, "category": category, "previous": old, "current": new}
        if old_in and new_in:
            if any(old[b] != new[b] for b in BUCKETS):
                result["changed"].append(row)
        elif old_in or new_in:
            result["crossed_min_n"].append({**row, "direction": "entered" if new_in else "left"})
    return result
