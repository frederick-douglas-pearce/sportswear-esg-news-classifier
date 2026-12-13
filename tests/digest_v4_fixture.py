"""A schema 1.2 pack and a view-4 reply for the reader-facing format's tests (#360, D065).

Four window articles in pack order (a1..a4): two Adidas articles on one story (a story group), an
Under Armour article that also names another retailer, and one article labeled for Nike (positive)
and Adidas (conflicting). The 91-day ``brand_items`` holds exactly the window's brands, so the pack
agrees with itself; a second story group pairs a3 and a4, which share no brand, so no section sees
it. Titles, descriptions and excerpts each say something different, so a view or a render that
reads the wrong field shows it.
"""

import copy
import json

from src.digest.draft import FRONTMATTER_KEYS, render_frontmatter
from tests.test_digest_changes import rehash
from tests.test_digest_charts import ADIDAS, chart_pack

WINDOW_START, WINDOW_END, DAYS = "2026-11-23", "2026-12-06", 91


def _article(n, brands, title, description=None, lede=None, source="KSL", day="2026-11-24"):
    return {
        "id": f"art-{n}",
        "title": title,
        "source": source,
        "url": f"https://example.com/story-{n}?a=1&b=2",
        "published_at": f"{day}T12:00:00+00:00",
        "description": description,
        "lede": lede,
        "brands": brands,
    }


def _entry(sentiment, *excerpts):
    return {"sentiment": sentiment, "label_rows": 1, "excerpts": list(excerpts)}


ARTICLES = [
    _article(
        1,
        {"Adidas": {"social": _entry("negative", "Jurors found Adidas America responsible for a hostile work environment.",
                                     "The sportswear company denied the claims.")}},
        "Oregon jury rules against sportswear maker",
        description="An Oregon jury found Adidas liable to a former manager.",
        lede="An Oregon jury has ordered Adidas America to pay $1.23 million.\n\nThe trial lasted eight days.",
    ),
    _article(
        2,
        {"Adidas": {"social": _entry("negative", "Adidas said it would review the verdict."),
                    "governance": _entry("negative", "The board was not consulted.")}},
        "Former manager wins verdict",
        description=None,
        lede="The company said it disagreed with the verdict.",
        source="Times of India",
        day="2026-11-25",
    ),
    _article(
        3,
        {"Under Armour": {"digital_transformation": _entry("neutral", "Under Armour and Family Dollar rely on First Insight.")}},
        "Retailers let AI {{ set }} the price",
        description="Gap and Under Armour use AI pricing tools.",
        lede="Shoppers face a new obstacle: software.",
        source="Hoodline <News>",
        day="2026-11-24",
    ),
    _article(
        4,
        {"Adidas": {"environmental": _entry("conflicting", "Recycled polyester made up half of the range.")},
         "Nike": {"social": _entry("positive", "Nike funded 40 community courts.")}},
        "Brands fund courts and recycling",
        description="Nike funded community courts.",
        lede=None,
        source=None,
        day="2026-12-02",
    ),
]

BRAND_ITEMS = {
    "Adidas": ADIDAS,
    "Nike": [{"article_id": "art-4", "date": "2026-12-02", "category": "social", "sentiment": "positive", "in_window": True}],
    "Under Armour": [{"article_id": "art-3", "date": "2026-11-24", "category": "digital_transformation",
                      "sentiment": "neutral", "in_window": True}],
}


def v4_pack(fallback=False, articles=None, brand_items=None, version="1.2"):
    pack = chart_pack(brand_items=copy.deepcopy(brand_items if brand_items is not None else BRAND_ITEMS),
                      start=WINDOW_START, end=WINDOW_END)
    pack["schema_version"] = version
    pack["articles"] = copy.deepcopy(articles if articles is not None else ARTICLES)
    pack["story_groups"] = {
        "threshold": 0.7,
        "groups": [
            {"anchor_id": "art-2", "members": [{"id": "art-1", "similarity": 0.8}]},
            {"anchor_id": "art-3", "members": [{"id": "art-4", "similarity": 0.75}]},
        ],
    }
    if fallback:
        items = [
            {"article_id": "old-1", "brand": "Puma", "category": "environmental", "title": "Puma -- cuts {% waste %}",
             "url": "https://example.com/old-1"},
            {"article_id": "old-1", "brand": "Puma", "category": "social", "title": "Puma -- cuts {% waste %}",
             "url": "https://example.com/old-1"},
        ]
    else:
        items = [{"article_id": "art-4", "brand": "Nike", "category": "social", "title": ARTICLES[3]["title"],
                  "url": ARTICLES[3]["url"]}]
    pack["positive_items"] = {"fallback": fallback, "fallback_days": DAYS if fallback else None, "items": items}
    pack["provenance"]["prompt_versions"] = {"versions": ["v1.14.0"]}
    return rehash(pack)


def segment(text, *cites):
    return {"text": text, "cites": list(cites)}


REPLY = {
    "headline": "A jury verdict and AI pricing lead the fortnight",
    "brands": [
        {"brand": "Adidas", "paragraphs": [
            {"segments": [
                segment("A jury in Oregon ruled against Adidas in a case a former manager brought.", "a2", "a1"),
                segment(' "Jurors found Adidas America responsible for a hostile work environment."', "a1"),
            ]},
            {"segments": [segment("Adidas also appeared in a story about recycled materials.", "a4")]},
        ]},
        {"brand": "Nike", "paragraphs": [{"segments": [segment("Nike funded community courts.", "a4")]}]},
        {"brand": "Under Armour", "paragraphs": [
            {"segments": [segment("Under Armour is among retailers using AI pricing software.", "a3"),
                          segment(" The tool decides markdowns.", "a3")]},
        ]},
    ],
}


def frontmatter(pack, version="v0.3.0", trend_days=DAYS):
    fields = {key: "x" for key in FRONTMATTER_KEYS}
    fields.update({
        "digest_prompt_version": version,
        "digest_model": "claude-sonnet-5-5",
        "digest_pack": "data/digest_packs/drafts/test.json",
        "digest_pack_sha256": pack["content_sha256"],
        "digest_previous_pack": "none",
        "digest_previous_pack_sha256": "none",
        "digest_trend_days": trend_days,
        "digest_min_n": 5,
        "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "stop_reason": "end_turn",
    })
    return fields


def raw_draft(pack, reply=None, **fields):
    return render_frontmatter(frontmatter(pack, **fields)) + json.dumps(reply if reply is not None else REPLY)
