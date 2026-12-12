"""The working copy of a view-4 digest draft, rendered from the model's reply (#360, D065).

A view-4 raw draft holds the reply JSON byte for byte (``draft.parse_reply`` gives its shape).
``render`` checks it against the pack and writes the post body around it, top to bottom:

- the working headline, as a comment the owner turns into the title (``refs.HEADLINE_PLACEHOLDER``);
- the owner-note scaffold, a comment listing the pack's positive items, each with its citation
  token to paste after the sentence that cites it (fallback items from the trend window included);
- the funnel chart's marker pair, then the "Brands in this issue" row (``refs.NAV``);
- ``## What the news said``, then per window brand, alphabetical: its heading
  (``refs.brand_heading``), its category and sentiment tags (from the window's labels), the
  model's paragraphs with a citation token after each segment that cites, and its chart's marker
  pair;
- the code-written tail (``tail_text``): ``## Sources`` with its block (``refs.REFS``), ``## The
  last <n> weeks`` with the weekly chart's marker pair, and the methods footer
  (``draft.methods_footer``). ``digest_issue.py check`` (``postcheck.layout``) requires a view-4 file's tail to be exactly this,
  block contents aside (#335, D068).

Chart pairs are left empty for ``charts --write``; tokens are numbered and both blocks written by
``refs.fill``, which ``digest_issue.py refs --write`` runs again after edits. Refused: a reply whose
brands are not exactly the window's, a brand twice, a citation key the pack does not hold, and a
string with a line break, markup (an HTML tag or comment, a Liquid tag, a kramdown attribute list or
math: Jekyll would render or run it, and model text can carry what a third-party article planted),
looked for in each segment and in a paragraph's segment texts joined with its tokens left out
(uncited segments are written with nothing between them; a token cannot complete markup, so the
joined check covers every boundary and is stricter than needed at a cited one),
a paragraph with no letter or digit of its own (citations alone) or one that starts, as written into the post, with a Markdown block marker
(heading, blockquote, list item, code fence, thematic break, table row, definition), a segment
with a letter or digit and no citation key (every statement is cited), or a headline
with a dollar sign or a double hyphen (it sits in an HTML comment).
Model text is refused rather than escaped: an escaped entity is itself residue to the claim check.
Pure.
"""

from __future__ import annotations

import re
from typing import Any

from src.digest import refs
from src.digest.charts import (
    BRAND_PREFIX,
    CATEGORY_LABELS,
    CLOSE,
    FUNNEL,
    SENTIMENT_ORDER,
    SENTIMENT_WORDS,
    WEEKLY,
    chart_table,
)
from src.digest.changes import DigestInputError
from src.digest.draft import DigestPrompt, draft_body, methods_footer, parse_reply

# Markup model text may not hold: an HTML tag, comment or declaration (as claims' residue reads
# one), Liquid output or tag, a kramdown attribute list or extension, kramdown math (D058)
_MARKUP = re.compile(r"<[A-Za-z/!?]|\{\{|\{%|\{:|\$\$")
# What a paragraph may not start with: a Markdown block marker (heading, blockquote, list item,
# code fence, thematic break, table row, definition)
_BLOCK_START = re.compile(
    r"^\s*(?:#|>|[-*+](?:\s|$)|\d+[.)](?:\s|$)|`{3,}|~{3,}|([-*_])(?:\s*\1){2,}\s*$|\||:(?:\s|$))"
)


def _chart_pair(chart_id: str) -> str:
    return f"<!-- digest-chart: {chart_id} -->\n{CLOSE}"


def _block_pair(name: str) -> str:
    return f"{refs.open_marker(name)}\n{refs.close_marker(name)}"


def _plain(text: str, what: str) -> str:
    if "\n" in text or "\r" in text:
        raise DigestInputError(f"{what} holds a line break")
    if "<!--" in text or "-->" in text:
        raise DigestInputError(f"{what} holds an HTML comment marker")
    markup = _MARKUP.search(text)
    if markup:
        raise DigestInputError(f"{what} holds markup ({markup.group(0)!r}); the model writes plain text only")
    return text


def check_reply(reply: dict[str, Any], pack: dict[str, Any], trend_days: int) -> None:
    """Refuse a reply the working copy cannot be rendered from (module docstring)."""
    _plain(reply["headline"], "the headline")
    if "$" in reply["headline"]:
        raise DigestInputError("the headline holds a dollar sign")
    if "--" in reply["headline"]:
        raise DigestInputError("the headline holds a double hyphen, which can end its HTML comment")
    names = [b["brand"] for b in reply["brands"]]
    expected = refs.window_brands(pack, trend_days)
    if len(set(names)) != len(names):
        raise DigestInputError(f"the reply lists a brand twice: {names}")
    if set(names) != set(expected):
        raise DigestInputError(f"the reply's brands {refs.alphabetical(names)} are not the window's {expected}")
    keys = refs.citation_keys(pack)
    for brand in reply["brands"]:
        for paragraph in brand["paragraphs"]:
            for segment in paragraph["segments"]:
                _plain(segment["text"], f"{brand['brand']}: a segment")
                unknown = [k for k in segment["cites"] if k not in keys]
                if unknown:
                    raise DigestInputError(f"{brand['brand']}: citation keys {unknown} are not in the pack")
            # Uncited segments are written with nothing between them, so markup split across them
            # ("<" then "img ...") forms only once joined. A citation token (refs.token) starts "<s",
            # ends "p>" and holds none of { % : $ ! or "--", so it cannot complete markup: checking
            # the texts joined with tokens left out covers every boundary (stricter at a cited one)
            _plain("".join(segment["text"] for segment in paragraph["segments"]), f"{brand['brand']}: a paragraph")
            # A paragraph needs visible text of its own (a letter or digit): citation tokens alone,
            # or with only whitespace or invisible characters such as a zero-width space, are not one
            if not any(c.isalnum() for segment in paragraph["segments"] for c in segment["text"]):
                raise DigestInputError(f"{brand['brand']}: a paragraph has no text (citations alone are not a paragraph)")
            # The paragraph as written into the post, so an empty first segment hides nothing
            written = paragraph_text(paragraph)
            if _BLOCK_START.match(written):
                raise DigestInputError(f"{brand['brand']}: a paragraph starts with a Markdown block marker: {written[:40]!r}")
            # A segment with text of its own (a letter or digit) and no key would reach the post with
            # no citation: the claim check never sees whether a segment is cited (a quote is matched
            # against every token in its paragraph). Stricter than the prompt, which asks a citation
            # for every statement of fact (D066 §4; #360 PR2, v0.3.1's 10-22 draft)
            for segment in paragraph["segments"]:
                if not segment["cites"] and any(c.isalnum() for c in segment["text"]):
                    raise DigestInputError(
                        f"{brand['brand']}: a segment cites no article: {segment['text'][:60]!r}"
                    )


def tags(pack: dict[str, Any], brand: str) -> str:
    """The brand's category and sentiment pairs in the window, as one emphasized line."""
    pairs = {
        (category, entry["sentiment"])
        for article in pack.get("articles", [])
        for category, entry in (article.get("brands") or {}).get(brand, {}).items()
    }
    categories = list(CATEGORY_LABELS)
    ordered = sorted(pairs, key=lambda p: (categories.index(p[0]), SENTIMENT_ORDER.index(p[1])))
    return "_" + ", ".join(f"{CATEGORY_LABELS[c]} · {SENTIMENT_WORDS[s]}" for c, s in ordered) + "_"


def paragraph_text(paragraph: dict[str, Any]) -> str:
    """A paragraph's segments, each followed by its citation token when it cites."""
    out = []
    for segment in paragraph["segments"]:
        cites = list(dict.fromkeys(segment["cites"]))
        out.append(segment["text"] + (refs.token(cites) if cites else ""))
    return "".join(out).strip()


def owner_note(pack: dict[str, Any]) -> str:
    """The owner-note scaffold: the pack's positive items, each with its token to paste."""
    positives = pack.get("positive_items") or {}
    items = positives.get("items") or []
    keys = refs.keys_by_article(pack)
    lines = [
        f"{refs.OWNER_NOTE_PLACEHOLDER}: write a short first-person note here, in a measured tone,",
        "then delete this comment (D062). Positive news belongs in the note, cited: paste an item's",
        "token after the sentence that cites it, and run digest_issue.py refs --write.",
    ]
    if not items:
        lines.append("The pack lists no positive items in this window or the trend window.")
    else:
        if positives.get("fallback"):
            lines.append(
                f"None in this window; these are from the {positives.get('fallback_days')}-day trend "
                "window, cited by title only (no source or excerpts):"
            )
        else:
            lines.append("Positive items in this window:")
        for item in items:
            category = CATEGORY_LABELS.get(item.get("category"), item.get("category"))
            title = refs.escape(item.get("title") or item["url"]).replace("--", "&#45;&#45;")
            lines.append(f"- {refs.escape(item['brand'])}, {category}: {title} {refs.token([keys[item['article_id']]])}")
    return "\n".join(lines) + "\n-->"


def tail_text(pack: dict[str, Any], trend_days: int, prompt: DigestPrompt) -> str:
    """The code-written tail of a view-4 file, from ``## Sources`` to the end of the text, with its
    two blocks empty: the Sources pair, the weekly heading, the weekly chart's pair, the methods
    footer (which ends the text with one newline). ``render`` writes it, and ``postcheck`` compares
    a file's tail with it, block interiors left to ``refs.verify`` and the chart check (#335, D068).
    """
    weeks = len(chart_table(pack, trend_days)["weekly"])
    parts = [
        refs.SOURCES_HEADING,
        _block_pair(refs.REFS),
        f"## The last {weeks} week{'s' if weeks != 1 else ''}",
        _chart_pair(WEEKLY),
    ]
    return "\n\n".join(parts) + "\n\n" + methods_footer(pack, prompt, trend_days)


def render(raw: str, pack: dict[str, Any], trend_days: int, prompt: DigestPrompt) -> str:
    """The working copy for a view-4 raw draft (module docstring)."""
    if prompt.view != 4:
        raise DigestInputError(f"digest prompt {prompt.version} is view {prompt.view}; render takes a view-4 draft")
    reply = parse_reply(draft_body(raw))
    check_reply(reply, pack, trend_days)
    frontmatter = raw[: raw.find("\n---\n", 4) + len("\n---\n")]
    by_brand = {b["brand"]: b for b in reply["brands"]}
    parts = [
        f"{refs.HEADLINE_PLACEHOLDER} {reply['headline']} -->",
        owner_note(pack),
        _chart_pair(FUNNEL),
        _block_pair(refs.NAV),
        "## What the news said",
    ]
    for brand in refs.window_brands(pack, trend_days):
        parts.append(refs.brand_heading(brand))
        parts.append(tags(pack, brand))
        parts.extend(paragraph_text(p) for p in by_brand[brand]["paragraphs"])
        parts.append(_chart_pair(BRAND_PREFIX + brand))
    text = frontmatter + "\n" + "\n\n".join(parts) + "\n\n" + tail_text(pack, trend_days, prompt)
    filled, missing = refs.fill(text, pack, trend_days)
    if missing:
        raise DigestInputError(f"render wrote no {missing} block")  # never: the pairs are written above
    return filled
