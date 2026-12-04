"""The mechanical half of a digest draft's claim check: links and quotes against its pack (#313, D056).

A digest quotes stored evidence excerpts. ``check_draft`` checks, for a draft (or a post) and the
pack it was drafted from, that

- every link is a URL the pack holds (a window article or a positive item), and
- every double-quoted span is verbatim in an excerpt of an article the same paragraph links,
  and that excerpt names a brand the paragraph's prose names too.

The second rule is a proxy for "the excerpt is about the brand it is credited to": an excerpt that
says "the sportswear company" does not name it, even when the article means that brand, and
evidence excerpts are checked for provenance, never for category relevance (#119). A quote that
fails it is removed in the working copy; a paraphrase may replace it once the owner has confirmed
the company in the source article, and this module cannot see paraphrases.

``excerpt_context`` gives the owner the evidence for that confirmation: where the excerpt sits in
the article's stored text, the passage around it, and the nearest mention of the brand. It shows;
it does not decide (a brand named nearby can still be another company's story).

Numbers, attributions and qualifiers are not checked here; they take a reader (the skill's
claim-check pass and the owner's ``claims_verified``). Pure: no I/O.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from typing import Any

from src.data_collection.brand_match import brand_mentions, brand_span

# An unmatched quoted span shorter than this many words may be a scare quote or a phrase, not a
# quotation from an excerpt; it is listed for the owner as unchecked, not reported as a finding.
QUOTE_MIN_WORDS = 4

# Quote statuses. Only OK and SHORT are not findings.
OK = "ok"
SHORT = "short_unchecked"
NOT_NAMING = "excerpt_does_not_name_brand"
OTHER_ARTICLE = "not_in_linked_article"
UNMATCHED = "unmatched"
FINDING_STATUSES = (NOT_NAMING, OTHER_ARTICLE, UNMATCHED)

_LINK = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+)\)")
_QUOTE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_ELLIPSIS = re.compile(r"…|\.\.\.")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# The footer scripts/draft_digest.py appends (src.digest.draft.methods_footer): a rule, then
# "*Methods.*". Its links are the live feed and the repository, not article citations.
_FOOTER = re.compile(r"^---[ \t]*\n\s*\*Methods\.\*", re.MULTILINE)
_TRANSLATE = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‐": "-", "‑": "-"})
_EDGE = string.punctuation + string.whitespace + "…"


def normalize(text: str) -> str:
    """Text as quotes are compared: casefolded, one form of quote, apostrophe and dash, single
    spaces, no punctuation at either end."""
    text = text.translate(_TRANSLATE).casefold()
    return " ".join(text.split()).strip(_EDGE)


def names_brand(excerpt: str, brand: str) -> str | None:
    """The span of ``excerpt`` that names ``brand`` (``brand_match`` patterns), or None."""
    return brand_span(excerpt, brand)


@dataclass(frozen=True)
class ExcerptMatch:
    article_id: str
    url: str
    brand: str
    category: str
    sentiment: str
    excerpt: str
    excerpt_names: str | None  # the span naming ``brand`` in the excerpt
    prose_names: str | None  # the span naming ``brand`` in the paragraph

    @property
    def passes(self) -> bool:
        return self.excerpt_names is not None and self.prose_names is not None


@dataclass(frozen=True)
class QuoteResult:
    text: str
    words: int
    paragraph: int  # 1-based index of the paragraph (or list item) the quote sits in
    status: str
    matches: tuple[ExcerptMatch, ...] = ()

    @property
    def is_finding(self) -> bool:
        return self.status in FINDING_STATUSES


@dataclass
class DraftCheck:
    unknown_links: list[str] = field(default_factory=list)
    quotes: list[QuoteResult] = field(default_factory=list)

    @property
    def findings(self) -> list[QuoteResult]:
        return [q for q in self.quotes if q.is_finding]

    @property
    def clean(self) -> bool:
        return not self.unknown_links and not self.findings


def strip_frontmatter_and_footer(text: str) -> str:
    """The body a reader sees: no frontmatter block, no HTML comments, nothing from the methods
    footer on."""
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end >= 0:
            text = text[end + 5 :]
    footer = _FOOTER.search(text)
    if footer:
        text = text[: footer.start()]
    return _COMMENT.sub("", text)


def units(body: str) -> list[str]:
    """Paragraphs, with each list item its own unit: the scope a quote's link is looked up in."""
    out: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        current: list[str] = []
        for line in paragraph.splitlines():
            if _LIST_ITEM.match(line) and current:
                out.append("\n".join(current))
                current = []
            current.append(line)
        if current and "".join(current).strip():
            out.append("\n".join(current))
    return out


def _index(pack: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    articles = {a["url"]: a for a in pack.get("articles", []) if a.get("url")}
    known = set(articles)
    items = (pack.get("positive_items") or {}).get("items") or []
    known.update(item["url"] for item in items if item.get("url"))
    return articles, known


def _matches(
    segments: list[str], article: dict[str, Any], prose: str
) -> list[ExcerptMatch]:
    found = []
    for brand, categories in (article.get("brands") or {}).items():
        for category, entry in categories.items():
            for excerpt in entry.get("excerpts") or []:
                normalized = normalize(excerpt)
                if all(segment in normalized for segment in segments):
                    found.append(
                        ExcerptMatch(
                            article_id=article.get("id", ""),
                            url=article["url"],
                            brand=brand,
                            category=category,
                            sentiment=entry.get("sentiment", ""),
                            excerpt=excerpt,
                            excerpt_names=names_brand(excerpt, brand),
                            prose_names=brand_span(prose, brand),
                        )
                    )
    return found


def check_draft(text: str, pack: dict[str, Any]) -> DraftCheck:
    """Check a draft's (or post's) links and quotes against ``pack``; see the module docstring."""
    articles, known = _index(pack)
    result = DraftCheck()
    for number, unit in enumerate(units(strip_frontmatter_and_footer(text)), start=1):
        urls = _LINK.findall(unit)
        for url in urls:
            if url not in known and url not in result.unknown_links:
                result.unknown_links.append(url)
        prose = _LINK.sub(lambda m: m.group(0)[: m.group(0).index("](") + 1], unit)
        linked = [articles[u] for u in dict.fromkeys(urls) if u in articles]
        for match in _QUOTE.finditer(unit):
            quoted = match.group(1) or match.group(2)
            segments = [s for s in (normalize(p) for p in _ELLIPSIS.split(quoted)) if s]
            words = len(quoted.split())
            if not segments:
                continue
            here = [m for a in linked for m in _matches(segments, a, prose)]
            if here:
                status = OK if any(m.passes for m in here) else NOT_NAMING
                result.quotes.append(QuoteResult(quoted, words, number, status, tuple(here)))
                continue
            elsewhere = [
                m for a in articles.values() if a not in linked for m in _matches(segments, a, prose)
            ]
            if elsewhere:
                status = OTHER_ARTICLE
            elif words < QUOTE_MIN_WORDS:
                status = SHORT
            else:
                status = UNMATCHED
            result.quotes.append(QuoteResult(quoted, words, number, status, tuple(elsewhere)))
    return result


_STATUS_TEXT = {
    NOT_NAMING: "excerpt does not name a brand the paragraph names",
    OTHER_ARTICLE: "matched only in an article the paragraph does not link",
    UNMATCHED: "not verbatim in any excerpt",
}


def render_report(check: DraftCheck) -> str:
    """The report: findings first, then the owner's table of every quote."""
    lines = []
    findings = check.findings
    lines.append(
        f"Findings: {len(check.unknown_links)} unknown link(s), {len(findings)} quote finding(s)"
    )
    for url in check.unknown_links:
        lines.append(f"  LINK not in the pack: {url}")
    for quote in findings:
        lines.append(f"  QUOTE (para {quote.paragraph}) {_STATUS_TEXT[quote.status]}: \"{quote.text}\"")
    lines.append("")
    lines.append("Every quote, for the owner's check against its category and brand:")
    if not check.quotes:
        lines.append("  (no quotes)")
    for i, quote in enumerate(check.quotes, start=1):
        lines.append(f"  [{i}] para {quote.paragraph}, {quote.words} words, {quote.status}: \"{quote.text}\"")
        for m in quote.matches:
            lines.append(
                f"      {m.brand} / {m.category} / {m.sentiment}; excerpt names brand: "
                f"{m.excerpt_names or 'NO'}; paragraph names brand: {m.prose_names or 'NO'}"
            )
            lines.append(f"      excerpt: {m.excerpt}")
            lines.append(f"      article: {m.url}")
    return "\n".join(lines)


# Characters of article text shown before and after an excerpt
CONTEXT_RADIUS = 600
_PARAGRAPH = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class ExcerptContext:
    found: bool  # whether the excerpt was located in the article text
    passage: str  # the text around the excerpt (empty when not found)
    nearest: str | None  # the span naming the brand nearest the excerpt, its own paragraph first
    distance: int | None  # characters between that span and the excerpt (0 = inside it)
    same_paragraph: bool  # whether that span is in the excerpt's paragraph


def _locate(content: str, excerpt: str) -> tuple[int, int] | None:
    start = content.find(excerpt)
    if start >= 0:
        return start, start + len(excerpt)
    # Stored excerpts can differ from the text in quote or dash characters or spacing: match the
    # excerpt's words with any whitespace between them. _TRANSLATE maps one character to one, so
    # offsets in the translated text are offsets in the original.
    words = [re.escape(w) for w in excerpt.translate(_TRANSLATE).split()]
    if not words:
        return None
    match = re.search(r"\s+".join(words), content.translate(_TRANSLATE))
    return (match.start(), match.end()) if match else None


def excerpt_context(
    content: str | None, excerpt: str, brand: str, radius: int = CONTEXT_RADIUS
) -> ExcerptContext:
    """Where ``excerpt`` sits in an article's stored ``content``, and the nearest mention of
    ``brand`` to it, for the owner to judge whether the excerpt is about the brand."""
    located = _locate(content or "", excerpt)
    if located is None:
        return ExcerptContext(False, "", None, None, False)
    start, end = located
    text = content or ""
    passage = text[max(0, start - radius) : end + radius].strip()
    nearest = distance = None
    same = False
    mentions = brand_mentions(text, brand)
    if mentions:
        def gap(span: tuple[int, int]) -> int:
            s, e = span
            return 0 if s < end and e > start else (start - e if e <= start else s - end)

        def in_paragraph(span: tuple[int, int]) -> bool:
            return not _PARAGRAPH.search(text[min(span[0], start) : max(span[1], end)])

        # A mention in the excerpt's own paragraph first, then the closest anywhere
        best = min(mentions, key=lambda span: (not in_paragraph(span), gap(span)))
        nearest, distance, same = text[best[0] : best[1]], gap(best), in_paragraph(best)
    return ExcerptContext(True, passage, nearest, distance, same)


def render_context(quote: QuoteResult, match: ExcerptMatch, context: ExcerptContext | None) -> str:
    """One quote's context block for the report."""
    head = f'  "{quote.text}" ({match.brand} / {match.category}) {match.url}'
    if context is None:
        return head + "\n    article text not available"
    if not context.found:
        return head + "\n    excerpt not found in the stored article text"
    where = (
        f"nearest mention of {match.brand}: {context.nearest!r}, {context.distance} characters away, "
        f"{'same' if context.same_paragraph else 'another'} paragraph"
        if context.nearest is not None
        else f"the stored article text never names {match.brand}"
    )
    passage = "\n".join("    | " + line for line in context.passage.splitlines() if line.strip())
    return f"{head}\n    {where}\n{passage}"
