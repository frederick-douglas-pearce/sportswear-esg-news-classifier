"""The mechanical half of a digest draft's claim check: links and quotes against its pack (#313, D056).

A digest quotes stored evidence excerpts. ``check_draft`` checks, for a draft (or a post) and the
pack it was drafted from, that

- every inline link is a URL the pack holds (a window article or a positive item),
- every double-quoted span (straight or curly, across line breaks) is verbatim, word for word and
  in order, in an excerpt of an article the same paragraph links, and that excerpt is stored under
  a brand B that both the excerpt and the paragraph's prose name, and
- nothing quote-like or link-like is left over: a quote mark, URL, link syntax, raw HTML tag or
  HTML entity the extraction did not account for (straight double quotes that do not read as
  alternating opening and closing marks, a curly single quote, a blockquote line, a reference
  link, an autolink, a bare URL, a titled link, a methods footer before the last, or on view 4 any
  methods footer outside the code-written tail) is reported as
  unparsed, for the owner to rule on (D056 amendments 2 and 3). URLs, tags and link syntax are
  looked for everywhere in the paragraph, inside quotes and link text too, and
- no Liquid (``{{``, ``{%``), which Jekyll executes and which fails the site build when malformed,
  and no kramdown syntax that hides or restyles content beyond its own characters (an attribute
  list or extension, ``{:`` or ``{::``, and math, ``$$``) reaches the post. These are looked for on
  every line after the frontmatter, HTML comments and the methods footer included (Liquid runs
  inside a comment), and reported by file line (#337, D058). They are never acceptable in a digest
  body, so they are reported apart from the unparsed text the owner rules on.

A view-4 post cites by token instead (#360, D065): ``<sup class="digest-ref">`` with one anchor per
citation key (``refs.TOKEN``). A token's keys resolve through ``refs.citation_keys``, its articles
count as linked by the token's paragraph, a key the pack does not hold is reported with the unknown
links, and the token and a generated brand heading (exactly ``refs.brand_heading`` of a brand the
pack's articles are labeled for; any other heading is prose) are blanked before quotes are paired
and residue is looked for. On a view-4 file the caller excises the Sources and brand blocks
(``refs.excise``) after ``refs.verify`` has compared them with what code writes; on any other file
it reports their markers and any citation token instead (``refs.markers``); the numbering is
``refs.verify``'s.

On a view-4 file the caller also passes the tag lines code writes and the brand sections
``refs.sections`` read from the same text (``check_draft``'s ``tag_lines`` and ``sections``; one
reader of the sections, #361, D067): each section's tag line equals the pack's, every later
paragraph ends with a citation token, a token cites only articles labeled for the section's brand,
a quote there passes only on an excerpt stored under that brand that names it, and a line indented
as a code block is reported. In a view-4 body, inline links, citation-like text that is not a
token (``[^1]``, ``[3]``, ``[a4]``), backticks and three tildes in a row are reported. On a view-4
file nothing is cut at a methods footer: when the ``## Sources`` line is unique the caller blanks
the code-written tail from it on, which it compares with what code writes and scans for Liquid
and kramdown syntax itself (``postcheck``, #335, D068), and any methods footer left in the text
is reported as unparsed. Coverage reads the text after a
paragraph's last token: a sentence inserted before a later token counts as that token's (a
sentence rule would flag the multi-sentence segments the model cites with one token), so the
owner's read covers it. In every view a quote that holds a quotation of its own (an opening-shape
or doubled single quote, or an inner double-quote-like mark, as an excerpt's own quotation or an
attribution that carries one) is a finding, for the owner to cut down to the speaker's words; a
closing-shape single quote alone is read as an apostrophe. A quote whose inner marks were dropped
is a finding too (#370, D070 section 7): every excerpt it matched, among the matches its status
was decided on, holds one of ``_NESTED``'s marks inside a matched segment, between that segment's
first and last words' cores (text an ellipsis elided is not read), at every placement of the
quote in that excerpt (``drops_marks``), and the quote is not already nested.

In every view, article text copied without quotation marks is a finding (``COPY``, #370, D070): a
run of at least ``COPY_MIN_WORDS`` words of a unit's prose that a source text holds verbatim, the
sources being every window article's title, description, lede and excerpts and each positive
item's title (``copy_sources``). The unit is read as a reader sees it: an inline link's brackets
and target are blanked, so its text joins the words around it. Citation tokens, generated
headings and the quote spans ``_quotes`` returns (curly always, straight only when they pair) are
cut out as boundaries, so no run joins across them; everything else is prose, link text,
single-quoted text and straight-quoted text in a unit whose pairing failed included. A view-4
section's tag line is not read when it equals code's. Runs are found per stretch between cuts and
listed under the sentence holding their first word; runs from several sources that overlap are one
finding. The sentence and run shown leave the blanked link markup out.

Text in straight single quotes, or opened with a curly apostrophe, cannot be told from apostrophes
cheaply and is left to the skill's claim-check reader (D056 amendment 2), and so is a figure in
parentheses ("(5%)" matches "5%"; numbers are the reader's). Other forms Jekyll or kramdown
process are not checked here (D058): single-dollar MathJax math (#344), footnotes and
abbreviation definitions (the link residue's ``]:`` reports them), definition lists, emoji
shortcodes, header IDs (``{#id}``) and the end-of-block marker (``^``) (#346), and typographic
conversions.

The second rule is a proxy for "the excerpt is about the brand it is credited to": an excerpt that
says "the sportswear company" does not name it, even when the article means that brand, and
evidence excerpts are checked for provenance, never for category relevance (#119). A quote that
fails it is removed in the working copy; a paraphrase may replace it once the owner has confirmed
the company in the source article, and this module cannot see paraphrases.

``excerpt_context`` gives the owner the evidence for that confirmation: where the excerpt sits in
the article's stored text, the passage around it, and the nearest mention of the brand. It shows;
it does not decide (a brand named nearby can still be another company's story).

Numbers, attributions without quote marks and qualifiers are not checked here; they take a reader (the skill's
claim-check pass and the owner's ``claims_verified``). Pure: no I/O.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from typing import Any

from src.data_collection.brand_match import brand_mentions, brand_span
from src.digest import refs

# An unmatched quoted span shorter than this many words may be a scare quote or a phrase, not a
# quotation from an excerpt; it is listed for the owner as unchecked, not reported as a finding.
QUOTE_MIN_WORDS = 4

# Quote statuses. Only OK and SHORT are not findings (SHORT is still ruled on by the owner).
OK = "ok"
SHORT = "short_unchecked"
NOT_NAMING = "excerpt_does_not_name_brand"
OTHER_ARTICLE = "not_in_linked_article"
UNMATCHED = "unmatched"
NOT_NAMING_SECTION = "excerpt_does_not_name_section_brand"
FINDING_STATUSES = (NOT_NAMING, NOT_NAMING_SECTION, OTHER_ARTICLE, UNMATCHED)

_LINK = re.compile(r"\[[^\]]*\]\((https?://[^)\s]+)\)")
_CURLY = re.compile(r"“([^“”]*)”")
# URLs, link syntax, raw HTML (Jekyll renders it), HTML entities (one may render as a quote mark;
# fails closed, so even &amp; is reported) and blockquote lines, also inside a list item. Scanned
# on the paragraph with only inline-link targets blanked, so nothing hides inside a quote or link
# text.
_LINK_RESIDUE = re.compile(
    r"https?://|www\.|\]\(|\]:|\]\[|<[A-Za-z/!?]|&(?:#\d+|#x[0-9a-f]+|[a-z]+);"
    r"|^\s*(?:(?:[-*+]|\d+[.)])\s+)*>",
    re.MULTILINE | re.IGNORECASE,
)
# Quote marks other than an apostrophe. Scanned with the extracted quotes masked out.
_QUOTE_RESIDUE = re.compile(r'["“”‘«»„‟＂″]')
# What may sit around a straight double quote (D056 amendment 3): an opening mark follows the
# start, whitespace, a bracket, a dash or an emphasis marker and is followed by a non-space; a
# closing mark follows a non-space and is followed by the end, whitespace, one of . , ; : ! ?, a
# dash, an ellipsis, a closing bracket or an emphasis marker.
_OPEN_BEFORE = "([—–*_"
_CLOSE_AFTER = ".,;:!?)]*_—–…"
_ELLIPSIS = re.compile(r"…|\.\.\.")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_NEWLINE = re.compile(r"\r\n?")
# The footer code writes (src.digest.draft.methods_footer): a rule, then "*Methods.*", or
# "_Methods._" as Prettier rewrites it and view 4 writes it. Its links (the live feed, the
# repository and the collection document) are not article citations.
_FOOTER = re.compile(r"^---[ \t]*\n\s*(?:\*Methods\.\*|_Methods\._)", re.MULTILINE)
UNPARSED = "unparsed"
# A quotation inside a quote (#361, D067): a left single quote, two single quotes in a row (which
# render as one quotation mark), a straight or right single quote in opening position (the quote's
# start, or after whitespace or an opening bracket or dash, followed by a letter), or any
# double-quote-like mark. A closing-shape single quote alone is not one: it is
# as often a plural possessive ("workers' rights").
_NESTED = re.compile(r"‘|['’]{2}|(?:^|(?<=[\s(\[—–-]))['’](?=[^\W\d_])|[\"“”«»„‟＂]")
# Citation-like text that is not a citation token, in view-4 prose (#361): a kramdown footnote
# reference, a bracketed number or list of numbers (spaces and fullwidth brackets included), and a
# bracketed citation key. "(3)", "³" and "^3" are left to the reader: news text uses them for units
# and figures.
_FAKE_CITATION = re.compile(
    r"\[\^[^\]]*\]|[\[［]\s*\d+(?:\s*[,–-]\s*\d+)*\s*[\]］]|\[\s*[ap][1-9][0-9]*\s*\]"
)
# A code span or an indented code block, in which kramdown shows a citation token as text, and
# three tildes in a row: a fence at any indent or after any container marker, read anywhere, as a
# backtick is (a backtick fence is reported with the backtick; one or two tildes are not a fence)
_INDENTED = re.compile(r"^(?: {4}|\t)")
_TILDE_FENCE = re.compile(r"~{3}")
# What Jekyll processes before or while rendering a post body (#337, D058): Liquid output and tags,
# kramdown extensions and attribute lists, kramdown math. Liquid starts only at "{{" or "{%"; the
# whitespace-control forms ("{{-", "{%-") share the prefix.
_JEKYLL_SYNTAX = re.compile(r"\{\{|\{%|\{::?|\$\$")
_JEKYLL_CONSTRUCTS = {
    "{{": "Liquid output",
    "{%": "Liquid tag",
    "{::": "kramdown extension",
    "{:": "kramdown attribute list",
    "$$": "kramdown math",
}
_TRANSLATE = str.maketrans(
    {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‐": "-", "‑": "-", "−": "-"}
)
# Edge characters stripped before comparing: not $ % #, which carry a figure's meaning.
_EDGE = "".join(c for c in string.punctuation if c not in "$%#") + string.whitespace + "…"


# Where a figure starts: an optional sign, an optional currency symbol, an optional decimal point,
# a digit. Edge stripping stops there, so "-3%", "-$5" and ".5%" keep what makes them figures.
_FIGURE_START = re.compile(r"[-+]?[$€£¥]?\.?\d")


def _strip_edges(text: str) -> str:
    """``text`` without edge punctuation, keeping what starts a figure: a sign, a currency symbol,
    a leading decimal point ("-3%" is not "3%", "-$5 million" is not "$5 million", ".5%" is not
    "5%")."""
    text = text.rstrip(_EDGE)
    start = 0
    while start < len(text) and text[start] in _EDGE:
        if _FIGURE_START.match(text, start):
            break
        start += 1
    return text[start:]


def normalize(text: str) -> str:
    """Text as quotes are compared: casefolded, one form of quote, apostrophe and dash, single
    spaces, no punctuation at either end."""
    text = text.translate(_TRANSLATE).casefold()
    return _strip_edges(" ".join(text.split()))


_WORD = re.compile(r"\S+")


def token_spans(text: str) -> list[tuple[str, int, int]]:
    """Each word of ``tokens(text)`` with its core span in ``text``: the characters left once edge
    punctuation is stripped, so ``text[start:end]`` is the word as written. A word is a run of
    non-whitespace, translated (``_TRANSLATE``, one character to one) and casefolded, without edge
    punctuation (``_strip_edges``; ``$``, ``%`` and ``#`` and what starts a figure kept). Edge
    characters are never letters, so casefolding cannot move them: the counts stripped from the
    casefolded word are counts in the original (#370, D070)."""
    out = []
    for match in _WORD.finditer(text):
        word = match.group(0).translate(_TRANSLATE).casefold()
        right = word.rstrip(_EDGE)
        core = _strip_edges(right)
        if core:
            left = len(right) - len(core)
            out.append((core, match.start() + left, match.end() - (len(word) - len(right))))
    return out


def tokens(text: str) -> list[str]:
    """Words as quotes are compared: ``normalize``d, split on whitespace, each word without edge
    punctuation (``$``, ``%`` and ``#`` kept). A quote matches whole words, so "000 job cuts" does
    not match "12,000 job cuts" and "$5 billion" does not match "$2.5 billion". Defined through
    ``token_spans``, so the quote check and the copy check share one word rule (#370, D070)."""
    return [word for word, _start, _end in token_spans(text)]


def _find_run(haystack: list[str], needle: list[str], start: int) -> int:
    """Index of the first run of ``needle`` in ``haystack`` at or after ``start``, else -1."""
    n = len(needle)
    for i in range(start, len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return i
    return -1


def segment_positions(segments: list[list[str]], words: list[str]) -> list[tuple[int, int]] | None:
    """Where each segment's words first occur in ``words`` (an excerpt's ``tokens``), in order and
    not overlapping, as (first index, index after the last); None when one does not."""
    at, found = 0, []
    for segment in segments:
        i = _find_run(words, segment, at)
        if i < 0:
            return None
        found.append((i, i + len(segment)))
        at = i + len(segment)
    return found


def segments_match(segments: list[list[str]], excerpt: str) -> bool:
    """Whether every segment's words occur in ``excerpt`` as whole words, in order, not overlapping."""
    return segment_positions(segments, tokens(excerpt)) is not None


def drops_marks(segments: list[list[str]], excerpt: str) -> bool:
    """Whether the excerpt passage the quote matched holds a quotation mark the quote left out
    (#370, D070 section 7): the segments match ``excerpt`` (``segments_match``), and at **every**
    in-order, non-overlapping placement of them some segment's passage, from its first word's core
    to its last word's core (edge punctuation outside those two cores excluded, text an ellipsis
    elided not read), holds one of ``_NESTED``'s marks. An excerpt that also holds the passage
    without a mark, at any placement, clears the quote, as another matching excerpt would."""
    spans = token_spans(excerpt)
    words = [word for word, _s, _e in spans]
    if segment_positions(segments, words) is None:
        return False

    memo: dict[tuple[int, int], bool] = {}

    def clean_from(k: int, at: int) -> bool:
        # Whether segments[k:] can be placed at or after word ``at`` with every passage mark-free.
        # Each (k, at) is answered once: without the memo the search is exponential in the number
        # of segments on a repetitive excerpt
        if k == len(segments):
            return True
        if (k, at) not in memo:
            found = False
            i = _find_run(words, segments[k], at)
            while i >= 0 and not found:
                j = i + len(segments[k])
                found = not _NESTED.search(excerpt[spans[i][1] : spans[j - 1][2]]) and clean_from(k + 1, j)
                i = _find_run(words, segments[k], i + 1)
            memo[(k, at)] = found
        return memo[(k, at)]

    return not clean_from(0, 0)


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
    inner_marks: bool = False  # the matched excerpt passage holds a quotation mark (drops_marks)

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
    section: str | None = None  # the brand section the quote sits in (view 4), else None
    nested: bool = False  # the quote holds a quotation of its own (_NESTED)
    # Every matching excerpt's passage holds a quotation mark the quote left out (#370, D070 s.7)
    dropped_marks: bool = False

    @property
    def is_finding(self) -> bool:
        return self.status in FINDING_STATUSES or self.nested or self.dropped_marks


@dataclass(frozen=True)
class CopySource:
    article_id: str
    url: str
    key: str | None  # the article's citation key (refs.citation_keys)
    field: str  # title, description, lede or excerpt


@dataclass(frozen=True)
class CopiedRun:
    """An unquoted run of prose words found verbatim in a source text (#370, D070)."""

    paragraph: int  # 1-based unit index, as QuoteResult's
    section: str | None  # the brand section (view 4), else None
    sentence: str  # the sentence holding the run's first word, without citation tokens
    words: int  # the run's length in prose words
    text: str  # the run as written in the prose
    sources: tuple[tuple[CopySource, int], ...]  # each source and the words of the run it holds


@dataclass(frozen=True)
class Unparsed:
    paragraph: int  # 1-based unit index; 0 for text outside any unit (an early methods footer)
    text: str  # the line the leftover sits on
    reason: str


@dataclass(frozen=True)
class JekyllSyntax:
    line: int  # 1-based line in the file
    text: str  # the line, stripped
    token: str  # what matched: {{, {%, {::, {: or $$
    construct: str


@dataclass
class DraftCheck:
    unknown_links: list[str] = field(default_factory=list)
    quotes: list[QuoteResult] = field(default_factory=list)
    unparsed: list[Unparsed] = field(default_factory=list)
    jekyll_syntax: list[JekyllSyntax] = field(default_factory=list)
    # View 4 only (#361, D067): brand-section findings, each "para <n>: <what>" or a structure line
    sections: list[str] = field(default_factory=list)
    # Article text copied without quotation marks (#370, D070), in every view
    copies: list[CopiedRun] = field(default_factory=list)

    @property
    def findings(self) -> list[QuoteResult]:
        return [q for q in self.quotes if q.is_finding]

    @property
    def clean(self) -> bool:
        return (
            not self.unknown_links and not self.findings and not self.unparsed and not self.jekyll_syntax
            and not self.sections and not self.copies
        )


def _body(text: str) -> tuple[int, str]:
    """Everything after the frontmatter block, line endings as ``\\n``, and the 1-based file line
    it starts on. A frontmatter block opens with ``---\\n`` at the start of the text and closes at the
    next ``\\n---\\n``, which may follow it directly (an empty block); a closing ``---`` with
    trailing spaces or at the end of the text without a newline is not recognized, and the whole
    text is then body."""
    text = _NEWLINE.sub("\n", text)
    if text.startswith("---\n"):
        end = text.find("\n---\n", 3)
        if end >= 0:
            return text[: end + 5].count("\n") + 1, text[end + 5 :]
    return 1, text


def _reader_body(text: str, cut_footer: bool = True) -> tuple[int, str]:
    """``strip_frontmatter_and_footer``'s body and the 1-based file line its first line is. With
    ``cut_footer`` false (a view-4 file, whose tail the caller has blanked) nothing is cut."""
    start, text = _body(text)
    footers = list(_FOOTER.finditer(text)) if cut_footer else []
    if footers:
        text = text[: footers[-1].start()]
    # A comment becomes the line breaks it held, so every later line keeps its file line (#361)
    return start, _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def strip_frontmatter_and_footer(text: str) -> str:
    """The body a reader sees: line endings as ``\\n`` (a lone carriage return too), no
    frontmatter block, each HTML comment replaced by the line breaks it held (so lines keep their
    place), nothing from the **last** methods footer on. An earlier footer stays in the body,
    where the residue check reports it."""
    return _reader_body(text)[1]


def units_at(body: str) -> list[tuple[int, str]]:
    """``units`` with each unit's first line, 0-based in ``body``. Lines split on ``\\n`` alone
    (as kramdown splits them, not ``str.splitlines``), and a line is blank by kramdown's rule
    (``refs.blank``)."""
    out: list[tuple[int, str]] = []
    current: list[str] = []
    first = 0
    for i, line in enumerate(body.split("\n")):
        if refs.blank(line) or (current and _LIST_ITEM.match(line)):
            if current:
                out.append((first, "\n".join(current)))
            current = []
            if refs.blank(line):
                continue
        if not current:
            first = i
        current.append(line)
    if current:
        out.append((first, "\n".join(current)))
    return out


def units(body: str) -> list[str]:
    """Paragraphs, with each list item its own unit: the scope a quote's link is looked up in."""
    return [unit for _first, unit in units_at(body)]


def _index(pack: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    articles = {a["url"]: a for a in pack.get("articles", []) if a.get("url")}
    known = set(articles)
    items = (pack.get("positive_items") or {}).get("items") or []
    known.update(item["url"] for item in items if item.get("url"))
    return articles, known


def _matches(
    segments: list[list[str]], article: dict[str, Any], prose: str
) -> list[ExcerptMatch]:
    found = []
    for brand, categories in (article.get("brands") or {}).items():
        for category, entry in categories.items():
            for excerpt in entry.get("excerpts") or []:
                if segments_match(segments, excerpt):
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
                            inner_marks=drops_marks(segments, excerpt),
                        )
                    )
    return found


# ---------------------------------------------------------------- unquoted copies (#370, D070)

# The shortest run of prose words, outside quotation marks, reported as copied from a source text.
# The owner's threshold (D070 section 1): runs of 6-7 words in the drafts were names of events and
# awards, 8 or more copied phrasing. Raising it is safe for published posts; lowering it is not.
COPY_MIN_WORDS = 8

# Where a sentence ends: closing punctuation, any closing quote or bracket, any citation tokens
# (a view-4 sentence ends ".<sup ...>...</sup> "), then whitespace or the end of the unit
_SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*(?:" + refs.TOKEN.pattern + r")*(?:\s+|$)")


@dataclass(frozen=True)
class CopyIndex:
    sources: tuple[tuple[CopySource, tuple[str, ...]], ...]  # each source and its tokens
    grams: dict[tuple[str, ...], list[tuple[int, int]]]  # an n-gram to (source, word) positions
    n: int


def copy_sources(pack: dict[str, Any], n: int = COPY_MIN_WORDS) -> CopyIndex:
    """The texts a digest may not copy without quotation marks (D070 section 2), indexed by their
    ``n``-word runs: every window article's title, description, lede and every excerpt under every
    brand, and each positive item's title (a positive item that is a window article is not read
    twice). A text repeated within one article and field is read once."""
    keys = refs.keys_by_article(pack)
    texts: list[tuple[CopySource, str]] = []
    seen_ids: set[Any] = set()
    for article in pack.get("articles") or []:
        seen_ids.add(article.get("id"))
        ident, url = article.get("id", ""), article.get("url", "")
        texts += [
            (CopySource(ident, url, keys.get(ident), f), article[f])
            for f in ("title", "description", "lede")
            if article.get(f)
        ]
        texts += [
            (CopySource(ident, url, keys.get(ident), "excerpt"), excerpt)
            for categories in (article.get("brands") or {}).values()
            for entry in categories.values()
            for excerpt in entry.get("excerpts") or []
        ]
    for item in (pack.get("positive_items") or {}).get("items") or []:
        if item.get("article_id") in seen_ids or not item.get("title"):
            continue
        seen_ids.add(item.get("article_id"))
        source = CopySource(item.get("article_id", ""), item["url"], keys.get(item.get("article_id")), "title")
        texts.append((source, item["title"]))
    sources: list[tuple[CopySource, tuple[str, ...]]] = []
    grams: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for source, text in dict.fromkeys(texts):
        words = tuple(tokens(text))
        index = len(sources)
        sources.append((source, words))
        for i in range(len(words) - n + 1):
            grams.setdefault(words[i : i + n], []).append((index, i))
    return CopyIndex(tuple(sources), grams, n)


def _pieces(unit: str, cuts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The stretches of ``unit`` between the cut spans: a run never joins across a cut."""
    out, at = [], 0
    for start, end in sorted(cuts):
        if start > at:
            out.append((at, start))
        at = max(at, end)
    if at < len(unit):
        out.append((at, len(unit)))
    return out


def _shown(unit: str, start: int, end: int, hidden: list[tuple[int, int]]) -> str:
    """``unit[start:end]`` as a finding shows it, single spaces: each stretch of ``hidden``
    characters (blanked link markup) is left out, so "[text](url)," reads "text,", except that it
    becomes one space where the characters either side of it are both letters or digits, so two
    links that touch ("[a new](u)[recycling](u)") read as the separate words detection saw."""
    text = unit[start:end]
    keep = [True] * len(text)
    for a, b in hidden:
        for i in range(max(a, start), min(b, end)):
            keep[i - start] = False
    out, i = [], 0
    while i < len(text):
        if keep[i]:
            out.append(text[i])
            i += 1
            continue
        j = i
        while j < len(text) and not keep[j]:
            j += 1
        if i > 0 and j < len(text) and text[i - 1].isalnum() and text[j].isalnum():
            out.append(" ")
        i = j
    return " ".join("".join(out).split())


def _sentences(unit: str, hidden: list[tuple[int, int]] = ()) -> list[tuple[int, str]]:
    """Each sentence of ``unit`` as (start offset, text shown: no citation tokens or ``hidden``
    spans, single spaces). A location aid only (D070 section 5): an abbreviation's period ("U.S. ",
    "Inc. ") also ends a listed sentence. Detection does not read sentences."""
    starts = [0] + [m.end() for m in _SENTENCE_END.finditer(unit) if m.end() < len(unit)]
    bounds = list(zip(starts, starts[1:] + [len(unit)]))
    return [(a, " ".join(refs.TOKEN.sub("", _shown(unit, a, b, list(hidden))).split())) for a, b in bounds]


def _copied_runs(
    unit: str,
    cuts: list[tuple[int, int]],
    index: CopyIndex,
    paragraph: int,
    section: str | None,
    hidden: list[tuple[int, int]] = (),
) -> list[CopiedRun]:
    """The runs of at least ``index.n`` words of ``unit``, outside ``cuts``, that a source holds
    verbatim (D070 sections 4 and 5): each found in its piece, extended to the longest run in that
    source, runs that overlap in the prose merged into one with each source and its length, and
    listed under the sentence holding the run's first word (``_sentences``: where to look, not
    part of what is found)."""
    found: list[tuple[int, int, int, int]] = []  # (prose start word, end word, source, length)
    words: list[tuple[str, int, int]] = []
    for a, b in _pieces(unit, cuts):
        piece = [(w, a + s, a + e) for w, s, e in token_spans(unit[a:b])]
        base = len(words)
        words += piece
        plain = [w for w, _s, _e in piece]
        for i in range(len(plain) - index.n + 1):
            for source, j in index.grams.get(tuple(plain[i : i + index.n]), ()):
                if i and j and plain[i - 1] == index.sources[source][1][j - 1]:
                    continue  # not the start of the run; found from an earlier word
                text = index.sources[source][1]
                k = index.n
                while i + k < len(plain) and j + k < len(text) and plain[i + k] == text[j + k]:
                    k += 1
                found.append((base + i, base + i + k, source, k))
    if not found:
        return []
    groups: list[list[tuple[int, int, int, int]]] = []
    for hit in sorted(found):
        if groups and hit[0] < max(h[1] for h in groups[-1]):
            groups[-1].append(hit)
        else:
            groups.append([hit])
    sentences = _sentences(unit, hidden)
    runs = []
    for group in groups:
        first, last = min(h[0] for h in group), max(h[1] for h in group)
        start, end = words[first][1], words[last - 1][2]
        lengths: dict[int, int] = {}
        for _a, _b, source, k in group:
            lengths[source] = max(lengths.get(source, 0), k)
        sentence = next(text for at, text in reversed(sentences) if at <= start)
        runs.append(
            CopiedRun(
                paragraph,
                section,
                sentence,
                last - first,
                _shown(unit, start, end, list(hidden)),
                tuple((index.sources[s][0], k) for s, k in sorted(lengths.items())),
            )
        )
    return runs


def _straight_kind(unit: str, i: int) -> str | None:
    """Whether the straight double quote at ``i`` reads as opening, closing, or neither/both (None)."""
    before = unit[i - 1] if i > 0 else None
    after = unit[i + 1] if i + 1 < len(unit) else None
    opening = (before is None or before.isspace() or before in _OPEN_BEFORE) and (
        after is not None and not after.isspace()
    )
    closing = (before is not None and not before.isspace()) and (
        after is None or after.isspace() or after in _CLOSE_AFTER
    )
    if opening == closing:
        return None
    return "open" if opening else "close"


def _quotes(unit: str) -> tuple[list[tuple[int, int, str]], list[str]]:
    """The double-quoted spans of a unit as (start, end including marks, inner text), and the
    reasons any quote mark could not be paired. Straight quotes pair by how each mark reads
    (``_straight_kind``), across line breaks, and must alternate opening and closing; curly quotes
    pair as written."""
    spans: list[tuple[int, int, str]] = []
    problems: list[str] = []
    straight = [i for i, ch in enumerate(unit) if ch == '"']
    kinds = [_straight_kind(unit, i) for i in straight]
    if None in kinds:
        problems.append("a straight double quote that reads as neither opening nor closing (or both)")
    elif kinds != ["open", "close"] * (len(kinds) // 2) or len(kinds) % 2:
        problems.append("straight double quotes that do not alternate opening and closing")
    else:
        spans += [(a, b + 1, unit[a + 1 : b]) for a, b in zip(straight[::2], straight[1::2])]
    spans += [(m.start(), m.end(), m.group(1)) for m in _CURLY.finditer(unit)]
    return sorted(spans), problems


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for i in range(start, end):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def _residue(number: int, unit: str, scanned: str, pattern: re.Pattern) -> list[Unparsed]:
    out = []
    for line, scanned_line in zip(unit.split("\n"), scanned.split("\n")):
        hit = pattern.search(scanned_line)
        if hit:
            out.append(
                Unparsed(number, line.strip(), f"left over after extraction: {hit.group(0).strip() or '>'}")
            )
    return out


def jekyll_syntax(text: str) -> list[JekyllSyntax]:
    """Every Liquid tag, kramdown attribute list or extension, and kramdown math delimiter after the
    frontmatter, HTML comments and the methods footer included, one per occurrence. Pure and
    independent of the pack, so it can be called alone."""
    start, body = _body(text)
    found = []
    for offset, line in enumerate(body.split("\n")):
        for match in _JEKYLL_SYNTAX.finditer(line):
            token = match.group(0)
            found.append(JekyllSyntax(start + offset, line.strip(), token, _JEKYLL_CONSTRUCTS[token]))
    return found


def check_draft(
    text: str,
    pack: dict[str, Any],
    tag_lines: dict[str, str] | None = None,
    sections: list[refs.Section] | None = None,
) -> DraftCheck:
    """Check a draft's (or post's) links and quotes against ``pack``; see the module docstring.

    ``tag_lines`` (brand to the tag line code writes under its heading) and ``sections`` (the
    brand sections ``refs.sections`` read from the same text, by file line) switch on the view-4
    rules together (#361, D067); the caller builds both, so this module imports no renderer and
    reads sections from one parser. A unit belongs to the section holding the file line of its
    first line that is not a generated brand heading or a bounding heading; a heading
    ``refs.sections`` does not recognize is prose. In brand B's section:

    - the first unit must equal ``tag_lines[B]``;
    - every later unit must end with a citation token (text with a letter or digit after the
      last token, or no token at all, is reported): the post-side reading of ``render``'s
      refusal of an uncited segment (D066 section 4). A sentence placed before a later token
      counts as that token's;
    - a token citing a key whose article is not labeled for B, or a positive-item key, is
      reported;
    - a quote passes only on an excerpt stored under B that names B (the section stands in for
      "the paragraph names");
    - a line indented as a code block is reported.

    In a view-4 file's body an inline Markdown link (the Sources list holds the only article
    links, D065 section 5), citation-like text that is not a token (``[^1]``, ``[3]``, ``[a4]``),
    a backtick and three tildes in a row (a fence at any indent or after any container marker;
    code shows a token as text) are reported. A view-4 body is not cut at a methods footer: the
    caller blanks the code-written tail when it can find it (``postcheck``), and any methods footer
    left in the text is unparsed. Outside the brand sections (the owner's note) the other rules hold."""
    if (tag_lines is None) != (sections is None):
        raise ValueError("check_draft takes tag_lines and sections together (view 4) or neither")
    articles, known = _index(pack)
    keys = refs.citation_keys(pack)
    headings = refs.brand_headings(pack)
    structural = {refs.brand_heading(b) for b in refs.article_brands(pack)} | {
        refs.NEWS_HEADING, refs.SOURCES_HEADING
    }
    view4 = tag_lines is not None
    copy_index = copy_sources(pack)
    result = DraftCheck(jekyll_syntax=jekyll_syntax(text))
    # Only the last footer is code's; an earlier one is the model imitating it. On view 4 the
    # caller blanks code's tail, footer included, so nothing is cut and every footer left is one
    # code did not write there: cutting at it would leave the brand sections unread (D068)
    start, body = _reader_body(text, cut_footer=not view4)
    imitation = "a methods footer outside the code-written tail" if view4 else "a methods footer before the last one"
    result.unparsed += [Unparsed(0, "---  *Methods.*", imitation) for _ in _FOOTER.finditer(body)]
    tagged: set[str] = set()
    for number, (first, unit) in enumerate(units_at(body), start=1):
        section = None
        tag_line = False  # the unit is the tag line code writes (not read for copies)
        if view4:
            lines = unit.split("\n")
            own_at = [i for i, line in enumerate(lines) if line not in structural]
            own = "\n".join(lines[i] for i in own_at)
            if own_at:
                section = refs.section_at(sections, start + first + own_at[0])
            if "`" in own:
                result.sections.append(f"para {number}: a backtick (a code span shows a citation as text)")
            if _TILDE_FENCE.search(own):
                result.sections.append(f"para {number}: a code fence (a code block shows a citation as text)")
            if section is not None and own.strip():
                if any(_INDENTED.match(line) for line in own.split("\n")):
                    result.sections.append(f"para {number}: an indented line in the {section} section (a code block)")
                if section not in tagged:
                    tagged.add(section)
                    tag_line = own.strip() == tag_lines.get(section)
                    if not tag_line:
                        result.sections.append(f"para {number}: the {section} tag line differs from the pack's labels")
                else:
                    tokens_here = list(refs.TOKEN.finditer(own))
                    tail = own[tokens_here[-1].end():] if tokens_here else own
                    if any(c.isalnum() for c in tail):
                        result.sections.append(
                            f"para {number}: text in the {section} section cites no article: {tail.strip()[:60]!r}"
                        )
        links = list(_LINK.finditer(unit))
        urls = [m.group(1) for m in links]
        for url in urls:
            if url not in known and url not in result.unknown_links:
                result.unknown_links.append(url)
        if view4 and links:
            result.sections += [
                f"para {number}: an inline link in prose (the Sources list holds the only article links): {m.group(0)[:80]}"
                for m in links
            ]
        cite_tokens = list(refs.TOKEN.finditer(unit))
        cited = [k for m in cite_tokens for k in refs.token_keys(m)]
        for key in cited:
            if key not in keys and f"citation {key}" not in result.unknown_links:
                result.unknown_links.append(f"citation {key}")
        if view4 and section is not None:
            for key in dict.fromkeys(cited):
                article = articles.get(keys[key]["url"]) if key in keys else None
                if key in keys and (article is None or section not in (article.get("brands") or {})):
                    result.sections.append(
                        f"para {number}: the {section} section cites {key}, an article not labeled for {section}"
                    )
        urls += [keys[k]["url"] for k in cited if k in keys]
        # Link targets, citation tokens and generated headings are masked before quotes are paired,
        # so a quote mark in a URL or an attribute pairs nothing
        url_spans = [(m.start(1) - 1, m.end()) for m in links]
        url_spans += [(m.start(), m.end()) for m in cite_tokens]
        url_spans += [(m.start(), m.end()) for m in headings.finditer(unit)]
        without_urls = _mask(unit, url_spans)
        if view4:
            result.sections += [
                f"para {number}: citation-like text that is not a citation token: {m.group(0)}"
                for m in _FAKE_CITATION.finditer(without_urls)
            ]
        prose = without_urls
        linked = [articles[u] for u in dict.fromkeys(urls) if u in articles]
        spans, problems = _quotes(without_urls)
        result.unparsed += [Unparsed(number, unit.strip().splitlines()[0], p) for p in problems]
        for _start, _end, quoted in spans:
            segments = [s for s in (tokens(p) for p in _ELLIPSIS.split(quoted)) if s]
            words = len(quoted.split())
            if not segments:
                continue
            nested = bool(_NESTED.search(quoted))
            here = [m for a in linked for m in _matches(segments, a, prose)]
            # The quote dropped its excerpt's quotation marks only if every excerpt it matched, in
            # the set its status is decided on, holds one, and it is not already reported as nested
            if here:
                if section is not None:
                    passes = any(m.brand == section and m.excerpt_names is not None for m in here)
                    status = OK if passes else NOT_NAMING_SECTION
                else:
                    status = OK if any(m.passes for m in here) else NOT_NAMING
                dropped = not nested and all(m.inner_marks for m in here)
                result.quotes.append(
                    QuoteResult(quoted, words, number, status, tuple(here), section, nested, dropped)
                )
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
            dropped = bool(elsewhere) and not nested and all(m.inner_marks for m in elsewhere)
            result.quotes.append(
                QuoteResult(quoted, words, number, status, tuple(elsewhere), section, nested, dropped)
            )
        # Article text copied without quotation marks (#370, D070): the unit as a reader sees it,
        # each inline link's brackets and target blanked so its text joins the words around it
        # (D070 section 4, amended), with citation tokens, generated headings and the quote spans
        # _quotes returned cut out as boundaries; a view-4 tag line equal to code's is not prose
        if not tag_line:
            markup = [(m.start(), m.start() + 1) for m in links] + [(m.start(1) - 2, m.end()) for m in links]
            cuts = [(m.start(), m.end()) for m in cite_tokens]
            cuts += [(m.start(), m.end()) for m in headings.finditer(unit)]
            cuts += [(s, e) for s, e, _ in spans]
            result.copies += _copied_runs(_mask(unit, markup), cuts, copy_index, number, section, markup)
        # Link-like residue on the paragraph with only verified-form link targets blanked, so a
        # URL, tag or entity inside a quote or link text is still seen; always run.
        result.unparsed += _residue(number, unit, without_urls, _LINK_RESIDUE)
        # Quote marks left once the extracted quotes are masked; skipped when pairing already failed
        if not problems:
            masked = _mask(without_urls, [(s, e) for s, e, _ in spans])
            result.unparsed += _residue(number, unit, masked, _QUOTE_RESIDUE)
    return result


_STATUS_TEXT = {
    NOT_NAMING: "no matching excerpt names, under its stored brand, a brand the paragraph also names",
    NOT_NAMING_SECTION: "no matching excerpt stored under the section's brand names it",
    OTHER_ARTICLE: "matched only in an article the paragraph does not link",
    UNMATCHED: "not verbatim in any excerpt",
}


DROPPED_MARKS_TEXT = "drops quotation marks its excerpt holds; quote the speaker's words only"


def copy_label(run: CopiedRun) -> str:
    """One copied run as a finding names it: where, how long, and each source's citation key (or
    article id), field and URL (views 1-3 show no keys, so the URL is what names the article)."""
    where = f"para {run.paragraph}" + (f", {run.section} section" if run.section else "")
    sources = ", ".join(
        f"{s.key or s.article_id[:8]} {s.field} <{s.url}>" + (f" ({k} words)" if k != run.words else "")
        for s, k in run.sources
    )
    return f"COPY ({where}) {run.words} words from {sources}: \"{run.text}\""


def copy_lines(copies: list[CopiedRun]) -> list[str]:
    """The report's COPY findings, per sentence: the sentence, then each run copied in it."""
    lines: list[str] = []
    last = None
    for run in copies:
        if (run.paragraph, run.sentence) != last:
            last = (run.paragraph, run.sentence)
            shown = run.sentence if len(run.sentence) <= 200 else run.sentence[:197] + "..."
            lines.append(f"  COPY sentence (para {run.paragraph}): {shown}")
        lines.append(f"    {copy_label(run)}")
    return lines


def render_report(check: DraftCheck) -> str:
    """The report: findings first, then the owner's table of every quote."""
    lines = []
    findings = check.findings
    lines.append(
        f"Findings: {len(check.unknown_links)} unknown link(s), {len(findings)} quote finding(s), "
        f"{len(check.unparsed)} unparsed, {len(check.jekyll_syntax)} Jekyll syntax, "
        f"{len(check.sections)} section, {len(check.copies)} copied"
    )
    for url in check.unknown_links:
        lines.append(f"  LINK not in the pack: {url}")
    for quote in findings:
        where = f"para {quote.paragraph}" + (f", {quote.section} section" if quote.section else "")
        if quote.status in FINDING_STATUSES:
            lines.append(f"  QUOTE ({where}) {_STATUS_TEXT[quote.status]}: \"{quote.text}\"")
        if quote.nested:
            lines.append(
                f"  QUOTE ({where}) holds a quotation of its own; cut it to the speaker's words: \"{quote.text}\""
            )
        if quote.dropped_marks:
            lines.append(f"  QUOTE ({where}) {DROPPED_MARKS_TEXT}: \"{quote.text}\"")
    for item in check.sections:
        lines.append(f"  SECTION {item}")
    lines += copy_lines(check.copies)
    for item in check.unparsed:
        lines.append(f"  UNPARSED (para {item.paragraph}) {item.reason}: {item.text}")
    for hit in check.jekyll_syntax:
        lines.append(f"  SYNTAX (line {hit.line}) {hit.construct} {hit.token}: {hit.text}")
    lines.append("")
    lines.append("Every quote, for the owner's check against its category and brand:")
    if not check.quotes:
        lines.append("  (no quotes)")
    for i, quote in enumerate(check.quotes, start=1):
        lines.append(f"  [{i}] para {quote.paragraph}, {quote.words} words, {quote.status}: \"{quote.text}\"")
        for m in quote.matches:
            named = (
                f"section: {quote.section}" if quote.section
                else f"paragraph names brand: {m.prose_names or 'NO'}"
            )
            lines.append(
                f"      {m.brand} / {m.category} / {m.sentiment}; excerpt names brand: "
                f"{m.excerpt_names or 'NO'}; {named}"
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


def render_context(
    quote: QuoteResult, match: ExcerptMatch, context: ExcerptContext | None, brand: str | None = None
) -> str:
    """One quote's context block for the report; ``brand`` is the brand ``context`` searched
    (default: the excerpt's stored brand)."""
    brand = brand or match.brand
    head = f'  "{quote.text}" ({match.brand} / {match.category}) {match.url}'
    if brand != match.brand:
        head += f"; searched for the section's brand, {brand}"
    if context is None:
        return head + "\n    article text not available"
    if not context.found:
        return head + "\n    excerpt not found in the stored article text"
    where = (
        f"nearest mention of {brand}: {context.nearest!r}, {context.distance} characters away, "
        f"{'same' if context.same_paragraph else 'another'} paragraph"
        if context.nearest is not None
        else f"the stored article text never names {brand}"
    )
    passage = "\n".join("    | " + line for line in context.passage.splitlines() if line.strip())
    return f"{head}\n    {where}\n{passage}"
