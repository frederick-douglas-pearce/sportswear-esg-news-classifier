"""One digest file's mechanical check, I/O-free: the order ``digest_issue.py check`` runs and the
committed-post check in ``tests/test_posts_frontmatter.py`` runs too (#361, D067).

``check_text`` takes the file's text, its pack, its ``digest_trend_days``, the digest prompt its
``digest_prompt_version`` names (loaded by the caller; None when it records none) and whether it is
a post, and returns every finding class ``check`` reports. The prompt's view decides the rules: a
view-4 file is the reader-facing format.

1. the charts (``charts.check_charts``; on a view-4 file each brand chart in its brand's section);
2. the citation markup: on a view-4 file ``refs.verify``, on any other file ``refs.markers``
   (citation markup fails closed);
3. on a view-4 file, the code-written tail (``layout``, #335, D068): from the ``## Sources`` line
   ``refs.bounds`` finds to the end of the text, the file must be ``render.tail_text`` exactly,
   with each well-formed refs or chart block's interior left to steps 1 and 2. Every line that
   differs is a finding, the methods footer and the single newline after it included;
4. the prose, with chart blocks and (view 4) the Sources and brand-row blocks blanked, line
   numbers kept, through ``claims.check_draft`` (its quotes, links, residue and, #370, article
   text copied without quotation marks: blanked text is never read for copies). On a view-4
   file the brand sections are read once, by ``refs.sections``: their line ranges and the tag
   lines ``render.tags`` writes go to the claim check (built here, so the claim check imports no
   renderer), and their structure findings are put ahead of the claim check's own section
   findings (``result.sections``). On a view-4 file
   whose ``## Sources`` line is unique, everything from it to the end of the text is blanked too,
   exact tail or not (step 3 reads it), and the claim check cuts nothing at a methods footer, so a
   footer-like block above the tail is reported rather than ending what is read (D068). Liquid
   and kramdown syntax is looked for in the text before that blanking, the tail included: the
   tail's lines come from an unescaped generator, which step 3 compares only with itself;
5. on a post, the render step's placeholder comments.

It reads no file. Line endings are read as ``\\n`` (``\\r\\n`` and a lone ``\\r`` alike). It
refuses (``DigestInputError``) a view-4 file that records no ``digest_trend_days`` and a pack the
chart check refuses; a raw view-4 draft is the caller's to refuse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from src.digest import refs
from src.digest.changes import DigestInputError
from src.digest.charts import check_charts, excise, parse_markers
from src.digest.claims import DraftCheck, check_draft, jekyll_syntax
from src.digest.draft import DigestPrompt, methods_footer
from src.digest.render import tags, tail_text


@dataclass
class PostCheck:
    result: DraftCheck
    charts: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)
    placeholders: list[str] = field(default_factory=list)
    layout: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return (
            self.result.clean and not self.charts and not self.refs and not self.placeholders and not self.layout
        )


def tag_lines(pack: dict[str, Any], trend_days: int) -> dict[str, str]:
    """The tag line ``render`` writes under each window brand's heading."""
    return {brand: tags(pack, brand) for brand in refs.window_brands(pack, trend_days)}


def _show(line: str) -> str:
    """A tail line as a finding quotes it: "a blank line" for an empty line, otherwise quoted
    (a line of spaces or tabs too, so it reads apart from an empty one)."""
    if not line:
        return "a blank line"
    return repr(line if len(line) <= 70 else line[:67] + "...")


def _slice(text: str) -> str:
    """Part of a footer line as a finding quotes it: "the end of the line" when nothing is left."""
    return repr(text) if text else "the end of the line"


def layout(text: str, pack: dict[str, Any], trend_days: int, prompt: DigestPrompt) -> list[str]:
    """Findings where a view-4 file's tail differs from ``render.tail_text`` (module docstring,
    step 3). ``text``'s line endings are ``\\n``. Nothing is compared when the ``## Sources`` line
    is not unique, which ``refs.sections`` reports. Whether the file ends with a newline is read
    from the text, not from how its lines align with the expected tail."""
    _news, sources = refs.bounds(text)
    if len(sources) != 1:
        return []
    start = sources[0]
    lines = text.split("\n")
    blocks = [(b.open_line, b.close_line) for b in refs.parse_blocks(text)[0]]
    blocks += [(b.open_line, b.close_line) for b in parse_markers(text)[0]]
    # A block's interior is 0-based lines open_line .. close_line - 2; its marker lines are compared.
    # A block above the tail cannot reach it (one spanning the Sources line hides that line from
    # refs.bounds), and its interior lies before ``start``, outside ``kept``
    interior = {i for a, b in blocks for i in range(a, b - 1)}
    kept = [i for i in range(start, len(lines)) if i not in interior]
    got = [lines[i] for i in kept]
    expected = tail_text(pack, trend_days, prompt).split("\n")
    footer_from = len(expected) - len(methods_footer(pack, prompt, trend_days).split("\n"))
    end = len(expected) - 1  # the empty line after the footer's newline: the end of the text

    def extra(i: int, j: int) -> str:
        if j >= end:
            what = "a blank line" if not got[i] else f"text {_show(got[i])}"
            return f"line {kept[i] + 1}: {what} after the methods footer"
        return f"line {kept[i] + 1}: {_show(got[i])} is not in the code-written tail"

    def missing(i: int, j: int) -> str:
        where = f"line {kept[i] + 1}" if i < len(kept) else "the end of the file"
        what = "a blank line of the code-written tail" if not expected[j] else f"the code-written tail's {_show(expected[j])}"
        return f"{where}: {what} is missing here"

    def differs(i: int, j: int) -> str:
        if j == end:
            return extra(i, j)
        if j >= footer_from and expected[j]:
            k = next((n for n, (a, b) in enumerate(zip(got[i], expected[j])) if a != b), min(len(got[i]), len(expected[j])))
            return (
                f"line {kept[i] + 1}: the methods footer differs from the one code writes at character {k + 1}: "
                f"{_slice(got[i][k:k + 40])} where code writes {_slice(expected[j][k:k + 40])}"
            )
        return f"line {kept[i] + 1}: {_show(got[i])} where the code-written tail has {_show(expected[j])}"

    findings: list[str] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, got, expected, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        for k in range(max(i2 - i1, j2 - j1)):
            i, j = i1 + k, j1 + k
            if i < i2 and j < j2:
                findings.append(differs(i, j))
            elif i < i2:
                findings.append(extra(i, j1 if tag == "delete" else j2))
            elif j != end:  # the end of the text: read from the text below
                findings.append(missing(i2, j))
    if not text.endswith("\n"):
        if got and got[-1] == expected[end - 1]:
            findings.append("the file does not end with a newline after the methods footer")
        else:
            findings.append("the file does not end with a newline")
    return findings


def check_text(
    text: str, pack: dict[str, Any], trend_days: int | None, *, prompt: DigestPrompt | None, post: bool
) -> PostCheck:
    """Every finding for one digest file (module docstring)."""
    text = re.sub(r"\r\n?", "\n", text)
    view4 = prompt is not None and prompt.view == 4
    if view4 and trend_days is None:
        raise DigestInputError("the file records no digest_trend_days, which its brand row and sections are read from")
    chart_findings = check_charts(text, pack, trend_days, post, view4=view4)
    layout_findings: list[str] = []
    if view4:
        refs_findings = refs.verify(text, pack, trend_days)
        found, structure = refs.sections(text, pack, trend_days)
        layout_findings = layout(text, pack, trend_days, prompt)
        excised = refs.excise(excise(text))
        prose = excised.split("\n")
        _news, sources = refs.bounds(text)
        if len(sources) == 1:
            prose[sources[0]:] = [""] * (len(prose) - sources[0])
        result = check_draft("\n".join(prose), pack, tag_lines(pack, trend_days), found)
        result.sections = structure + result.sections
        # Liquid and kramdown syntax is looked for in the tail too (D058): its lines come from an
        # unescaped generator, which LAYOUT compares only with itself
        result.jekyll_syntax = jekyll_syntax(excised)
    else:
        # Not view 4: nothing between such markers was written by code, so nothing is excised
        refs_findings = refs.markers(text)
        result = check_draft(excise(text), pack)
    placeholder_findings = refs.placeholders(text) if post else []
    return PostCheck(result, chart_findings, refs_findings, placeholder_findings, layout_findings)
