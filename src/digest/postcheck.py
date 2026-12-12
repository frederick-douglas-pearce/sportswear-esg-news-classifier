"""One digest file's mechanical check, I/O-free: the order ``digest_issue.py check`` runs and the
committed-post check in ``tests/test_posts_frontmatter.py`` runs too (#361, D067).

``check_text`` takes the file's text, its pack, its ``digest_trend_days``, whether it is a view-4
file and whether it is a post, and returns every finding class ``check`` reports:

1. the charts (``charts.check_charts``; on a view-4 file each brand chart in its brand's section);
2. the citation markup: on a view-4 file ``refs.verify``, on any other file ``refs.markers``
   (citation markup fails closed);
3. the prose, with chart blocks and (view 4) the Sources and brand-row blocks blanked, line
   numbers kept, through ``claims.check_draft``. On a view-4 file the brand sections are read once,
   by ``refs.sections``: their line ranges and the tag lines ``render.tags`` writes go to the claim
   check (built here, so the claim check imports no renderer), and their structure findings are
   put ahead of the claim check's own section findings (``result.sections``);
4. on a post, the render step's placeholder comments.

It reads no file. Line endings are read as ``\\n`` (``\\r\\n`` and a lone ``\\r`` alike). It
refuses (``DigestInputError``) a view-4 file that records no ``digest_trend_days`` and a pack the
chart check refuses; a raw view-4 draft is the caller's to refuse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.digest import refs
from src.digest.changes import DigestInputError
from src.digest.charts import check_charts, excise
from src.digest.claims import DraftCheck, check_draft
from src.digest.render import tags


@dataclass
class PostCheck:
    result: DraftCheck
    charts: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)
    placeholders: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return self.result.clean and not self.charts and not self.refs and not self.placeholders


def tag_lines(pack: dict[str, Any], trend_days: int) -> dict[str, str]:
    """The tag line ``render`` writes under each window brand's heading."""
    return {brand: tags(pack, brand) for brand in refs.window_brands(pack, trend_days)}


def check_text(
    text: str, pack: dict[str, Any], trend_days: int | None, view4: bool, post: bool
) -> PostCheck:
    """Every finding for one digest file (module docstring)."""
    text = re.sub(r"\r\n?", "\n", text)
    if view4 and trend_days is None:
        raise DigestInputError("the file records no digest_trend_days, which its brand row and sections are read from")
    chart_findings = check_charts(text, pack, trend_days, post, view4=view4)
    if view4:
        refs_findings = refs.verify(text, pack, trend_days)
        found, structure = refs.sections(text, pack, trend_days)
        result = check_draft(refs.excise(excise(text)), pack, tag_lines(pack, trend_days), found)
        result.sections = structure + result.sections
    else:
        # Not view 4: nothing between such markers was written by code, so nothing is excised
        refs_findings = refs.markers(text)
        result = check_draft(excise(text), pack)
    placeholder_findings = refs.placeholders(text) if post else []
    return PostCheck(result, chart_findings, refs_findings, placeholder_findings)
